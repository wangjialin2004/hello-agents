import { startTransition, useDeferredValue, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";

import { formatApiError, getHealth, getSession, resetSession, streamChatMessage } from "./api";
import type { AgentTrace, ChatMessage, HealthResponse, SSEDoneEvent } from "./types";

import "./styles.css";

const STORAGE_KEY = "hello-agents-web-session-id";

function buildSessionId() {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `session-${Date.now()}`;
}

function getOrCreateSessionId() {
  const existing = window.localStorage.getItem(STORAGE_KEY)?.trim();
  if (existing) {
    return existing;
  }
  const created = buildSessionId();
  window.localStorage.setItem(STORAGE_KEY, created);
  return created;
}

function summarizeTraceValue(value: unknown) {
  if (Array.isArray(value)) {
    return value.length ? value.join(", ") : "无";
  }
  if (value === null || value === undefined || value === "") {
    return "无";
  }
  if (typeof value === "boolean") {
    return value ? "是" : "否";
  }
  if (typeof value === "object") {
    return JSON.stringify(value, null, 2);
  }
  return String(value);
}

function isTraceRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export default function App() {
  const [sessionId, setSessionId] = useState("");
  const [history, setHistory] = useState<ChatMessage[]>([]);
  const [trace, setTrace] = useState<AgentTrace>({});
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [streamingContent, setStreamingContent] = useState<string | null>(null);
  const streamAbortRef = useRef<AbortController | null>(null);
  const [bootstrapping, setBootstrapping] = useState(true);
  const [pendingMessage, setPendingMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const deferredTrace = useDeferredValue(trace);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const nextSessionId = getOrCreateSessionId();
    setSessionId(nextSessionId);

    let cancelled = false;

    async function bootstrap() {
      setBootstrapping(true);

      const [healthResult, sessionResult] = await Promise.allSettled([
        getHealth(),
        getSession(nextSessionId),
      ]);

      if (cancelled) {
        return;
      }

      if (healthResult.status === "fulfilled") {
        setHealth(healthResult.value);
      } else {
        setError(formatApiError(healthResult.reason));
      }

      if (sessionResult.status === "fulfilled") {
        startTransition(() => {
          setHistory(sessionResult.value.history);
          setTrace(sessionResult.value.trace);
        });
      } else {
        setError((current) => current ?? formatApiError(sessionResult.reason));
      }

      setBootstrapping(false);
    }

    void bootstrap();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [history, pendingMessage, streamingContent]);

  async function refreshHealth() {
    try {
      const nextHealth = await getHealth();
      setHealth(nextHealth);
    } catch (cause) {
      setHealth(null);
      setError(formatApiError(cause));
    }
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = input.trim();
    if (!message || !sessionId || loading) {
      return;
    }

    setLoading(true);
    setError(null);
    setPendingMessage(message);
    setStreamingContent("");
    setInput("");

    const controller = streamChatMessage(
      { sessionId, message },
      (content) => {
        setStreamingContent((prev) => (prev ?? "") + content);
      },
      (event: SSEDoneEvent) => {
        startTransition(() => {
          setHistory(event.history);
          setTrace(event.trace);
        });
        setPendingMessage(null);
        setStreamingContent(null);
        setLoading(false);
        refreshHealth();
      },
      (errorMessage) => {
        setInput(message);
        setError(errorMessage);
        setPendingMessage(null);
        setStreamingContent(null);
        setLoading(false);
      },
    );
    streamAbortRef.current = controller;
  }

  async function handleReset() {
    if (!sessionId || loading) {
      return;
    }

    streamAbortRef.current?.abort();
    setLoading(true);
    setError(null);
    setStreamingContent(null);

    try {
      const response = await resetSession(sessionId);
      startTransition(() => {
        setHistory(response.history);
        setTrace(response.trace);
      });
    } catch (cause) {
      setError(formatApiError(cause));
    } finally {
      setPendingMessage(null);
      setLoading(false);
    }
  }

  const visibleMessages: ChatMessage[] = (() => {
    const messages = [...history];
    if (pendingMessage !== null) {
      messages.push({ role: "user", content: pendingMessage, metadata: { pending: true } });
    }
    if (streamingContent !== null) {
      messages.push({ role: "assistant", content: streamingContent, metadata: { streaming: true } });
    }
    return messages;
  })();

  const signalEntries = isTraceRecord(deferredTrace.signals)
    ? Object.entries(deferredTrace.signals)
    : [];
  const traceCards: Array<[string, unknown]> = [
    ["实际路由", deferredTrace.route],
    ["请求路由", deferredTrace.requested_route],
    ["来源", deferredTrace.route_source],
    ["置信度", deferredTrace.confidence],
    ["是否 follow-up", deferredTrace.follow_up],
    ["LLM 分类结果", deferredTrace.llm_route],
    ["分类原因", deferredTrace.reason],
    ["最近路由", deferredTrace.recent_route],
    ["子 Agent", deferredTrace.child_agent],
    ["命中规则", deferredTrace.matched_routes],
    ["回退路由", deferredTrace.fallback_route],
    ["是否反思", deferredTrace.reflection_applied],
    ["耗时", deferredTrace.duration_ms ? `${deferredTrace.duration_ms} ms` : undefined],
    ["错误", deferredTrace.errors],
  ];

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <p className="eyebrow">React + TypeScript Agent 测试页</p>
          <h1>Hello Agents 控制台</h1>
          <p className="subtitle">单会话聊天测试界面，支持实时路由 Trace 查看和会话重置。</p>
        </div>
        <div className="header-meta">
          <div className="status-stack">
            <span className={`status-pill ${health?.llmConfigured ? "ok" : "warn"}`}>
              {health?.llmConfigured ? "后端可用" : "后端异常"}
            </span>
            <span className="status-pill neutral">
              {health ? `${health.provider} / ${health.model}` : "健康状态未知"}
            </span>
          </div>
          <button
            className="secondary-button"
            type="button"
            onClick={handleReset}
            disabled={loading || !sessionId}
          >
            重置会话
          </button>
        </div>
      </header>

      <main className="app-main">
        <section className="panel chat-panel">
          <div className="panel-header">
            <div>
              <h2>对话测试</h2>
              <p>
                会话：<code>{sessionId || "创建中..."}</code>
              </p>
            </div>
            <span className={`panel-badge ${loading ? "busy" : "idle"}`}>
              {bootstrapping ? "加载中" : loading ? "发送中" : "空闲"}
            </span>
          </div>

          {error ? <div className="error-banner">{error}</div> : null}

          <div className="messages">
            {visibleMessages.length === 0 ? (
              <div className="empty-state">
                <h3>开始测试 Agent</h3>
                <p>可以试试普通问答、工具型请求，或者让它输出一个分步骤计划。</p>
              </div>
            ) : (
              visibleMessages.map((message, index) => (
                <article
                  key={`${message.role}-${index}`}
                  className={`message-bubble ${message.role === "user" ? "user" : "assistant"}${message.metadata?.streaming === true ? " streaming" : ""}`}
                >
                  <div className="message-meta">
                    <span>{message.role === "user" ? "你" : "Agent"}</span>
                    {message.metadata?.pending === true ? <span className="pending-tag">发送中</span> : null}
                    {message.metadata?.streaming === true ? <span className="streaming-tag">输出中</span> : null}
                  </div>
                  <p>{message.content}{message.metadata?.streaming === true ? <span className="streaming-cursor" /> : null}</p>
                </article>
              ))
            )}
            <div ref={bottomRef} />
          </div>

          <form className="composer" onSubmit={handleSubmit}>
            <label className="composer-label" htmlFor="agent-input">
              输入内容
            </label>
            <textarea
              id="agent-input"
              className="composer-input"
              placeholder="输入问题，测试路由、记忆能力或工具调用..."
              value={input}
              onChange={(event) => setInput(event.target.value)}
              rows={4}
              disabled={bootstrapping || loading}
            />
            <div className="composer-actions">
              <p>按 Shift+Enter 可换行。支持流式输出。</p>
              <button className="primary-button" type="submit" disabled={bootstrapping || loading || !input.trim()}>
                {loading ? "发送中..." : "发送消息"}
              </button>
            </div>
          </form>
        </section>

        <aside className="panel debug-panel">
          <div className="panel-header">
            <div>
              <h2>调试 Trace</h2>
              <p>展示当前后端会话最近一次编排执行的详细信息。</p>
            </div>
            <span className="panel-badge neutral">{history.length / 2} 轮</span>
          </div>

          <div className="trace-grid">
            {traceCards.map(([label, value]) => (
              <div className="trace-card" key={label}>
                <span className="trace-label">{label}</span>
                <strong>{summarizeTraceValue(value)}</strong>
              </div>
            ))}
          </div>

          <div className="trace-details">
            <div className="trace-details-header">
              <h3>意图识别信号</h3>
              <span>{signalEntries.length ? `${signalEntries.length} 项` : "暂无"}</span>
            </div>
            {signalEntries.length ? (
              <dl className="signal-list">
                {signalEntries.map(([key, value]) => (
                  <div key={key}>
                    <dt>{key}</dt>
                    <dd>{summarizeTraceValue(value)}</dd>
                  </div>
                ))}
              </dl>
            ) : (
              <p className="trace-empty">当前还没有可展示的分类信号。</p>
            )}
          </div>

          <div className="session-summary">
            <h3>会话摘要</h3>
            <dl>
              <div>
                <dt>会话 ID</dt>
                <dd>
                  <code>{sessionId || "无"}</code>
                </dd>
              </div>
              <div>
                <dt>消息数</dt>
                <dd>{history.length}</dd>
              </div>
              <div>
                <dt>健康状态</dt>
                <dd>{health?.status ?? "未知"}</dd>
              </div>
            </dl>
          </div>

          <details className="raw-trace" open>
            <summary>原始 Trace JSON</summary>
            <pre>{JSON.stringify(deferredTrace, null, 2)}</pre>
          </details>

          {health?.issues?.length ? (
            <div className="health-issues">
              <h3>健康检查问题</h3>
              <ul>
                {health.issues.map((issue) => (
                  <li key={issue}>{issue}</li>
                ))}
              </ul>
            </div>
          ) : null}
        </aside>
      </main>
    </div>
  );
}
