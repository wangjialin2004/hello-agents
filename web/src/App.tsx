import { startTransition, useDeferredValue, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";

import { formatApiError, getHealth, getSession, resetSession, streamChatMessage } from "./api";
import type {
  AgentTrace,
  ChatMessage,
  HealthResponse,
  MemoryContextSummaryItem,
  SSEDoneEvent,
} from "./types";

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
    return value.length ? value.join(", ") : "None";
  }
  if (value === null || value === undefined || value === "") {
    return "None";
  }
  if (typeof value === "boolean") {
    return value ? "Yes" : "No";
  }
  if (typeof value === "object") {
    return JSON.stringify(value, null, 2);
  }
  return String(value);
}

function isTraceRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isMemorySummaryItem(value: unknown): value is MemoryContextSummaryItem {
  return typeof value === "object" && value !== null && typeof (value as { summary?: unknown }).summary === "string";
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
        void refreshHealth();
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
  const memorySummaryItems = Array.isArray(deferredTrace.memory_context_summary)
    ? deferredTrace.memory_context_summary.filter(isMemorySummaryItem)
    : [];
  const traceCards: Array<[string, unknown]> = [
    ["Actual Route", deferredTrace.route],
    ["Requested Route", deferredTrace.requested_route],
    ["Source", deferredTrace.route_source],
    ["Confidence", deferredTrace.confidence],
    ["Follow-up", deferredTrace.follow_up],
    ["LLM Route", deferredTrace.llm_route],
    ["Reason", deferredTrace.reason],
    ["Recent Route", deferredTrace.recent_route],
    ["Child Agent", deferredTrace.child_agent],
    ["Matched Rules", deferredTrace.matched_routes],
    ["Fallback Route", deferredTrace.fallback_route],
    ["Reflection", deferredTrace.reflection_applied],
    ["Duration", deferredTrace.duration_ms ? `${deferredTrace.duration_ms} ms` : undefined],
    ["Long-term Memory", memorySummaryItems.length ? `${memorySummaryItems.length} items` : undefined],
    ["Errors", deferredTrace.errors],
  ];

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <p className="eyebrow">React + TypeScript Agent Test UI</p>
          <h1>Hello Agents Console</h1>
          <p className="subtitle">
            Single-session chat test surface with live route traces, memory summaries, and reset controls.
          </p>
        </div>
        <div className="header-meta">
          <div className="status-stack">
            <span className={`status-pill ${health?.llmConfigured ? "ok" : "warn"}`}>
              {health?.llmConfigured ? "Backend Ready" : "Backend Degraded"}
            </span>
            <span className="status-pill neutral">
              {health ? `${health.provider} / ${health.model}` : "Health Unknown"}
            </span>
          </div>
          <button
            className="secondary-button"
            type="button"
            onClick={handleReset}
            disabled={loading || !sessionId}
          >
            Reset Session
          </button>
        </div>
      </header>

      <main className="app-main">
        <section className="panel chat-panel">
          <div className="panel-header">
            <div>
              <h2>Chat</h2>
              <p>
                Session: <code>{sessionId || "creating..."}</code>
              </p>
            </div>
            <span className={`panel-badge ${loading ? "busy" : "idle"}`}>
              {bootstrapping ? "Loading" : loading ? "Sending" : "Idle"}
            </span>
          </div>

          {error ? <div className="error-banner">{error}</div> : null}

          <div className="messages">
            {visibleMessages.length === 0 ? (
              <div className="empty-state">
                <h3>Start testing the agent</h3>
                <p>Try questions, tool-use requests, or preference-setting prompts and inspect the trace on the right.</p>
              </div>
            ) : (
              visibleMessages.map((message, index) => (
                <article
                  key={`${message.role}-${index}`}
                  className={`message-bubble ${message.role === "user" ? "user" : "assistant"}${message.metadata?.streaming === true ? " streaming" : ""}`}
                >
                  <div className="message-meta">
                    <span>{message.role === "user" ? "You" : "Agent"}</span>
                    {message.metadata?.pending === true ? <span className="pending-tag">Pending</span> : null}
                    {message.metadata?.streaming === true ? <span className="streaming-tag">Streaming</span> : null}
                  </div>
                  <p>
                    {message.content}
                    {message.metadata?.streaming === true ? <span className="streaming-cursor" /> : null}
                  </p>
                </article>
              ))
            )}
            <div ref={bottomRef} />
          </div>

          <form className="composer" onSubmit={handleSubmit}>
            <label className="composer-label" htmlFor="agent-input">
              Message
            </label>
            <textarea
              id="agent-input"
              className="composer-input"
              placeholder="Ask something, set a preference, or mention who you are..."
              value={input}
              onChange={(event) => setInput(event.target.value)}
              rows={4}
              disabled={bootstrapping || loading}
            />
            <div className="composer-actions">
              <p>Use Shift+Enter for a newline. Responses stream by default.</p>
              <button className="primary-button" type="submit" disabled={bootstrapping || loading || !input.trim()}>
                {loading ? "Sending..." : "Send"}
              </button>
            </div>
          </form>
        </section>

        <aside className="panel debug-panel">
          <div className="panel-header">
            <div>
              <h2>Debug Trace</h2>
              <p>Inspect the most recent orchestration trace, including which long-term memories were injected.</p>
            </div>
            <span className="panel-badge neutral">{history.length / 2} turns</span>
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
              <h3>Intent Signals</h3>
              <span>{signalEntries.length ? `${signalEntries.length} items` : "None"}</span>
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
              <p className="trace-empty">No classification signals are available yet.</p>
            )}
          </div>

          <div className="trace-details">
            <div className="trace-details-header">
              <h3>Long-term Memory Summary</h3>
              <span>{memorySummaryItems.length ? `${memorySummaryItems.length} items` : "None"}</span>
            </div>
            {memorySummaryItems.length ? (
              <dl className="signal-list">
                {memorySummaryItems.map((item, index) => {
                  const label = item.kind ?? item.memory_type ?? `memory-${index + 1}`;
                  const meta = [item.stability, item.tags?.length ? item.tags.join(", ") : ""]
                    .filter(Boolean)
                    .join(" | ");
                  return (
                    <div key={`${label}-${index}`}>
                      <dt>{label}</dt>
                      <dd>{meta ? `${item.summary} (${meta})` : item.summary}</dd>
                    </div>
                  );
                })}
              </dl>
            ) : (
              <p className="trace-empty">No long-term memory summaries were injected for this turn.</p>
            )}
          </div>

          <div className="session-summary">
            <h3>Session Summary</h3>
            <dl>
              <div>
                <dt>Session ID</dt>
                <dd>
                  <code>{sessionId || "None"}</code>
                </dd>
              </div>
              <div>
                <dt>Messages</dt>
                <dd>{history.length}</dd>
              </div>
              <div>
                <dt>Health</dt>
                <dd>{health?.status ?? "Unknown"}</dd>
              </div>
            </dl>
          </div>

          <details className="raw-trace" open>
            <summary>Raw Trace JSON</summary>
            <pre>{JSON.stringify(deferredTrace, null, 2)}</pre>
          </details>

          {health?.issues?.length ? (
            <div className="health-issues">
              <h3>Health Issues</h3>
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
