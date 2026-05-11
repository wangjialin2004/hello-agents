import type {
  ApiErrorResponse,
  ChatRequest,
  ChatResponse,
  HealthResponse,
  SSEEvent,
  SessionStateResponse,
} from "./types";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

class ApiError extends Error {
  payload?: ApiErrorResponse;

  constructor(message: string, payload?: ApiErrorResponse) {
    super(message);
    this.name = "ApiError";
    this.payload = payload;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!response.ok) {
    let payload: ApiErrorResponse | undefined;
    try {
      payload = (await response.json()) as ApiErrorResponse;
    } catch {
      payload = undefined;
    }
    throw new ApiError(payload?.error ?? `HTTP ${response.status}`, payload);
  }

  return (await response.json()) as T;
}

export function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export function getSession(sessionId: string): Promise<SessionStateResponse> {
  return requestJson<SessionStateResponse>(`/api/sessions/${encodeURIComponent(sessionId)}`);
}

export function sendChatMessage(payload: ChatRequest): Promise<ChatResponse> {
  return requestJson<ChatResponse>("/api/chat", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function streamChatMessage(
  payload: ChatRequest,
  onChunk: (content: string) => void,
  onDone: (trace: SSEEvent & { type: "done" }) => void,
  onError: (message: string) => void,
): AbortController {
  const controller = new AbortController();

  void (async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...payload, stream: true }),
        signal: controller.signal,
      });

      if (!response.ok) {
        let errorMessage = `HTTP ${response.status}`;
        try {
          const err = (await response.json()) as ApiErrorResponse;
          errorMessage = err.error ?? errorMessage;
        } catch {
          // ignore parse failures
        }
        onError(errorMessage);
        return;
      }

      const reader = response.body?.getReader();
      if (!reader) {
        onError("Response body is not readable");
        return;
      }

      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          if (line.startsWith("data: ")) {
            try {
              const event = JSON.parse(line.slice(6)) as SSEEvent;
              if (event.type === "chunk") {
                onChunk(event.content);
              } else if (event.type === "done") {
                onDone(event);
              } else if (event.type === "error") {
                onError(event.message);
              }
            } catch {
              // skip malformed events
            }
          }
        }
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      onError(err instanceof Error ? err.message : "Unknown streaming error");
    }
  })();

  return controller;
}

export function resetSession(sessionId: string): Promise<SessionStateResponse> {
  return requestJson<SessionStateResponse>(
    `/api/sessions/${encodeURIComponent(sessionId)}/reset`,
    { method: "POST" }
  );
}

export function formatApiError(error: unknown): string {
  if (error instanceof ApiError && error.payload) {
    if (typeof error.payload.detail === "string") {
      return `${error.payload.error}: ${error.payload.detail}`;
    }
    return `${error.payload.error}: ${JSON.stringify(error.payload.detail)}`;
  }

  if (error instanceof Error) {
    return error.message;
  }

  return "Unknown error";
}
