export type ChatMessage = {
  role: string;
  content: string;
  metadata?: Record<string, unknown> | null;
};

export type AgentTrace = {
  route?: string;
  requested_route?: string;
  route_source?: string;
  child_agent?: string;
  matched_routes?: string[];
  fallback_route?: string | null;
  recent_route?: string | null;
  llm_route?: string | null;
  follow_up?: boolean;
  reason?: string;
  confidence?: number;
  signals?: Record<string, unknown>;
  reflection_applied?: boolean;
  duration_ms?: number;
  errors?: string[];
  memory_context_summary?: MemoryContextSummaryItem[];
  [key: string]: unknown;
};

export type MemoryContextSummaryItem = {
  memory_type?: string;
  kind?: string | null;
  summary: string;
  tags?: string[];
  stability?: string | null;
};

export type ChatRequest = {
  sessionId: string;
  message: string;
  stream?: boolean;
};

export type SSEChunkEvent = {
  type: "chunk";
  content: string;
};

export type SSEDoneEvent = {
  type: "done";
  trace: AgentTrace;
  history: ChatMessage[];
};

export type SSEErrorEvent = {
  type: "error";
  message: string;
};

export type SSEEvent = SSEChunkEvent | SSEDoneEvent | SSEErrorEvent;

export type ChatResponse = {
  sessionId: string;
  reply: string;
  trace: AgentTrace;
  history: ChatMessage[];
};

export type SessionStateResponse = {
  sessionId: string;
  history: ChatMessage[];
  trace: AgentTrace;
};

export type HealthResponse = {
  status: string;
  llmConfigured: boolean;
  provider: string;
  model: string;
  issues: string[];
};

export type ApiErrorResponse = {
  error: string;
  detail: unknown;
  sessionId?: string | null;
};
