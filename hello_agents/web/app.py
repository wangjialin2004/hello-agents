"""FastAPI application for testing hello_agents in the browser."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any, AsyncIterator, Callable, Iterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from ..agents.orchestrator_agent import OrchestratorAgent
from ..core.config import Config
from ..core.llm import HelloAgentsLLM
from ..core.message import Message
from ..memory.manager import MemoryManager
from ..mcp.manager import MCPServerManager
from ..tools.registry import ToolRegistry


class ChatMessageModel(BaseModel):
    """Serializable chat message shape."""

    role: str
    content: str
    metadata: dict[str, Any] | None = None


class AgentTraceModel(BaseModel):
    """Loosely typed trace payload exposed to the UI."""

    model_config = {"extra": "allow"}


class ChatRequest(BaseModel):
    """Request body for sending a chat turn."""

    sessionId: str = Field(min_length=1)
    message: str = Field(min_length=1)
    stream: bool = False

    @field_validator("sessionId", "message")
    @classmethod
    def _strip_and_validate(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("must not be empty")
        return trimmed


class ChatResponse(BaseModel):
    """Chat response payload returned to the UI."""

    sessionId: str
    reply: str
    trace: dict[str, Any]
    history: list[ChatMessageModel]


class SessionStateResponse(BaseModel):
    """Session snapshot payload."""

    sessionId: str
    history: list[ChatMessageModel]
    trace: dict[str, Any]


class HealthResponse(BaseModel):
    """Health probe payload for the UI."""

    status: str
    llmConfigured: bool
    provider: str
    model: str
    issues: list[str]


class ErrorResponse(BaseModel):
    """Structured error payload returned by the API."""

    error: str
    detail: Any
    sessionId: str | None = None


class APIError(Exception):
    """Application error that should be returned to the client as JSON."""

    def __init__(
        self,
        *,
        error: str,
        detail: Any,
        session_id: str | None = None,
        status_code: int = 500,
    ) -> None:
        super().__init__(str(detail))
        self.error = error
        self.detail = detail
        self.session_id = session_id
        self.status_code = status_code


@dataclass
class SessionEntry:
    """Mutable in-memory session record."""

    agent: OrchestratorAgent
    last_accessed: float


class SessionHistoryStore:
    """Persist browser session history and trace in SQLite."""

    def __init__(self, db_path: str) -> None:
        self.db_path = str(Path(db_path))
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS web_sessions (
                    session_id TEXT PRIMARY KEY,
                    history_json TEXT NOT NULL,
                    trace_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def load(self, session_id: str) -> tuple[list[Message], dict[str, Any]] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT history_json, trace_json FROM web_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return self._deserialize_history(row["history_json"]), self._deserialize_trace(row["trace_json"])

    def save(self, session_id: str, history: list[Message], trace: dict[str, Any]) -> None:
        history_json = json.dumps([self._message_to_payload(message) for message in history], ensure_ascii=False)
        trace_json = json.dumps(trace, ensure_ascii=False)
        updated_at = datetime.now().isoformat()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO web_sessions (session_id, history_json, trace_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    history_json = excluded.history_json,
                    trace_json = excluded.trace_json,
                    updated_at = excluded.updated_at
                """,
                (session_id, history_json, trace_json, updated_at),
            )

    def delete(self, session_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM web_sessions WHERE session_id = ?", (session_id,))

    def _message_to_payload(self, message: Message) -> dict[str, Any]:
        return {
            "role": message.role,
            "content": message.content,
            "metadata": message.metadata,
            "timestamp": message.timestamp.isoformat(),
        }

    def _deserialize_history(self, raw: str) -> list[Message]:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if not isinstance(payload, list):
            return []

        history: list[Message] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            timestamp_raw = str(item.get("timestamp", "")).strip()
            try:
                timestamp = datetime.fromisoformat(timestamp_raw) if timestamp_raw else datetime.now()
            except ValueError:
                timestamp = datetime.now()
            history.append(
                Message(
                    content=str(item.get("content", "")),
                    role=str(item.get("role", "user")),  # type: ignore[arg-type]
                    metadata=dict(item.get("metadata") or {}),
                    timestamp=timestamp,
                )
            )
        return history

    def _deserialize_trace(self, raw: str) -> dict[str, Any]:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return payload if isinstance(payload, dict) else {}


def _serialize_message(message: Message) -> ChatMessageModel:
    metadata = dict(message.metadata) if message.metadata else None
    return ChatMessageModel(
        role=message.role,
        content=message.content,
        metadata=metadata,
    )


def _default_origins() -> list[str]:
    env_value = os.getenv("HELLO_AGENTS_WEB_CORS_ORIGINS", "").strip()
    if env_value:
        return [item.strip() for item in env_value.split(",") if item.strip()]
    return [
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ]


def _positive_int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name, "").strip()
    if not raw_value:
        return default
    try:
        parsed = int(raw_value)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def _json_safe(value: Any) -> Any:
    """Convert exception-heavy validation payloads into JSON-safe values."""
    if isinstance(value, Exception):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    return value


def build_runtime_health() -> dict[str, Any]:
    """Inspect whether the current environment can construct an LLM client."""
    config = Config.from_env()
    issues: list[str] = []
    llm_configured = True

    try:
        HelloAgentsLLM(
            model=config.default_model,
            provider=config.default_provider,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            stream=False,
        )
    except Exception as exc:  # pragma: no cover - exercised via API tests with injection.
        llm_configured = False
        issues.append(str(exc))

    return {
        "status": "ok" if llm_configured else "degraded",
        "llmConfigured": llm_configured,
        "provider": config.default_provider,
        "model": config.default_model,
        "issues": issues,
    }


def build_default_agent(
    session_id: str,
    *,
    mcp_manager: MCPServerManager | None = None,
) -> OrchestratorAgent:
    """Construct a browser-facing orchestrator agent instance."""
    config = Config.from_env()
    llm = HelloAgentsLLM(
        model=config.default_model,
        provider=config.default_provider,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        stream=False,
    )
    memory_manager = MemoryManager(config, llm=llm) if config.memory_enabled else None
    tool_registry = ToolRegistry()
    tool_registry.register_builtin_tools(memory_manager=memory_manager)
    if mcp_manager is not None:
        tool_registry.register_mcp_tools(mcp_manager)
    return OrchestratorAgent(
        name=f"web-session-{session_id}",
        llm=llm,
        config=config,
        tool_registry=tool_registry,
        memory_manager=memory_manager,
    )


class AgentSessionStore:
    """Thread-safe in-memory mapping of session ids to agent instances."""

    def __init__(
        self,
        agent_factory: Callable[[str], OrchestratorAgent] | None = None,
        *,
        max_sessions: int = 128,
        ttl_seconds: int = 3600,
        time_fn: Callable[[], float] | None = None,
        history_store: SessionHistoryStore | None = None,
    ) -> None:
        self._agent_factory = agent_factory or build_default_agent
        self._sessions: OrderedDict[str, SessionEntry] = OrderedDict()
        self._lock = Lock()
        self._max_sessions = max(1, int(max_sessions))
        self._ttl_seconds = max(1, int(ttl_seconds))
        self._time_fn = time_fn or monotonic
        self._history_store = history_store

    def _evict_expired_locked(self, now: float) -> None:
        expired_ids = [
            session_id
            for session_id, entry in self._sessions.items()
            if now - entry.last_accessed >= self._ttl_seconds
        ]
        for session_id in expired_ids:
            entry = self._sessions.pop(session_id)
            entry.agent.clear_history()

    def _evict_lru_locked(self) -> None:
        while len(self._sessions) > self._max_sessions:
            _, entry = self._sessions.popitem(last=False)
            entry.agent.clear_history()

    def _touch_locked(self, session_id: str, entry: SessionEntry, now: float) -> None:
        entry.last_accessed = now
        self._sessions.move_to_end(session_id)

    def get(self, session_id: str) -> OrchestratorAgent:
        with self._lock:
            now = self._time_fn()
            self._evict_expired_locked(now)
            entry = self._sessions.get(session_id)
            if entry is None:
                agent = self._agent_factory(session_id)
                if self._history_store is not None:
                    persisted = self._history_store.load(session_id)
                    if persisted is not None:
                        history, trace = persisted
                        agent.replace_history(history)
                        agent.last_trace = dict(trace)
                        memory_manager = getattr(agent, "memory_manager", None)
                        if memory_manager is not None:
                            memory_manager.restore_working_memory_from_history(history)
                entry = SessionEntry(agent=agent, last_accessed=now)
                self._sessions[session_id] = entry
                self._evict_lru_locked()
            else:
                self._touch_locked(session_id, entry, now)
            return entry.agent

    def snapshot(self, session_id: str) -> SessionStateResponse:
        with self._lock:
            now = self._time_fn()
            self._evict_expired_locked(now)
            entry = self._sessions.get(session_id)
            if entry is None:
                if self._history_store is not None:
                    persisted = self._history_store.load(session_id)
                    if persisted is not None:
                        history, trace = persisted
                        return SessionStateResponse(
                            sessionId=session_id,
                            history=[_serialize_message(message) for message in history],
                            trace=trace,
                        )
                return SessionStateResponse(sessionId=session_id, history=[], trace={})
            self._touch_locked(session_id, entry, now)
            history = [_serialize_message(message) for message in entry.agent.get_history()]
            trace = dict(getattr(entry.agent, "last_trace", {}) or {})
            return SessionStateResponse(sessionId=session_id, history=history, trace=trace)

    def reset(self, session_id: str) -> SessionStateResponse:
        with self._lock:
            entry = self._sessions.pop(session_id, None)
            if entry is not None:
                entry.agent.clear_history()
            if self._history_store is not None:
                self._history_store.delete(session_id)
            return SessionStateResponse(sessionId=session_id, history=[], trace={})

    def persist(self, session_id: str, agent: OrchestratorAgent) -> None:
        if self._history_store is None:
            return
        self._history_store.save(
            session_id,
            agent.get_history(),
            dict(getattr(agent, "last_trace", {}) or {}),
        )


def create_app(
    *,
    agent_factory: Callable[[str], OrchestratorAgent] | None = None,
    runtime_probe: Callable[[], dict[str, Any]] | None = None,
) -> FastAPI:
    """Build the FastAPI application used by the test UI."""
    config = Config.from_env()
    mcp_manager = MCPServerManager.from_config(config)
    resolved_agent_factory = agent_factory or (
        lambda session_id: build_default_agent(session_id, mcp_manager=mcp_manager)
    )
    session_store = AgentSessionStore(
        agent_factory=resolved_agent_factory,
        max_sessions=_positive_int_env("HELLO_AGENTS_WEB_MAX_SESSIONS", 128),
        ttl_seconds=_positive_int_env("HELLO_AGENTS_WEB_SESSION_TTL_SECONDS", 3600),
        history_store=SessionHistoryStore(
            os.getenv(
                "HELLO_AGENTS_WEB_SESSION_DB_PATH",
                str(Path(config.document_db_path).with_name("hello_agents_web_sessions.db")),
            )
        ),
    )
    probe = runtime_probe or build_runtime_health

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            manager = getattr(app.state, "mcp_manager", None)
            if manager is not None:
                manager.close()

    app = FastAPI(title="hello-agents web API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_default_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.session_store = session_store
    app.state.mcp_manager = mcp_manager

    @app.exception_handler(APIError)
    async def handle_api_error(_: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error=exc.error,
                detail=exc.detail,
                sessionId=exc.session_id,
            ).model_dump(),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        session_id: str | None = None
        try:
            body = await request.json()
        except Exception:
            body = {}
        if isinstance(body, dict):
            raw_session_id = body.get("sessionId")
            if isinstance(raw_session_id, str) and raw_session_id.strip():
                session_id = raw_session_id.strip()

        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error="ValidationError",
                detail=_json_safe(exc.errors()),
                sessionId=session_id,
            ).model_dump(),
        )

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(**probe())

    @app.post(
        "/api/chat",
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    )
    async def chat(payload: ChatRequest):
        try:
            agent = session_store.get(payload.sessionId)
        except Exception as exc:
            raise APIError(
                error="AgentInitializationError",
                detail=str(exc),
                session_id=payload.sessionId,
                status_code=500,
            ) from exc

        if payload.stream:
            return StreamingResponse(
                _stream_chat(agent, payload),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        try:
            reply = await asyncio.to_thread(agent.run, payload.message)
        except Exception as exc:
            raise APIError(
                error="AgentExecutionError",
                detail=str(exc),
                session_id=payload.sessionId,
                status_code=500,
            ) from exc

        history = [_serialize_message(message) for message in agent.get_history()]
        trace = dict(getattr(agent, "last_trace", {}) or {})
        session_store.persist(payload.sessionId, agent)
        return ChatResponse(
            sessionId=payload.sessionId,
            reply=reply,
            trace=trace,
            history=history,
        )


    @app.get("/api/sessions/{session_id}", response_model=SessionStateResponse)
    async def get_session(session_id: str) -> SessionStateResponse:
        if not session_id.strip():
            raise APIError(
                error="ValidationError",
                detail="session_id must not be empty",
                session_id=session_id,
                status_code=422,
            )
        return session_store.snapshot(session_id.strip())

    @app.post("/api/sessions/{session_id}/reset", response_model=SessionStateResponse)
    async def reset_session(session_id: str) -> SessionStateResponse:
        if not session_id.strip():
            raise APIError(
                error="ValidationError",
                detail="session_id must not be empty",
                session_id=session_id,
                status_code=422,
            )
        return session_store.reset(session_id.strip())

    return app


_STREAM_END = object()


def _next_stream_chunk(iterator: Iterator[str]) -> object:
    try:
        return next(iterator)
    except StopIteration:
        return _STREAM_END


async def _stream_chat(agent: OrchestratorAgent, payload: ChatRequest) -> AsyncIterator[str]:
    """Generate SSE events for a streaming chat response."""
    try:
        iterator = agent.stream_run(payload.message)
        while True:
            chunk = await asyncio.to_thread(_next_stream_chunk, iterator)
            if chunk is _STREAM_END:
                break
            yield f"data: {json.dumps({'type': 'chunk', 'content': chunk}, ensure_ascii=False)}\n\n"
    except Exception as exc:
        yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"
        return

    history = [_serialize_message(message) for message in agent.get_history()]
    trace = dict(getattr(agent, "last_trace", {}) or {})
    session_id = str(payload.sessionId).strip()
    if session_id:
        app.state.session_store.persist(session_id, agent)
    yield f"data: {json.dumps({'type': 'done', 'trace': trace, 'history': [m.model_dump() for m in history]}, ensure_ascii=False)}\n\n"


app = create_app()
