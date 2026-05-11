"""FastAPI application for testing hello_agents in the browser."""

from __future__ import annotations

import json
import os
from threading import Lock
from typing import Any, AsyncIterator, Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from ..agents.orchestrator_agent import OrchestratorAgent
from ..core.config import Config
from ..core.llm import HelloAgentsLLM
from ..core.message import Message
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


def build_default_agent(session_id: str) -> OrchestratorAgent:
    """Construct a browser-facing orchestrator agent instance."""
    config = Config.from_env()
    llm = HelloAgentsLLM(
        model=config.default_model,
        provider=config.default_provider,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        stream=False,
    )
    tool_registry = ToolRegistry()
    tool_registry.register_builtin_tools()
    return OrchestratorAgent(
        name=f"web-session-{session_id}",
        llm=llm,
        config=config,
        tool_registry=tool_registry,
    )


class AgentSessionStore:
    """Thread-safe in-memory mapping of session ids to agent instances."""

    def __init__(self, agent_factory: Callable[[str], OrchestratorAgent] | None = None) -> None:
        self._agent_factory = agent_factory or build_default_agent
        self._sessions: dict[str, OrchestratorAgent] = {}
        self._lock = Lock()

    def get(self, session_id: str) -> OrchestratorAgent:
        with self._lock:
            agent = self._sessions.get(session_id)
            if agent is None:
                agent = self._agent_factory(session_id)
                self._sessions[session_id] = agent
            return agent

    def snapshot(self, session_id: str) -> SessionStateResponse:
        with self._lock:
            agent = self._sessions.get(session_id)
            if agent is None:
                return SessionStateResponse(sessionId=session_id, history=[], trace={})
            history = [_serialize_message(message) for message in agent.get_history()]
            trace = dict(getattr(agent, "last_trace", {}) or {})
            return SessionStateResponse(sessionId=session_id, history=history, trace=trace)

    def reset(self, session_id: str) -> SessionStateResponse:
        with self._lock:
            agent = self._sessions.pop(session_id, None)
            if agent is not None:
                agent.clear_history()
            return SessionStateResponse(sessionId=session_id, history=[], trace={})


def create_app(
    *,
    agent_factory: Callable[[str], OrchestratorAgent] | None = None,
    runtime_probe: Callable[[], dict[str, Any]] | None = None,
) -> FastAPI:
    """Build the FastAPI application used by the test UI."""
    session_store = AgentSessionStore(agent_factory=agent_factory)
    probe = runtime_probe or build_runtime_health

    app = FastAPI(title="hello-agents web API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_default_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.session_store = session_store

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
            reply = agent.run(payload.message)
        except Exception as exc:
            raise APIError(
                error="AgentExecutionError",
                detail=str(exc),
                session_id=payload.sessionId,
                status_code=500,
            ) from exc

        history = [_serialize_message(message) for message in agent.get_history()]
        trace = dict(getattr(agent, "last_trace", {}) or {})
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


async def _stream_chat(agent, payload: ChatRequest) -> AsyncIterator[str]:
    """Generate SSE events for a streaming chat response."""
    try:
        for chunk in agent.stream_run(payload.message):
            yield f"data: {json.dumps({'type': 'chunk', 'content': chunk}, ensure_ascii=False)}\n\n"
    except Exception as exc:
        yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"
        return

    history = [_serialize_message(message) for message in agent.get_history()]
    trace = dict(getattr(agent, "last_trace", {}) or {})
    yield f"data: {json.dumps({'type': 'done', 'trace': trace, 'history': [m.model_dump() for m in history]}, ensure_ascii=False)}\n\n"


app = create_app()
