"""LLM client for Hello Agents."""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, Iterator, List, Optional

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - depends on local environment.
    OpenAI = None


class HelloAgentsLLM:
    """Small OpenAI-compatible client wrapper used by the agents."""

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        provider: Optional[str] = "auto",
        timeout: Optional[int] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = True,
    ) -> None:
        self.timeout = timeout or int(os.getenv("LLM_TIMEOUT", "60"))
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.stream = stream

        if provider in (None, "", "auto"):
            self.provider = self._auto_detect_provider(api_key=api_key, base_url=base_url)
        else:
            self.provider = provider.lower()

        self.api_key, self.base_url = self._resolve_credentials(
            api_key=api_key,
            base_url=base_url,
        )
        self.model = self._resolve_model(model=model)

        if not all([self.model, self.api_key, self.base_url]):
            raise ValueError(
                "Model, API key, and base URL must be provided either directly or "
                "through environment variables."
            )

        if OpenAI is None:
            raise ImportError(
                "The 'openai' package is required to create HelloAgentsLLM. "
                "Install it with `pip install openai`."
            )

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )

    def _auto_detect_provider(
        self,
        api_key: Optional[str],
        base_url: Optional[str],
    ) -> str:
        """Guess the provider from env vars, base URL, or API key shape."""
        if os.getenv("MODELSCOPE_API_KEY"):
            return "modelscope"
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        if os.getenv("ZHIPU_API_KEY"):
            return "zhipu"
        if os.getenv("OLLAMA_BASE_URL"):
            return "ollama"
        if os.getenv("VLLM_BASE_URL"):
            return "vllm"

        actual_api_key = api_key or os.getenv("LLM_API_KEY")
        actual_base_url = base_url or os.getenv("LLM_BASE_URL")
        if actual_base_url:
            base_url_lower = actual_base_url.lower()
            if "api-inference.modelscope.cn" in base_url_lower:
                return "modelscope"
            if "api.openai.com" in base_url_lower:
                return "openai"
            if "open.bigmodel.cn" in base_url_lower:
                return "zhipu"
            if "localhost" in base_url_lower or "127.0.0.1" in base_url_lower:
                if ":11434" in base_url_lower:
                    return "ollama"
                if ":8000" in base_url_lower:
                    return "vllm"
                return "local"

        if actual_api_key:
            if actual_api_key.startswith("ms-"):
                return "modelscope"
            if actual_api_key.startswith("sk-"):
                return "openai"

        return "auto"

    def _resolve_credentials(
        self,
        api_key: Optional[str],
        base_url: Optional[str],
    ) -> tuple[Optional[str], Optional[str]]:
        """Resolve credentials from explicit args and known env vars."""
        if self.provider == "openai":
            return (
                api_key or os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY"),
                base_url
                or os.getenv("OPENAI_BASE_URL")
                or os.getenv("LLM_BASE_URL")
                or "https://api.openai.com/v1",
            )

        if self.provider == "modelscope":
            return (
                api_key or os.getenv("MODELSCOPE_API_KEY") or os.getenv("LLM_API_KEY"),
                base_url
                or os.getenv("MODELSCOPE_BASE_URL")
                or os.getenv("LLM_BASE_URL")
                or "https://api-inference.modelscope.cn/v1/",
            )

        if self.provider == "zhipu":
            return (
                api_key or os.getenv("ZHIPU_API_KEY") or os.getenv("LLM_API_KEY"),
                base_url
                or os.getenv("ZHIPU_BASE_URL")
                or os.getenv("LLM_BASE_URL")
                or "https://open.bigmodel.cn/api/paas/v4/",
            )

        if self.provider == "ollama":
            return (
                api_key or os.getenv("OLLAMA_API_KEY") or os.getenv("LLM_API_KEY") or "ollama",
                base_url
                or os.getenv("OLLAMA_BASE_URL")
                or os.getenv("LLM_BASE_URL")
                or "http://localhost:11434/v1",
            )

        if self.provider == "vllm":
            return (
                api_key or os.getenv("VLLM_API_KEY") or os.getenv("LLM_API_KEY") or "vllm",
                base_url
                or os.getenv("VLLM_BASE_URL")
                or os.getenv("LLM_BASE_URL")
                or "http://localhost:8000/v1",
            )

        if self.provider == "local":
            return (
                api_key or os.getenv("LLM_API_KEY") or "local",
                base_url or os.getenv("LLM_BASE_URL"),
            )

        return (
            api_key or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
            base_url or os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL"),
        )

    def _resolve_model(self, model: Optional[str]) -> Optional[str]:
        """Resolve the default model for the chosen provider."""
        if model:
            return model
        if os.getenv("LLM_MODEL_ID"):
            return os.getenv("LLM_MODEL_ID")
        if os.getenv("MODEL_NAME"):
            return os.getenv("MODEL_NAME")

        provider_defaults = {
            "openai": "gpt-4o-mini",
            "modelscope": "Qwen/Qwen2.5-72B-Instruct",
            "zhipu": "glm-4-flash",
            "ollama": "llama3",
            "vllm": None,
            "local": None,
            "auto": None,
        }
        return provider_defaults.get(self.provider)

    def _normalize_messages(self, messages: Iterable[Any]) -> List[Dict[str, Any]]:
        """Normalize framework messages into OpenAI-compatible dicts."""
        normalized: List[Dict[str, Any]] = []
        for message in messages:
            if isinstance(message, dict):
                item = dict(message)
                item["role"] = str(item.get("role", "user"))
                if "content" in item and item["content"] is not None:
                    item["content"] = str(item["content"])
                normalized.append(item)
                continue

            if hasattr(message, "to_dict"):
                normalized.append(message.to_dict())
                continue

            raise TypeError("messages must be dict objects or objects with to_dict().")

        return normalized

    def _build_request_kwargs(
        self,
        messages: Iterable[Any],
        *,
        temperature: Optional[float],
        max_tokens: Optional[int],
        stream: bool,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str | Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        actual_temperature = self.temperature if temperature is None else temperature
        actual_max_tokens = self.max_tokens if max_tokens is None else max_tokens
        request_kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": self._normalize_messages(messages),
            "temperature": actual_temperature,
            "stream": stream,
        }
        if actual_max_tokens is not None:
            request_kwargs["max_tokens"] = actual_max_tokens
        if tools:
            request_kwargs["tools"] = tools
        if tool_choice is not None:
            request_kwargs["tool_choice"] = tool_choice
        return request_kwargs

    def _serialize_tool_call(self, tool_call: Any) -> Dict[str, Any]:
        """Convert SDK tool call objects into plain dicts."""
        if isinstance(tool_call, dict):
            return dict(tool_call)

        function = getattr(tool_call, "function", None)
        return {
            "id": getattr(tool_call, "id", ""),
            "type": getattr(tool_call, "type", "function"),
            "function": {
                "name": getattr(function, "name", ""),
                "arguments": getattr(function, "arguments", ""),
            },
        }

    def _extract_message_payload(self, message: Any) -> Dict[str, Any]:
        """Extract content and tool calls from an SDK message object."""
        tool_calls = getattr(message, "tool_calls", None) or []
        return {
            "content": getattr(message, "content", "") or "",
            "tool_calls": [self._serialize_tool_call(call) for call in tool_calls],
            "reasoning_content": getattr(message, "reasoning_content", None),
        }

    def invoke(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        allow_reasoning_fallback: bool = False,
        **_: Any,
    ) -> Optional[str]:
        """Synchronous non-streaming invocation."""
        request_kwargs = self._build_request_kwargs(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )
        try:
            response = self.client.chat.completions.create(**request_kwargs)
            if not response.choices:
                return ""
            payload = self._extract_message_payload(response.choices[0].message)
            content = str(payload.get("content") or "")
            if content:
                return content
            if allow_reasoning_fallback:
                reasoning_content = payload.get("reasoning_content")
                if reasoning_content:
                    return str(reasoning_content)
            return ""
        except Exception as exc:
            print(f"LLM API call failed: {exc}")
            return None

    def invoke_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        tool_choice: Optional[str | Dict[str, Any]] = "auto",
        **_: Any,
    ) -> Dict[str, Any]:
        """Invoke the model with OpenAI-compatible tool schemas."""
        request_kwargs = self._build_request_kwargs(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
            tools=tools,
            tool_choice=tool_choice,
        )
        try:
            response = self.client.chat.completions.create(**request_kwargs)
            if not response.choices:
                return {"content": "", "tool_calls": []}
            return self._extract_message_payload(response.choices[0].message)
        except Exception as exc:
            print(f"LLM API call failed: {exc}")
            return {"content": "", "tool_calls": []}

    def stream_invoke(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **_: Any,
    ) -> Iterator[str]:
        """Streaming invocation that yields text chunks."""
        request_kwargs = self._build_request_kwargs(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        try:
            response = self.client.chat.completions.create(**request_kwargs)
            for chunk in response:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content or ""
                if content:
                    yield content
        except Exception as exc:
            print(f"LLM API call failed: {exc}")
            return

    def think(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: Optional[bool] = None,
    ) -> Optional[str]:
        """Convenience method for interactive debugging and demos."""
        actual_stream = self.stream if stream is None else stream
        print(f"Calling model {self.model} with provider={self.provider} ...")

        if actual_stream:
            collected: List[str] = []
            for chunk in self.stream_invoke(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
            ):
                print(chunk, end="", flush=True)
                collected.append(chunk)
            print()
            return "".join(collected)

        content = self.invoke(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        print(content or "")
        return content
