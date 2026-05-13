"""Configuration models for MCP server integration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..core.exceptions import ConfigurationError


class MCPServerConfig(BaseModel):
    """Validated configuration for a single MCP server."""

    model_config = ConfigDict(extra="forbid")

    name: str
    transport: str = "stdio"
    command: str
    args: list[str] = Field(default_factory=list)
    cwd: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    allowed_tools: list[str]

    @field_validator("name", "transport", "command", mode="before")
    @classmethod
    def _normalize_text(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        if not value:
            raise ValueError("server name must not be empty")
        return value

    @field_validator("transport")
    @classmethod
    def _validate_transport(cls, value: str) -> str:
        lowered = value.lower()
        if lowered != "stdio":
            raise ValueError("only stdio transport is supported in v1")
        return lowered

    @field_validator("command")
    @classmethod
    def _validate_command(cls, value: str) -> str:
        if not value:
            raise ValueError("command must not be empty")
        return value

    @field_validator("args", mode="before")
    @classmethod
    def _normalize_args(cls, value: Any) -> list[str]:
        if value in (None, ""):
            return []
        if not isinstance(value, (list, tuple)):
            raise ValueError("args must be a list")
        return [str(item) for item in value]

    @field_validator("cwd", mode="before")
    @classmethod
    def _normalize_cwd(cls, value: Any) -> str | None:
        if value in (None, ""):
            return None
        return str(value).strip()

    @field_validator("cwd")
    @classmethod
    def _validate_cwd(cls, value: str | None) -> str | None:
        if value is None:
            return None
        path = Path(value)
        if not path.exists():
            raise ValueError(f"cwd does not exist: {value}")
        if not path.is_dir():
            raise ValueError(f"cwd is not a directory: {value}")
        return str(path)

    @field_validator("env", mode="before")
    @classmethod
    def _normalize_env(cls, value: Any) -> dict[str, str]:
        if value in (None, ""):
            return {}
        if not isinstance(value, dict):
            raise ValueError("env must be an object")
        return {str(key): str(item) for key, item in value.items()}

    @field_validator("allowed_tools", mode="before")
    @classmethod
    def _normalize_allowed_tools(cls, value: Any) -> list[str]:
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError("allowed_tools must be a non-empty list")
        normalized: list[str] = []
        for item in value:
            tool_name = str(item).strip()
            if not tool_name:
                raise ValueError("allowed_tools must not contain blank values")
            normalized.append(tool_name)
        return normalized


class MCPSettings(BaseModel):
    """Validated collection of MCP server configs."""

    model_config = ConfigDict(extra="forbid")

    servers: list[MCPServerConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_names(self) -> "MCPSettings":
        seen: set[str] = set()
        duplicates: set[str] = set()
        for server in self.servers:
            if server.name in seen:
                duplicates.add(server.name)
            seen.add(server.name)
        if duplicates:
            duplicate_list = ", ".join(sorted(duplicates))
            raise ValueError(f"duplicate MCP server names: {duplicate_list}")
        return self


def load_mcp_settings(config_path: str) -> MCPSettings:
    """Load MCP server settings from a JSON config file."""

    path = Path(config_path).expanduser()
    if not path.exists():
        raise ConfigurationError(f"MCP config file not found: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"Invalid MCP config JSON: {exc}") from exc
    except OSError as exc:
        raise ConfigurationError(f"Unable to read MCP config file: {exc}") from exc

    try:
        return MCPSettings.model_validate(payload)
    except Exception as exc:
        raise ConfigurationError(f"Invalid MCP config: {exc}") from exc
