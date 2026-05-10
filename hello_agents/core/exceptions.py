"""Custom exception hierarchy for hello_agents."""

from __future__ import annotations


class HelloAgentsError(Exception):
    """Base exception for all framework-specific errors."""


class ConfigurationError(HelloAgentsError):
    """Raised when configuration is invalid or incomplete."""


class AgentError(HelloAgentsError):
    """Raised when an agent cannot complete its workflow."""


class LLMError(HelloAgentsError):
    """Raised when an LLM request fails."""


class ToolError(HelloAgentsError):
    """Base exception for tool-related failures."""


class ToolRegistrationError(ToolError):
    """Raised when registering a tool fails."""


class ToolValidationError(ToolError):
    """Raised when tool parameters are invalid."""


class ToolExecutionError(ToolError):
    """Raised when a tool fails during execution."""
