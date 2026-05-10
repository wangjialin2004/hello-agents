"""Built-in calculator tool."""

from __future__ import annotations

import ast
import operator
from typing import Any, Dict, List

from ...core.exceptions import ToolExecutionError, ToolValidationError
from ..base import Tool, ToolParameter


class CalculatorTool(Tool):
    """Safely evaluate basic arithmetic expressions."""

    _BINARY_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    _UNARY_OPERATORS = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def __init__(self, name: str = "calculator", description: str | None = None) -> None:
        super().__init__(
            name=name,
            description=description or "Evaluate arithmetic expressions safely.",
        )

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="expression",
                type="string",
                description="Arithmetic expression to evaluate, such as (2 + 3) * 4.",
            )
        ]

    def run(self, parameters: Dict[str, Any]) -> str:
        expression = str(parameters.get("expression", "")).strip()
        if not expression:
            raise ToolValidationError("calculator requires a non-empty 'expression'.")

        try:
            parsed = ast.parse(expression, mode="eval")
            result = self._evaluate(parsed.body)
        except ZeroDivisionError as exc:
            raise ToolExecutionError("division by zero") from exc
        except ToolExecutionError:
            raise
        except Exception as exc:
            raise ToolExecutionError(f"invalid expression: {expression}") from exc

        if isinstance(result, float) and result.is_integer():
            return str(int(result))
        return str(result)

    def _evaluate(self, node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value

        if isinstance(node, ast.Num):  # pragma: no cover
            return node.n

        if isinstance(node, ast.BinOp) and type(node.op) in self._BINARY_OPERATORS:
            left = self._evaluate(node.left)
            right = self._evaluate(node.right)
            return self._BINARY_OPERATORS[type(node.op)](left, right)

        if isinstance(node, ast.UnaryOp) and type(node.op) in self._UNARY_OPERATORS:
            operand = self._evaluate(node.operand)
            return self._UNARY_OPERATORS[type(node.op)](operand)

        raise ToolExecutionError(f"unsupported expression node: {type(node).__name__}")
