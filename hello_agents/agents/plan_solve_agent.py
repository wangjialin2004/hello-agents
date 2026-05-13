"""Plan-and-solve agent implementation."""

from __future__ import annotations

import ast
from typing import Any, Dict, List, Optional

from ..core.agent import Agent
from ..core.config import Config
from ..core.llm import HelloAgentsLLM
from ..core.message import Message

DEFAULT_PLANNER_PROMPT = """
You are a planning specialist.
Break the user's question into a short ordered list of executable steps.
Return a Python list of strings only.

Question: {question}
"""

DEFAULT_EXECUTOR_PROMPT = """
You are an execution specialist.
Solve only the current step using the original question, the full plan, and prior step results.
Return only the result for the current step.

# Original Question
{question}

# Plan
{plan}

# Prior Steps
{history}

# Current Step
{current_step}
"""


class PlanAndSolveAgent(Agent):
    """Agent that plans first and then executes step-by-step."""

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        custom_prompts: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(name=name, llm=llm, system_prompt=system_prompt, config=config)
        self.prompts = {
            "planner": DEFAULT_PLANNER_PROMPT,
            "executor": DEFAULT_EXECUTOR_PROMPT,
        }
        if custom_prompts:
            self.prompts.update(custom_prompts)

    def _format_prompt(self, template_key: str, **kwargs: Any) -> str:
        """Format a prompt template."""
        prompt = self.prompts[template_key].format(**kwargs)
        if self.system_prompt:
            return f"{self.system_prompt}\n\n{prompt}"
        return prompt

    def _invoke_prompt(self, prompt: str, **kwargs: Any) -> str:
        """Call the LLM for a plain text response."""
        response = self.llm.invoke([{"role": "user", "content": prompt}], **kwargs)
        return response or ""

    def _parse_plan(self, plan_text: str) -> List[str]:
        """Parse planner output into a list of steps."""
        if not plan_text.strip():
            return []

        cleaned = plan_text.strip()
        if "```python" in cleaned:
            cleaned = cleaned.split("```python", 1)[1]
        if "```" in cleaned:
            cleaned = cleaned.split("```", 1)[0]
        cleaned = cleaned.strip()

        try:
            parsed = ast.literal_eval(cleaned)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except Exception:
            pass

        steps: List[str] = []
        for line in cleaned.splitlines():
            item = line.strip().lstrip("-").strip()
            if not item:
                continue
            if len(item) > 1 and item[0].isdigit() and item[1] == ".":
                item = item.split(".", 1)[1].strip()
            if item:
                steps.append(item)
        return steps

    def _generate_response(self, input_text: str, **kwargs: Any) -> str:
        """Run plan generation and execution without mutating history."""
        kwargs.pop("parent_history", None)
        planner_prompt = self._format_prompt("planner", question=input_text)
        plan_text = self._invoke_prompt(planner_prompt, **kwargs)
        plan = self._parse_plan(plan_text)

        if not plan:
            return plan_text.strip() or "Sorry, I could not generate a usable plan."

        execution_history: List[str] = []
        last_result = ""

        for step in plan:
            executor_prompt = self._format_prompt(
                "executor",
                question=input_text,
                plan=plan,
                history="\n".join(execution_history) if execution_history else "None",
                current_step=step,
            )
            step_result = self._invoke_prompt(executor_prompt, **kwargs).strip()
            last_result = step_result
            execution_history.append(f"Step: {step}")
            execution_history.append(f"Result: {step_result}")

        return last_result or "Sorry, I could not complete the task."

    def _store_turn(self, input_text: str, response_text: str) -> None:
        """Persist the completed turn into agent history."""
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(response_text, "assistant"))
        self._trim_history()

    def run(self, input_text: str, **kwargs: Any) -> str:
        """Run the plan-and-solve flow and store the result."""
        final_answer = self._generate_response(input_text, **kwargs)
        self._store_turn(input_text, final_answer)
        return final_answer
