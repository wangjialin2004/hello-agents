"""Reflection agent implementation."""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..core.agent import Agent
from ..core.config import Config
from ..core.llm import HelloAgentsLLM
from ..core.message import Message

DEFAULT_PROMPTS: Dict[str, str] = {
    "initial": """
Complete the task with a clear and accurate first draft.

Task: {task}
""",
    "reflect": """
Review the answer below and identify concrete improvements.
If no improvement is needed, reply with "\u65e0\u9700\u6539\u8fdb".

# Task
{task}

# Current Answer
{content}
""",
    "refine": """
Improve the answer using the feedback.

# Task
{task}

# Previous Answer
{last_attempt}

# Feedback
{feedback}
""",
}

NO_IMPROVEMENT_TOKEN = "\u65e0\u9700\u6539\u8fdb"


class ReflectionAgent(Agent):
    """Agent that improves answers through reflection and refinement."""

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        max_iterations: int = 2,
        custom_prompts: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(name=name, llm=llm, system_prompt=system_prompt, config=config)
        self.max_iterations = max_iterations
        self.prompts = dict(DEFAULT_PROMPTS)
        if custom_prompts:
            self.prompts.update(custom_prompts)

    def _format_prompt(self, template_key: str, **kwargs: Any) -> str:
        """Format the selected prompt template."""
        prompt = self.prompts[template_key].format(**kwargs)
        if self.system_prompt:
            return f"{self.system_prompt}\n\n{prompt}"
        return prompt

    def _invoke_prompt(self, prompt: str, **kwargs: Any) -> str:
        """Invoke the LLM and normalize the response to text."""
        response = self.llm.invoke([{"role": "user", "content": prompt}], **kwargs)
        return response or ""

    def _refine_answer(self, task: str, draft: str, **kwargs: Any) -> str:
        """Iteratively improve a draft without mutating history."""
        current_answer = draft

        for _ in range(self.max_iterations):
            reflect_prompt = self._format_prompt(
                "reflect",
                task=task,
                content=current_answer,
            )
            feedback = self._invoke_prompt(reflect_prompt, **kwargs).strip()

            if not feedback or NO_IMPROVEMENT_TOKEN in feedback:
                break

            refine_prompt = self._format_prompt(
                "refine",
                task=task,
                last_attempt=current_answer,
                feedback=feedback,
            )
            refined_answer = self._invoke_prompt(refine_prompt, **kwargs).strip()
            if refined_answer:
                current_answer = refined_answer

        return current_answer

    def refine(self, task: str, draft: str, **kwargs: Any) -> str:
        """Reflect on and refine a provided draft answer."""
        return self._refine_answer(task, draft, **kwargs)

    def _generate_response(self, input_text: str, **kwargs: Any) -> str:
        """Generate an initial draft and refine it without mutating history."""
        initial_prompt = self._format_prompt("initial", task=input_text)
        current_answer = self._invoke_prompt(initial_prompt, **kwargs)
        return self._refine_answer(input_text, current_answer, **kwargs)

    def _store_turn(self, input_text: str, response_text: str) -> None:
        """Persist the completed turn into agent history."""
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(response_text, "assistant"))
        self._trim_history()

    def run(self, input_text: str, **kwargs: Any) -> str:
        """Run the reflection loop and store the final answer."""
        current_answer = self._generate_response(input_text, **kwargs)
        self._store_turn(input_text, current_answer)
        return current_answer
