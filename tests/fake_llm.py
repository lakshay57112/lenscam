"""A scripted stand-in for Gemini so the crew can be tested offline."""

from __future__ import annotations

import json
from crewai.llms.base_llm import BaseLLM


class ScriptedLLM(BaseLLM):
    """Answers in CrewAI's text format: first a tool call per step, then a final answer.

    `steps` maps an agent role to a list of (tool, input) calls, and `answers` maps a role
    to its final answer text.
    """

    steps: dict[str, list[tuple[str, dict]]] = {}
    answers: dict[str, str] = {}
    seen: list[str] = []
    turns: dict[int, int] = {}

    def call(self, messages, tools=None, callbacks=None, available_functions=None,
             from_task=None, from_agent=None, response_model=None):
        role = getattr(from_agent, "role", "") or ""
        self.seen.append(role)
        key = id(from_task)
        done = self.turns.get(key, 0)
        self.turns[key] = done + 1
        plan = self.steps.get(role, [])
        if done < len(plan):
            tool, args = plan[done]
            return f"Thought: I will use {tool}.\nAction: {tool}\nAction Input: {json.dumps(args)}"
        if response_model is not None:
            return self.answers.get(role, "")
        return f"Thought: I now know the final answer\nFinal Answer: {self.answers.get(role, 'done')}"

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 32000
