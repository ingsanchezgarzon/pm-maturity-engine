"""MODULE 3 — agent backend protocol.

The three cognitive agents are backend-agnostic. `MockBackend` provides
deterministic, keyword-driven behavior for offline/didactic runs and tests.
Swapping in the real Anthropic SDK is one class implementing `complete()`
(see the AnthropicBackend sketch at the bottom) — the agents, schemas, and
guardrails do not change.
"""

from __future__ import annotations

from typing import Protocol


class AgentBackend(Protocol):
    model_id: str

    def complete(self, system: str, prompt: str) -> str:
        """Return the raw model response for a system+user prompt."""
        ...


class MockBackend:
    """Deterministic stand-in. `canned` maps a keyword (matched against the
    prompt, case-insensitive) to a fixed response; `default` covers the rest."""

    def __init__(self, model_id: str, canned: dict[str, str] | None = None, default: str = "{}"):
        self.model_id = model_id
        self.canned = canned or {}
        self.default = default

    def complete(self, system: str, prompt: str) -> str:
        lowered = prompt.lower()
        for keyword, response in self.canned.items():
            if keyword.lower() in lowered:
                return response
        return self.default


# Real-backend sketch (requires `pip install .[llm]` and ANTHROPIC_API_KEY):
#
# class AnthropicBackend:
#     def __init__(self, model_id: str):
#         import anthropic
#         self.model_id = model_id
#         self._client = anthropic.Anthropic()
#
#     def complete(self, system: str, prompt: str) -> str:
#         response = self._client.messages.create(
#             model=self.model_id,
#             max_tokens=4096,
#             system=system,
#             messages=[{"role": "user", "content": prompt}],
#         )
#         return response.content[0].text
