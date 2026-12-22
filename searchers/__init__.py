"""Reference searchers. They drive the environment through the same tool
calls an agent uses, so they are scored under the same rules."""

from __future__ import annotations

from dataclasses import dataclass, field

from openenv.core.env_server.mcp_types import CallToolAction

try:
    from ..server.searchrl_environment import SearchRLEnvironment
except ImportError:  # pragma: no cover
    from searchrl.server.searchrl_environment import SearchRLEnvironment


@dataclass
class Trace:
    """What a searcher did, for budget curves."""

    champions: list[tuple[int, float, str]] = field(default_factory=list)  # (evals used, visible diff, source)
    evaluations: int = 0
    invalid: int = 0
    cached: int = 0
    reward: float | None = None
    submitted: str | None = None


class LocalEnv:
    """In-process environment with a small helper for tool calls."""

    def __init__(self, **reset_options):
        self.env = SearchRLEnvironment()
        self.first = self.env.reset(**reset_options)
        self.done = False
        self.reward: float | None = None

    def call(self, tool: str, program: str) -> dict:
        obs = self.env.step(CallToolAction(tool_name=tool, arguments={"program": program}))
        if obs.done:
            self.done, self.reward = True, obs.reward
        if obs.error is not None:
            return {"ok": False, "error": obs.error.message}
        return obs.result.data
