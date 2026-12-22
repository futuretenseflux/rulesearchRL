# SPDX-License-Identifier: BSD-3-Clause

"""OpenEnv wrapper around :class:`searchrl.core.episode.Episode`.

Agents call three MCP tools through ``step(CallToolAction(...))``:

* ``check(program)``    validity, resource use and a NaN smoke test
* ``evaluate(program)`` score on the visible pool; uses one evaluation
* ``submit(program)``   score on the hidden pool; ends the episode

Every step returns reward 0.0 except the one that ends the episode, which
carries the submit score (or -1.0 if the call limit ran out first).
"""

import asyncio
from typing import Any, Optional
from uuid import uuid4

from fastmcp import FastMCP
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.types import Action, Observation, State

try:
    from ..core import episode as ep
    from ..core import baseline
    from ..models import SearchRLObservation
except ImportError:  # running as top-level `server` package (Docker layout)
    from searchrl.core import episode as ep
    from searchrl.core import baseline
    from searchrl.models import SearchRLObservation


class SearchRLEnvironment(MCPEnvironment):
    """Search for an online learning program that beats tuned NN+GD."""

    # Each session gets its own instance and episode; the task pools are shared.
    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        super().__init__(FastMCP("searchrl"))
        self._episode: Optional[ep.Episode] = None
        self._reward_sent = False
        self._state = State(episode_id=str(uuid4()), step_count=0)

        @self.tool()
        async def check(program: str) -> dict:
            """Check a program without scoring it: parse errors with line numbers,
            state and per-step compute against the caps, and a short NaN smoke test.
            Free, but limited in number."""
            return await asyncio.to_thread(self._require().check, program)

        @self.tool()
        async def evaluate(program: str) -> dict:
            """Score a program against tuned NN+GD on the visible task pool: per
            family/kind score difference with a 95% interval, learning curves
            (4 quarters of the stream) and final state magnitudes. Uses one
            evaluation; invalid programs and programs that behave identically to
            one already evaluated are free."""
            return await asyncio.to_thread(self._require().evaluate, program)

        @self.tool()
        async def submit(program: str) -> dict:
            """Submit your final program. It is scored on the hidden task pool and
            the episode ends; the overall score difference is your reward. An
            invalid program is rejected without ending the episode."""
            return await asyncio.to_thread(self._require().submit, program)

    def _require(self) -> ep.Episode:
        if self._episode is None:
            raise RuntimeError("call reset() before using the tools")
        return self._episode

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        budget: Optional[int] = None,
        check_limit: Optional[int] = None,
        max_calls: Optional[int] = None,
        **kwargs: Any,
    ) -> SearchRLObservation:
        """Start an episode.

        The task pools are fixed, so ``seed`` only labels the episode. Options:
        ``budget`` (evaluations, default 20), ``check_limit`` (default 50) and
        ``max_calls`` (tool calls before the episode is cut off with reward -1).
        """
        self._episode = ep.Episode(
            budget=ep.DEFAULT_BUDGET if budget is None else int(budget),
            check_limit=ep.DEFAULT_CHECK_LIMIT if check_limit is None else int(check_limit),
            max_calls=max_calls,
        )
        self._reward_sent = False
        self._state = State(episode_id=episode_id or str(uuid4()), step_count=0)
        seed_summary = ep.seed_visible_summary()
        return SearchRLObservation(
            instructions=ep.task_description(),
            seed_program=baseline.seed_program(),
            baseline=self._episode.visible.configs,
            seed_score={
                "overall": seed_summary["overall"],
                "by_family": {k: v["diff"] for k, v in seed_summary["by_family"].items()},
            },
            budget={
                "evaluations": self._episode.budget,
                "checks": self._episode.check_limit,
                "max_calls": self._episode.max_calls,
            },
            done=False,
            reward=0.0,
        )

    def _finish(self, obs: Observation) -> Observation:
        """Attach the episode's reward to the step that ends it, once."""
        e = self._episode
        if e is not None and e.done:
            obs.done = True
            obs.reward = 0.0 if self._reward_sent else float(e.reward)
            self._reward_sent = True
        else:
            obs.reward = 0.0
        return obs

    def step(self, action: Action, timeout_s: Optional[float] = None, **kwargs: Any) -> Observation:
        self._state.step_count += 1
        return self._finish(super().step(action, timeout_s=timeout_s, **kwargs))

    async def step_async(
        self, action: Action, timeout_s: Optional[float] = None, **kwargs: Any
    ) -> Observation:
        self._state.step_count += 1
        return self._finish(await super().step_async(action, timeout_s=timeout_s, **kwargs))

    def _step_impl(self, action: Action, timeout_s: Optional[float] = None, **kwargs: Any) -> Observation:
        return Observation(
            done=False,
            reward=0.0,
            metadata={
                "error": f"unsupported action {type(action).__name__}; use ListToolsAction "
                "or CallToolAction with one of: check, evaluate, submit"
            },
        )

    @property
    def state(self) -> State:
        return self._state
