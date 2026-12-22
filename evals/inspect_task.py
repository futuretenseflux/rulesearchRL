"""Inspect AI task: benchmark a model as a learning-algorithm researcher.

Run against any model Inspect supports, for example:

    inspect eval searchrl/evals/inspect_task.py --model anthropic/claude-opus-5-5
    inspect eval searchrl/evals/inspect_task.py --model openai/gpt-5 -T budget=10 --epochs 3
    inspect eval ... -T base_url=http://localhost:8000   # use a running server

Each sample is one episode. The model gets the task description, the seed
program and three tools (check, evaluate, submit). The score is the episode
reward: the submitted program's improvement over tuned NN+GD on the hidden
pool, in [-1, 1]. An episode that ends without a submit scores -1.

This is the only part of searchrl that sends anything to a model provider:
the task text, programs and scores pass through the model's API.
"""

from __future__ import annotations

import json
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, execute_tools, get_model
from inspect_ai.scorer import Score, Target, mean, scorer, stderr
from inspect_ai.solver import Generate, TaskState, solver
from inspect_ai.tool import Tool, tool

SYSTEM = """\
You are a machine-learning researcher. Your goal is to discover an online
learning algorithm that beats a tuned neural network trained by gradient
descent. Work empirically: form a hypothesis, write a program, measure it with
`evaluate`, and refine. Use `check` to catch errors cheaply. When you are
confident in a program, call `submit` with it; this ends the episode and only
the submitted program is scored, on tasks you have not seen."""


def _first_prompt(first: dict[str, Any]) -> str:
    return (
        f"{first['instructions']}\n\n"
        f"## Seed program (valid; equal to NN+GD with untuned settings)\n\n"
        f"```python\n{first['seed_program']}```\n\n"
        f"## Starting point\n\n"
        f"NN+GD configuration per kind, tuned on the visible pool and used on the hidden pool:\n"
        f"```json\n{json.dumps(first['baseline'], indent=1)}\n```\n"
        f"The seed's visible score difference: {json.dumps(first['seed_score'])}\n\n"
        f"Budget: {json.dumps(first['budget'])}"
    )


class _Episode:
    """One episode, in-process or through a running server."""

    def __init__(self, base_url: str | None, reset_options: dict):
        self.base_url, self.reset_options = base_url, reset_options
        self.done, self.reward, self.submitted = False, None, None

    async def start(self) -> dict:
        if self.base_url:
            from searchrl import SearchRLEnv

            self.client = SearchRLEnv(base_url=self.base_url)
            await self.client.connect()
            first = (await self.client.reset(**self.reset_options)).observation
            return {k: getattr(first, k) for k in
                    ("instructions", "seed_program", "baseline", "seed_score", "budget")}
        from searchrl.server.searchrl_environment import SearchRLEnvironment

        self.env = SearchRLEnvironment()
        first = self.env.reset(**self.reset_options)
        return first.model_dump(include={"instructions", "seed_program", "baseline",
                                         "seed_score", "budget"})

    async def call(self, name: str, program: str) -> dict:
        from openenv.core.env_server.mcp_types import CallToolAction

        action = CallToolAction(tool_name=name, arguments={"program": program})
        if self.base_url:
            r = await self.client.step(action)
            obs, done, reward = r.observation, r.done, r.reward
            data = obs.result.get("data") if isinstance(obs.result, dict) else obs.result
        else:
            obs = await self.env.step_async(action)
            done, reward = obs.done, obs.reward
            data = obs.result.data if obs.result is not None else None
        if obs.error is not None:
            data = {"ok": False, "error": obs.error.message}
        if done and not self.done:
            self.done, self.reward = True, reward
            if name == "submit" and data and data.get("ok"):
                self.submitted = program
        return data

    async def close(self):
        if self.base_url:
            await self.client.close()


def _tools(ep: _Episode) -> list[Tool]:
    @tool
    def check() -> Tool:
        async def execute(program: str) -> str:
            """Check a program without scoring it: errors with line numbers,
            resource use against the caps, and a NaN smoke test. Free but limited.

            Args:
                program: Full program source.
            """
            return json.dumps(await ep.call("check", program))

        return execute

    @tool
    def evaluate() -> Tool:
        async def execute(program: str) -> str:
            """Score a program against tuned NN+GD on the visible tasks. Uses one
            evaluation; invalid and repeated programs are free.

            Args:
                program: Full program source.
            """
            return json.dumps(await ep.call("evaluate", program))

        return execute

    @tool
    def submit() -> Tool:
        async def execute(program: str) -> str:
            """Submit the final program. It is scored on hidden tasks and the
            episode ends. Invalid programs are rejected without ending it.

            Args:
                program: Full program source.
            """
            return json.dumps(await ep.call("submit", program))

        return execute

    return [check(), evaluate(), submit()]


@solver
def searchrl_agent(budget: int = 20, max_turns: int = 80, base_url: str | None = None):
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        ep = _Episode(base_url, {"budget": budget})
        try:
            first = await ep.start()
            state.messages = [ChatMessageSystem(content=SYSTEM),
                              ChatMessageUser(content=_first_prompt(first))]
            tools = _tools(ep)
            model = get_model()
            for _ in range(max_turns):
                output = await model.generate(state.messages, tools)
                state.output = output
                state.messages.append(output.message)
                if not output.message.tool_calls:
                    state.messages.append(ChatMessageUser(
                        content="Keep going with the tools. The episode only ends when you call submit."))
                    continue
                result = await execute_tools(state.messages, tools)
                state.messages.extend(result.messages)
                if ep.done:
                    break
        finally:
            await ep.close()
        state.store.set("reward", -1.0 if ep.reward is None else float(ep.reward))
        state.store.set("submitted", ep.submitted)
        return state

    return solve


@scorer(metrics=[mean(), stderr()])
def episode_reward():
    async def score(state: TaskState, target: Target) -> Score:
        reward = state.store.get("reward", -1.0)
        submitted = state.store.get("submitted")
        return Score(
            value=reward,
            answer=submitted or "",
            explanation="no program was submitted" if submitted is None
            else "improvement over tuned NN+GD on the hidden pool",
        )

    return score


@task
def searchrl(budget: int = 20, max_turns: int = 80, base_url: str | None = None,
             episodes: int = 1) -> Task:
    """Each sample is one search episode; use --epochs or `episodes` for repeats."""
    return Task(
        dataset=[Sample(input="Find a learning program that beats NN+GD.", id=f"episode-{i}")
                 for i in range(episodes)],
        solver=searchrl_agent(budget=budget, max_turns=max_turns, base_url=base_url),
        scorer=episode_reward(),
    )
