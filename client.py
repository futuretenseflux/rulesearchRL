# SPDX-License-Identifier: BSD-3-Clause

"""Client for the searchrl environment.

Example:
    >>> from searchrl import SearchRLEnv
    >>> with SearchRLEnv(base_url="http://localhost:8000").sync() as env:
    ...     first = env.reset()
    ...     seed = first.observation.seed_program
    ...     print(env.call_tool("evaluate", program=seed)["overall"])
    ...     result = env.step(CallToolAction(tool_name="submit", arguments={"program": seed}))
    ...     print(result.reward, result.done)
"""

from openenv.core.mcp_client import MCPToolClient


class SearchRLEnv(MCPToolClient):
    """Tool-calling client: ``list_tools()``, ``call_tool(name, **kwargs)``, ``reset()``, ``step()``.

    ``reset(budget=..., check_limit=..., max_calls=...)`` passes episode options
    to the server. Use ``step(CallToolAction(...))`` rather than ``call_tool``
    when you need the reward and done flag, as on ``submit``.
    """
