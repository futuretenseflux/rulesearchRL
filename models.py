# SPDX-License-Identifier: BSD-3-Clause

"""Data models for the searchrl environment.

Agents act through MCP tool calls (``CallToolAction``) and receive
``CallToolObservation`` results, both from OpenEnv. The only searchrl-specific
type is the observation returned by ``reset``.
"""

from typing import Any, Dict

from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation
from openenv.core.env_server.types import Observation
from pydantic import Field

__all__ = ["CallToolAction", "CallToolObservation", "SearchRLObservation"]


class SearchRLObservation(Observation):
    """What an agent sees at the start of an episode."""

    instructions: str = Field(default="", description="Task, program format and op reference")
    seed_program: str = Field(default="", description="The NN+GD seed program, a valid starting point")
    baseline: Dict[str, Any] = Field(
        default_factory=dict,
        description="NN+GD configuration per kind (class, reg), tuned on the visible pool",
    )
    seed_score: Dict[str, Any] = Field(
        default_factory=dict, description="The seed program's visible score against tuned NN+GD"
    )
    budget: Dict[str, int] = Field(default_factory=dict, description="Evaluations, checks and calls allowed")
