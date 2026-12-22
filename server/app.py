# SPDX-License-Identifier: BSD-3-Clause

"""FastAPI application for the searchrl environment.

Endpoints (from OpenEnv): POST /reset, POST /step, GET /state, GET /schema,
WS /ws for persistent sessions, and /mcp.

Run locally:
    uv run --project . server
    python -m searchrl.server.app --port 8000
"""

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:  # pragma: no cover
    raise ImportError("openenv is required. Install dependencies with `uv sync`.") from e

try:
    from ..models import CallToolAction, CallToolObservation, SearchRLObservation
    from .searchrl_environment import SearchRLEnvironment
except ImportError:  # running as top-level `server` package (Docker layout)
    from searchrl.models import CallToolAction, CallToolObservation, SearchRLObservation
    from searchrl.server.searchrl_environment import SearchRLEnvironment


app = create_app(
    SearchRLEnvironment,
    CallToolAction,
    CallToolObservation,
    env_name="searchrl",
    max_concurrent_envs=4,
    reset_observation_cls=SearchRLObservation,
)


def main():
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
