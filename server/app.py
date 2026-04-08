"""FastAPI application for the DataJanitor environment."""

from __future__ import annotations

from openenv.core.env_server.http_server import create_app

try:
    from models import DataJanitorAction, DataJanitorObservation
    from server.environment import DataJanitorEnvironment
except ImportError:
    from ..models import DataJanitorAction, DataJanitorObservation
    from .environment import DataJanitorEnvironment


def create_datajanitor_environment() -> DataJanitorEnvironment:
    return DataJanitorEnvironment()


app = create_app(
    create_datajanitor_environment,
    DataJanitorAction,
    DataJanitorObservation,
    env_name="datajanitor",
    max_concurrent_envs=4,
)


def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DataJanitor environment server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    main(host=args.host, port=args.port)
