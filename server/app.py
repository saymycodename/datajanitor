"""FastAPI application for the DataJanitor environment."""

import sys
import os

# Ensure the project root is importable regardless of how the module is loaded
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from openenv.core.env_server.http_server import create_app  # noqa: E402

from models import DataJanitorAction, DataJanitorObservation  # noqa: E402
from server.environment import DataJanitorEnvironment  # noqa: E402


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
    main()
