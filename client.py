"""HTTP client for the DataJanitor environment."""

from __future__ import annotations

from typing import Any, Dict

from openenv.core.client_types import StepResult
from openenv.core.env_client import EnvClient
from openenv.core.env_server.types import State

try:
    from models import DataJanitorAction, DataJanitorObservation, DataJanitorState
except ImportError:
    from .models import DataJanitorAction, DataJanitorObservation, DataJanitorState


class DataJanitorEnv(EnvClient[DataJanitorAction, DataJanitorObservation, DataJanitorState]):
    """Async HTTP client for interacting with a running DataJanitor server."""

    def _step_payload(self, action: DataJanitorAction) -> Dict[str, Any]:
        return {
            "action_type": action.action_type,
            "target_table": action.target_table,
            "query": action.query,
            "transform_type": action.transform_type,
            "column": action.column,
            "params": action.params,
        }

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[DataJanitorObservation]:
        obs_data = payload.get("observation", {})
        observation = DataJanitorObservation(
            task_description=obs_data.get("task_description", ""),
            output=obs_data.get("output", ""),
            quality_score=obs_data.get("quality_score", 0.0),
            issues=obs_data.get("issues", []),
            tables=obs_data.get("tables", []),
            row_count=obs_data.get("row_count", 0),
            column_count=obs_data.get("column_count", 0),
            step_number=obs_data.get("step_number", 0),
            max_steps=obs_data.get("max_steps", 50),
            action_history=obs_data.get("action_history", []),
            done=payload.get("done", False),
            reward=payload.get("reward"),
            metadata=obs_data.get("metadata", {}),
        )
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict[str, Any]) -> DataJanitorState:
        return DataJanitorState(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
            task_id=payload.get("task_id", ""),
            quality_score=payload.get("quality_score", 0.0),
            issues_remaining=payload.get("issues_remaining", 0),
            transforms_applied=payload.get("transforms_applied", 0),
        )
