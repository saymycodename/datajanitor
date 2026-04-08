"""Core DataJanitor environment implementing the OpenEnv spec."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment

try:
    from models import DataJanitorAction, DataJanitorObservation, DataJanitorState
    from server.data_engine import DataEngine
    from server.tasks import get_task, list_tasks
except ImportError:
    from ..models import DataJanitorAction, DataJanitorObservation, DataJanitorState
    from .data_engine import DataEngine
    from .tasks import get_task, list_tasks


class DataJanitorEnvironment(Environment):
    """RL environment for tabular data cleaning.

    The agent receives dirty data and must apply cleaning operations
    (inspect, query, transform, validate, submit) to maximize a
    deterministic quality score produced by task-specific graders.
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self) -> None:
        super().__init__()
        self._state = DataJanitorState()
        self._engine: Optional[DataEngine] = None
        self._task = None
        self._quality_score: float = 0.0
        self._max_steps: int = 50
        self._explore_count: int = 0

    # ------------------------------------------------------------------
    # OpenEnv interface
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task_id: Optional[str] = None,
        **kwargs: Any,
    ) -> DataJanitorObservation:
        task_id = task_id or kwargs.get("task_name") or "basic_cleanup"
        effective_seed = seed if seed is not None else 42

        self._task = get_task(task_id)
        self._engine = DataEngine()
        self._explore_count = 0

        tables = self._task.generate_data(seed=effective_seed)
        for name, df in tables.items():
            self._engine.load_table(name, df)

        self._quality_score, issues = self._task.evaluate(self._engine)
        self._max_steps = self._task.max_steps

        self._state = DataJanitorState(
            episode_id=episode_id or str(uuid4()),
            step_count=0,
            task_id=task_id,
            quality_score=self._quality_score,
            issues_remaining=len(issues),
            transforms_applied=0,
        )

        inspect_output = self._engine.inspect("main")
        validation = self._format_validation(self._quality_score, issues)

        task_info = (
            f"Task: {self._task.name} [{self._task.difficulty}]\n"
            f"Max steps: {self._max_steps}\n\n"
            f"{self._task.description}\n\n"
            f"{inspect_output}\n\n"
            f"{validation}\n\n"
            f"Available actions: inspect, query, transform, validate, submit\n"
            f"Type transform with empty transform_type to see available transforms."
        )

        main_df = self._engine.get_table("main")
        return DataJanitorObservation(
            task_description=self._task.description,
            output=task_info,
            quality_score=self._quality_score,
            issues=self._sanitize_issues(issues),
            tables=list(self._engine.tables.keys()),
            row_count=len(main_df),
            column_count=len(main_df.columns),
            step_number=0,
            max_steps=self._max_steps,
            done=False,
            reward=0.0,
        )

    def step(
        self,
        action: DataJanitorAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> DataJanitorObservation:
        self._state.step_count += 1
        old_score = self._quality_score

        output = self._execute_action(action)

        self._quality_score, issues = self._task.evaluate(self._engine)
        quality_delta = self._quality_score - old_score

        reward = self._compute_reward(action, quality_delta)

        done = (
            action.action_type == "submit"
            or self._state.step_count >= self._max_steps
        )

        if done:
            reward = self._quality_score

        self._state.quality_score = self._quality_score
        self._state.issues_remaining = len(issues)
        if action.action_type == "transform":
            self._state.transforms_applied += 1

        try:
            main_df = self._engine.get_table("main")
            row_count = len(main_df)
            col_count = len(main_df.columns)
        except KeyError:
            row_count = 0
            col_count = 0

        return DataJanitorObservation(
            task_description="",
            output=output,
            quality_score=self._quality_score,
            issues=self._sanitize_issues(issues),
            tables=list(self._engine.tables.keys()),
            row_count=row_count,
            column_count=col_count,
            step_number=self._state.step_count,
            max_steps=self._max_steps,
            done=done,
            reward=reward,
        )

    @property
    def state(self) -> DataJanitorState:
        return self._state

    def close(self) -> None:
        self._engine = None
        self._task = None

    # ------------------------------------------------------------------
    # Action dispatch
    # ------------------------------------------------------------------

    def _execute_action(self, action: DataJanitorAction) -> str:
        try:
            if action.action_type == "inspect":
                return self._engine.inspect(action.target_table)
            elif action.action_type == "query":
                return self._engine.query(action.query)
            elif action.action_type == "transform":
                return self._engine.transform(
                    action.target_table,
                    action.transform_type,
                    action.column,
                    action.params,
                )
            elif action.action_type == "validate":
                score, issues = self._task.evaluate(self._engine)
                return self._format_validation(score, issues)
            elif action.action_type == "submit":
                return (
                    f"Data submitted.\n"
                    f"Final quality score: {self._quality_score:.4f}\n"
                    f"Transforms applied: {self._state.transforms_applied}\n"
                    f"Steps used: {self._state.step_count}/{self._max_steps}"
                )
            else:
                return (
                    f"Unknown action_type '{action.action_type}'. "
                    f"Use: inspect, query, transform, validate, submit"
                )
        except Exception as exc:
            return f"Error executing action: {exc}"

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _compute_reward(self, action: DataJanitorAction, quality_delta: float) -> float:
        """Intermediate reward signal — provides partial progress feedback.

        - inspect / query:  small exploration bonus (diminishing)
        - transform:        quality delta (positive = improvement, negative = degradation)
        - validate / other: zero
        """
        if action.action_type in ("inspect", "query"):
            self._explore_count += 1
            if self._explore_count <= 10:
                return 0.005
            return 0.0
        elif action.action_type == "transform":
            return quality_delta
        return 0.0

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_validation(score: float, issues: List[Dict[str, Any]]) -> str:
        lines = [
            "=== Data Quality Report ===",
            f"Overall Score: {score:.4f} / 1.0000",
            "",
        ]
        if not issues:
            lines.append("All quality checks passed. Data is clean!")
        else:
            lines.append(f"Issues Found ({len(issues)}):")
            for issue in issues:
                icon = {"high": "!!!", "medium": " !!", "low": "  !"}.get(
                    issue.get("severity", ""), "  ?"
                )
                lines.append(f"  [{icon}] {issue['name']}  (score: {issue.get('score', '?'):.2f})")
                lines.append(f"        {issue['description']}")
        return "\n".join(lines)

    @staticmethod
    def _sanitize_issues(issues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            {
                "name": i["name"],
                "description": i["description"],
                "severity": i["severity"],
                "score": i.get("score", 0.0),
            }
            for i in issues
        ]
