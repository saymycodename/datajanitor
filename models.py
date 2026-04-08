"""Pydantic models for the DataJanitor environment."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import Field

from openenv.core.env_server.types import Action, Observation, State


class DataJanitorAction(Action):
    """Agent action for data cleaning operations.

    Supported action_type values:
        inspect   — View table schema, sample rows, and statistics
        query     — Execute a SQL query against the data
        transform — Apply a structured data transformation
        validate  — Run all quality checks and get a detailed report
        submit    — Submit the cleaned data for final grading
    """

    action_type: str = Field(
        default="inspect",
        description="One of: inspect, query, transform, validate, submit",
    )
    target_table: str = Field(
        default="main",
        description="Which table to operate on",
    )
    query: str = Field(
        default="",
        description="SQL query string (for action_type='query')",
    )
    transform_type: str = Field(
        default="",
        description="Transformation type (for action_type='transform')",
    )
    column: str = Field(
        default="",
        description="Target column name (for column-specific transforms)",
    )
    params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional parameters for the transform",
    )


class DataJanitorObservation(Observation):
    """Observation returned after each environment step."""

    task_description: str = Field(default="", description="Task description (on reset)")
    output: str = Field(default="", description="Human-readable result of the action")
    quality_score: float = Field(default=0.0, description="Current data quality 0.0-1.0")
    issues: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Remaining quality issues with name, description, severity",
    )
    tables: List[str] = Field(default_factory=list, description="Available table names")
    row_count: int = Field(default=0, description="Rows in the primary table")
    column_count: int = Field(default=0, description="Columns in the primary table")
    step_number: int = Field(default=0, description="Current step in the episode")
    max_steps: int = Field(default=50, description="Maximum steps for this task")
    action_history: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Recent actions and their reward deltas (last 10)",
    )


class DataJanitorState(State):
    """Server-side episode state."""

    task_id: str = Field(default="", description="Active task identifier")
    quality_score: float = Field(default=0.0, description="Current quality score")
    issues_remaining: int = Field(default=0, description="Number of unresolved issues")
    transforms_applied: int = Field(default=0, description="Transforms executed so far")
