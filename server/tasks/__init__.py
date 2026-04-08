"""Task registry for the DataJanitor environment."""

from __future__ import annotations

from typing import Dict

try:
    from server.tasks.base import Task
    from server.tasks.basic_cleanup import BasicCleanupTask
    from server.tasks.schema_wrangling import SchemaWranglingTask
    from server.tasks.financial_audit import FinancialAuditTask
except ImportError:
    from .base import Task
    from .basic_cleanup import BasicCleanupTask
    from .schema_wrangling import SchemaWranglingTask
    from .financial_audit import FinancialAuditTask

TASK_REGISTRY: Dict[str, type] = {
    "basic_cleanup": BasicCleanupTask,
    "schema_wrangling": SchemaWranglingTask,
    "financial_audit": FinancialAuditTask,
}


def get_task(task_id: str) -> Task:
    """Instantiate a task by its identifier."""
    if task_id not in TASK_REGISTRY:
        available = ", ".join(sorted(TASK_REGISTRY))
        raise ValueError(f"Unknown task '{task_id}'. Available: {available}")
    return TASK_REGISTRY[task_id]()


def list_tasks() -> list[str]:
    return sorted(TASK_REGISTRY)
