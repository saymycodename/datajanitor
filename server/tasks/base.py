"""Base class for DataJanitor tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Tuple

if TYPE_CHECKING:
    from server.data_engine import DataEngine


@dataclass
class QualityCheck:
    """A single data-quality rule with a deterministic scorer."""

    name: str
    description: str
    weight: float
    check_fn: Callable[["DataEngine"], Tuple[float, str]]

    def evaluate(self, engine: "DataEngine") -> Tuple[float, str]:
        try:
            score, detail = self.check_fn(engine)
            return max(0.0, min(1.0, score)), detail
        except Exception as exc:
            return 0.0, f"Check failed with error: {exc}"


@dataclass
class Task:
    """Abstract base for a cleaning task."""

    task_id: str = ""
    name: str = ""
    description: str = ""
    difficulty: str = "easy"
    max_steps: int = 30
    quality_checks: List[QualityCheck] = field(default_factory=list)

    def generate_data(self, seed: int = 42) -> Dict[str, Any]:
        """Return {table_name: pd.DataFrame} with intentionally dirty data."""
        raise NotImplementedError

    def evaluate(self, engine: "DataEngine") -> Tuple[float, List[Dict[str, Any]]]:
        """Compute weighted quality score and list of remaining issues."""
        total_weight = sum(c.weight for c in self.quality_checks)
        if total_weight == 0:
            return 0.0, []

        weighted_score = 0.0
        issues: List[Dict[str, Any]] = []

        for check in self.quality_checks:
            score, detail = check.evaluate(engine)
            weighted_score += score * check.weight

            if score < 1.0:
                if score < 0.3:
                    severity = "high"
                elif score < 0.7:
                    severity = "medium"
                else:
                    severity = "low"
                issues.append(
                    {
                        "name": check.name,
                        "description": detail,
                        "severity": severity,
                        "score": round(score, 4),
                    }
                )

        final_score = weighted_score / total_weight
        return round(final_score, 6), issues
