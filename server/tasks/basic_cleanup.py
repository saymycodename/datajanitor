"""Task 1 — Basic Cleanup (Easy): Employee directory with common data quality issues."""

from __future__ import annotations

import re
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

try:
    from server.tasks.base import QualityCheck, Task
    from server.data_engine import DataEngine
except ImportError:
    from .base import QualityCheck, Task
    from ..data_engine import DataEngine

FIRST_NAMES = [
    "Alice", "Bob", "Charlie", "Diana", "Edward", "Fiona", "George", "Hannah",
    "Ivan", "Julia", "Kevin", "Laura", "Michael", "Nancy", "Oscar", "Patricia",
    "Quinn", "Rachel", "Samuel", "Tina", "Victor", "Wendy", "Xavier", "Yolanda",
    "Zachary", "Adrian", "Brenda", "Craig", "Donna", "Eric", "Felicia", "Grant",
    "Helen", "Ian", "Janet", "Keith", "Lisa", "Mark", "Nina", "Oliver",
    "Paula", "Ralph", "Susan", "Thomas", "Uma", "Vincent", "Whitney", "Aaron",
    "Bianca", "Derek",
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
    "Rodriguez", "Martinez", "Anderson", "Taylor", "Thomas", "Hernandez", "Moore",
    "Martin", "Jackson", "Thompson", "White", "Lopez", "Lee", "Gonzalez", "Harris",
    "Clark", "Lewis", "Robinson", "Walker", "Perez", "Hall", "Young", "Allen",
    "Sanchez", "Wright", "King", "Scott", "Green", "Baker", "Adams", "Nelson",
    "Hill", "Ramirez", "Campbell", "Mitchell", "Roberts", "Carter", "Phillips",
    "Evans", "Turner", "Torres", "Parker",
]

DEPARTMENTS = [
    "Engineering", "Marketing", "Sales", "Human Resources",
    "Finance", "Operations", "Legal", "Customer Support",
]

PLACEHOLDER_VALUES = frozenset(
    {"n/a", "na", "null", "none", "", "-", "not provided", "tbd", "unknown", "nan"}
)


def _is_placeholder(val: Any) -> bool:
    if pd.isna(val):
        return False
    return isinstance(val, str) and val.strip().lower() in PLACEHOLDER_VALUES


def _count_placeholders(series: pd.Series) -> int:
    return int(series.apply(_is_placeholder).sum())


# ---------------------------------------------------------------------------
# Quality check functions
# ---------------------------------------------------------------------------

def check_no_placeholders(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    total_cells = df.shape[0] * df.shape[1]
    placeholder_count = sum(_count_placeholders(df[c]) for c in df.columns)
    if placeholder_count == 0:
        return 1.0, "No placeholder strings found"
    score = 1.0 - placeholder_count / total_cells
    return score, f"{placeholder_count} cells contain placeholder strings (N/A, null, etc.)"


def check_required_fields(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    required = ["name", "email", "department"]
    existing = [c for c in required if c in df.columns]
    if not existing:
        return 0.0, "Required columns (name, email, department) are missing"
    total = len(df) * len(existing)
    null_count = 0
    details = {}
    for col in existing:
        n = int(df[col].isnull().sum())
        if n > 0:
            details[col] = n
            null_count += n
    if null_count == 0:
        return 1.0, "All required fields are populated"
    score = 1.0 - null_count / total
    return score, f"Null values in required columns: {details}"


def check_email_format(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    if "email" not in df.columns:
        return 0.0, "Column 'email' not found"
    emails = df["email"].dropna()
    if len(emails) == 0:
        return 0.0, "All email values are null"
    pattern = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    valid = int(emails.apply(lambda x: bool(pattern.match(str(x).strip()))).sum())
    total = len(df)
    if valid == total:
        return 1.0, "All emails have valid format"
    score = valid / total
    return score, f"{total - valid}/{total} emails have invalid format"


def check_department_consistency(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    if "department" not in df.columns:
        return 0.0, "Column 'department' not found"
    non_null = df["department"].dropna()
    non_placeholder = non_null[~non_null.apply(_is_placeholder)]
    if len(non_placeholder) == 0:
        return 0.0, "No valid department values"
    title_case = non_placeholder.apply(lambda x: x == x.strip().title())
    valid = int(title_case.sum())
    total = len(df)
    if valid == total:
        return 1.0, "All departments use consistent title case"
    variants = non_placeholder.str.strip().str.lower().value_counts()
    score = valid / total
    return score, (
        f"{total - valid}/{total} departments have inconsistent casing. "
        f"Unique (lowered): {dict(variants.head(8))}"
    )


def check_valid_ages(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    if "age" not in df.columns:
        return 0.0, "Column 'age' not found"
    total = len(df)
    valid = 0
    bad_examples = []
    for val in df["age"]:
        try:
            age = int(float(str(val)))
            if 18 <= age <= 100:
                valid += 1
            else:
                if len(bad_examples) < 5:
                    bad_examples.append(str(val))
        except (ValueError, TypeError):
            if len(bad_examples) < 5:
                bad_examples.append(str(val))
    if valid == total:
        return 1.0, "All age values are valid integers in range 18-100"
    score = valid / total
    return score, (
        f"{total - valid}/{total} ages are invalid. "
        f"Examples: {bad_examples}"
    )


def check_clean_whitespace(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    str_cols = df.select_dtypes(include=["object"]).columns
    total = 0
    dirty = 0
    for col in str_cols:
        non_null = df[col].dropna()
        total += len(non_null)
        ws_issues = non_null.apply(
            lambda x: isinstance(x, str) and (x != x.strip() or "  " in x)
        )
        dirty += int(ws_issues.sum())
    if total == 0:
        return 1.0, "No string data to check"
    if dirty == 0:
        return 1.0, "No whitespace issues found"
    score = 1.0 - dirty / total
    return score, f"{dirty}/{total} string values have whitespace issues"


def check_date_format(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    if "hire_date" not in df.columns:
        return 0.0, "Column 'hire_date' not found"
    total = len(df)
    iso_pattern = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    valid = int(df["hire_date"].dropna().apply(lambda x: bool(iso_pattern.match(str(x).strip()))).sum())
    null_count = int(df["hire_date"].isnull().sum())
    if valid == total:
        return 1.0, "All dates in YYYY-MM-DD format"
    score = valid / total
    bad_count = total - valid
    return score, f"{bad_count}/{total} dates not in YYYY-MM-DD format ({null_count} null)"


# ---------------------------------------------------------------------------
# Task class
# ---------------------------------------------------------------------------

class BasicCleanupTask(Task):
    def __init__(self) -> None:
        super().__init__(
            task_id="basic_cleanup",
            name="Employee Directory Cleanup",
            description=(
                "You have been given an employee directory dataset with 100 records. "
                "The data has several quality issues that need to be fixed:\n"
                "• Placeholder strings ('N/A', 'null', etc.) instead of proper null values\n"
                "• Missing values in required columns (name, email, department)\n"
                "• Invalid or malformed email addresses\n"
                "• Inconsistent department name casing\n"
                "• Non-numeric or out-of-range age values\n"
                "• Leading/trailing/excessive whitespace in text fields\n"
                "• Inconsistent date formats in hire_date\n\n"
                "Clean the data to maximize the quality score, then submit."
            ),
            difficulty="easy",
            max_steps=30,
            quality_checks=[
                QualityCheck("No Placeholder Strings", "Cells must not contain N/A, null, none, etc.", 0.15, check_no_placeholders),
                QualityCheck("Required Fields Complete", "name, email, department must not be null", 0.20, check_required_fields),
                QualityCheck("Valid Email Format", "Emails must match user@domain.tld pattern", 0.15, check_email_format),
                QualityCheck("Consistent Departments", "Department names must use title case", 0.15, check_department_consistency),
                QualityCheck("Valid Age Values", "Ages must be integers between 18 and 100", 0.15, check_valid_ages),
                QualityCheck("Clean Whitespace", "No leading/trailing/double whitespace in strings", 0.10, check_clean_whitespace),
                QualityCheck("ISO Date Format", "hire_date must be YYYY-MM-DD", 0.10, check_date_format),
            ],
        )

    def generate_data(self, seed: int = 42) -> Dict[str, pd.DataFrame]:
        rng = np.random.default_rng(seed)
        n = 100

        first = rng.choice(FIRST_NAMES, n)
        last = rng.choice(LAST_NAMES, n)
        names = [f"{f} {l}" for f, l in zip(first, last)]
        emails = [f"{f.lower()}.{l.lower()}@company.com" for f, l in zip(first, last)]
        phones = [
            f"{rng.integers(200, 999)}-{rng.integers(100, 999)}-{rng.integers(1000, 9999)}"
            for _ in range(n)
        ]
        departments = rng.choice(DEPARTMENTS, n).tolist()
        ages = rng.integers(22, 65, size=n).tolist()
        salaries = (rng.integers(40, 150, size=n) * 1000.0).tolist()

        from datetime import datetime, timedelta

        base_date = datetime(2015, 1, 1)
        hire_dates = [
            (base_date + timedelta(days=int(rng.integers(0, 3650)))).strftime("%Y-%m-%d")
            for _ in range(n)
        ]

        df = pd.DataFrame(
            {
                "id": list(range(1, n + 1)),
                "name": names,
                "email": emails,
                "phone": phones,
                "department": departments,
                "age": [str(a) for a in ages],
                "salary": salaries,
                "hire_date": hire_dates,
            }
        )

        # --- Aggressive Corruptions (target initial quality ~0.40-0.50) ---

        # 1. Whitespace in ~35 names
        ws_idx = rng.choice(n, 35, replace=False)
        for idx in ws_idx:
            variant = rng.integers(0, 4)
            name = df.at[idx, "name"]
            if variant == 0:
                df.at[idx, "name"] = "  " + name
            elif variant == 1:
                df.at[idx, "name"] = name + "   "
            elif variant == 2:
                df.at[idx, "name"] = "  " + name + "  "
            else:
                parts = name.split(" ", 1)
                df.at[idx, "name"] = parts[0] + "  " + (parts[1] if len(parts) > 1 else "")

        # 2. Replace ~35 emails with placeholders / null
        email_bad = rng.choice(n, 35, replace=False)
        bad_email_pool = ["N/A", "n/a", "null", "none", "", "-", "not provided", "unknown"]
        for idx in email_bad:
            df.at[idx, "email"] = rng.choice(bad_email_pool)

        # 3. Replace ~20 phones with placeholders
        phone_bad = rng.choice(n, 20, replace=False)
        for idx in phone_bad:
            df.at[idx, "phone"] = rng.choice(["N/A", "null", "none", "", "-"])

        # 4. Mess up ALL department casing
        for idx in range(n):
            dept = df.at[idx, "department"]
            if dept is None or (isinstance(dept, float) and pd.isna(dept)):
                continue
            v = rng.integers(0, 3)
            if v == 0:
                df.at[idx, "department"] = dept.upper()
            elif v == 1:
                df.at[idx, "department"] = dept.lower()
            else:
                df.at[idx, "department"] = dept.swapcase()

        # 5. Non-numeric / out-of-range ages (~25 rows)
        age_bad = rng.choice(n, 25, replace=False)
        bad_age_pool = [
            "twenty-five", "thirty", "N/A", "unknown", "-1", "999",
            "", "forty", "n/a", "null", "0", "150", "two hundred",
        ]
        for idx in age_bad:
            df.at[idx, "age"] = rng.choice(bad_age_pool)

        # 6. Mixed date formats (~35 rows)
        date_bad = rng.choice(n, 35, replace=False)
        for idx in date_bad:
            from datetime import datetime as dt

            date_str = df.at[idx, "hire_date"]
            try:
                d = dt.strptime(date_str, "%Y-%m-%d")
            except (ValueError, TypeError):
                continue
            fmt_choice = rng.integers(0, 4)
            if fmt_choice == 0:
                df.at[idx, "hire_date"] = d.strftime("%m/%d/%Y")
            elif fmt_choice == 1:
                df.at[idx, "hire_date"] = d.strftime("%d-%m-%Y")
            elif fmt_choice == 2:
                df.at[idx, "hire_date"] = d.strftime("%b %d, %Y")
            else:
                df.at[idx, "hire_date"] = d.strftime("%m/%d/%y")

        # 7. Null / placeholder departments (~20 rows)
        dept_bad = rng.choice(n, 20, replace=False)
        for idx in dept_bad:
            df.at[idx, "department"] = rng.choice(["N/A", "TBD", "", "null", "none", "-"])

        return {"main": df}
