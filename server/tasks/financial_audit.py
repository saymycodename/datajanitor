"""Task 3 — Financial Audit (Easy): Invoice records with structured, well-separated issues."""

from __future__ import annotations

import re
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from faker import Faker

try:
    from server.tasks.base import QualityCheck, Task
    from server.data_engine import DataEngine
except ImportError:
    from .base import QualityCheck, Task
    from ..data_engine import DataEngine

EXPENSE_CATEGORIES = [
    "Software Licenses", "Hardware", "Consulting", "Travel", "Office Supplies",
    "Marketing", "Training", "Maintenance", "Cloud Services", "Professional Services",
]


# ---------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------

def check_no_duplicate_invoices(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    id_col = next((c for c in df.columns if "invoice" in c.lower() and "id" in c.lower()), None)
    if id_col is None:
        return 0.5, "Cannot identify invoice_id column"
    dup_count = int(df.duplicated(subset=[id_col], keep="first").sum())
    if dup_count == 0:
        return 1.0, "No duplicate invoices"
    return max(0.0, 1.0 - dup_count / len(df)), f"{dup_count} duplicate invoice IDs found"


def check_tax_calculations(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    needed = {"subtotal", "tax_rate", "tax_amount"}
    cols = {c.lower(): c for c in df.columns}
    if not needed.issubset(cols):
        return 0.5, f"Missing columns for tax check. Have: {list(df.columns)}"
    total = len(df)
    valid = 0
    for _, row in df.iterrows():
        try:
            expected = round(float(row[cols["subtotal"]]) * float(row[cols["tax_rate"]]), 2)
            if abs(float(row[cols["tax_amount"]]) - expected) < 0.02:
                valid += 1
        except (ValueError, TypeError):
            pass
    if valid == total:
        return 1.0, "All tax calculations are correct"
    return valid / total, f"{total - valid}/{total} rows have incorrect tax_amount"


def check_total_calculations(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    needed = {"subtotal", "tax_amount", "total"}
    cols = {c.lower(): c for c in df.columns}
    if not needed.issubset(cols):
        return 0.5, "Missing columns for total check"
    total_rows = len(df)
    valid = 0
    for _, row in df.iterrows():
        try:
            expected = round(float(row[cols["subtotal"]]) + float(row[cols["tax_amount"]]), 2)
            if abs(float(row[cols["total"]]) - expected) < 0.02:
                valid += 1
        except (ValueError, TypeError):
            pass
    if valid == total_rows:
        return 1.0, "All totals equal subtotal + tax_amount"
    return valid / total_rows, f"{total_rows - valid}/{total_rows} rows have incorrect total"


def check_status_consistency(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    required = ["status", "amount_paid", "total"]
    if not all(c in df.columns for c in required):
        return 0.5, "Missing columns for status consistency check"
    total_rows = len(df)
    valid = 0
    for _, row in df.iterrows():
        try:
            status = str(row["status"]).strip().lower()
            paid = float(row["amount_paid"])
            total_val = float(row["total"])
            if status == "paid" and paid >= total_val - 0.01:
                valid += 1
            elif status in ("pending", "overdue") and paid < total_val - 0.01:
                valid += 1
        except (ValueError, TypeError):
            pass
    if valid == total_rows:
        return 1.0, "Payment status is consistent with amount_paid vs total"
    return valid / total_rows, f"{total_rows - valid}/{total_rows} rows have status/payment mismatch"


def check_date_logic(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    if not all(c in df.columns for c in ("invoice_date", "due_date")):
        return 0.5, "Missing date columns"
    total_rows = len(df)
    valid = 0
    issues: dict[str, int] = {"future_invoice": 0, "due_before_invoice": 0, "bad_format": 0}
    for _, row in df.iterrows():
        try:
            inv = pd.to_datetime(str(row["invoice_date"]).strip())
            due = pd.to_datetime(str(row["due_date"]).strip())
            ok = True
            if inv > pd.Timestamp.now():
                issues["future_invoice"] += 1
                ok = False
            if due < inv:
                issues["due_before_invoice"] += 1
                ok = False
            if ok:
                valid += 1
        except Exception:
            issues["bad_format"] += 1
    if valid == total_rows:
        return 1.0, "All dates are logically consistent"
    return valid / total_rows, f"Date issues: {dict((k, v) for k, v in issues.items() if v)}"


def check_positive_amounts(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    amount_cols = [c for c in df.columns if any(
        k in c.lower() for k in ("subtotal", "tax_amount", "total", "amount_paid")
    )]
    if not amount_cols:
        return 0.5, "No amount columns found"
    total = len(df) * len(amount_cols)
    negative = sum(
        1 for col in amount_cols for val in df[col]
        if pd.notna(val) and float(val) < 0
    )
    if negative == 0:
        return 1.0, "All monetary amounts are non-negative"
    return 1.0 - negative / total, f"{negative} negative monetary values found"


def check_customer_references(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    if not all(c in df.columns for c in ("customer_id", "customer_name")):
        return 0.5, "Missing customer columns"
    pairs = df[["customer_id", "customer_name"]].dropna().drop_duplicates()
    id_to_names = pairs.groupby("customer_id")["customer_name"].nunique()
    inconsistent = int((id_to_names > 1).sum())
    total_ids = len(id_to_names)
    if inconsistent == 0:
        return 1.0, "All customer IDs map to a single customer name"
    return 1.0 - inconsistent / max(total_ids, 1), (
        f"{inconsistent}/{total_ids} customer IDs map to multiple names"
    )


def check_no_nulls_required(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    required = [c for c in ("invoice_id", "customer_id", "subtotal", "total", "status") if c in df.columns]
    if not required:
        return 0.5, "Required columns not found"
    total = len(df) * len(required)
    nulls = sum(int(df[c].isnull().sum()) for c in required)
    if nulls == 0:
        return 1.0, "No nulls in required invoice fields"
    return 1.0 - nulls / total, f"{nulls} null values in required columns {required}"


def check_consistent_categories(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    if "category" not in df.columns:
        return 0.5, "No category column"
    clean_set = set(EXPENSE_CATEGORIES)
    non_null = df["category"].dropna()
    valid = int(non_null.isin(clean_set).sum())
    total = len(df)
    if valid == total:
        return 1.0, "All categories are from the standard set"
    bad = non_null[~non_null.isin(clean_set)].unique()[:6]
    return valid / total, f"{total - valid}/{total} non-standard categories. Examples: {list(bad)}"


def check_currency_consistency(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    if "currency" not in df.columns:
        return 0.5, "No currency column"
    valid_currencies = {"USD", "EUR", "GBP"}
    non_null = df["currency"].dropna()
    valid = int(non_null.isin(valid_currencies).sum())
    total = len(df)
    if valid == total:
        return 1.0, "All currencies are valid (USD/EUR/GBP)"
    bad = non_null[~non_null.isin(valid_currencies)].unique()[:5]
    return valid / total, f"{total - valid}/{total} invalid currencies. Examples: {list(bad)}"


# ---------------------------------------------------------------------------
# Task class
# ---------------------------------------------------------------------------

class FinancialAuditTask(Task):
    def __init__(self) -> None:
        super().__init__(
            task_id="financial_audit",
            name="Financial Invoice Audit",
            description=(
                "You are auditing a dataset of 300 invoice records. "
                "The data has serious quality and consistency problems:\n"
                "• Duplicate invoice records\n"
                "• Tax calculation errors (tax_amount ≠ subtotal × tax_rate)\n"
                "• Total calculation errors (total ≠ subtotal + tax_amount)\n"
                "• Status inconsistencies (marked 'paid' but amount_paid < total)\n"
                "• Date logic violations (due_date before invoice_date, future dates)\n"
                "• Negative monetary amounts\n"
                "• Customer ID → name mapping inconsistencies\n"
                "• Null values in required fields\n"
                "• Non-standard expense categories\n"
                "• Invalid currency codes\n\n"
                "Fix all issues to pass the audit. This requires understanding "
                "relationships between fields — not just column-level fixes."
            ),
            difficulty="easy",
            max_steps=50,
            quality_checks=[
                QualityCheck("No Duplicate Invoices", "Each invoice_id must be unique", 0.12, check_no_duplicate_invoices),
                QualityCheck("Tax Calculations", "tax_amount must equal subtotal × tax_rate (±$0.01)", 0.12, check_tax_calculations),
                QualityCheck("Total Calculations", "total must equal subtotal + tax_amount (±$0.01)", 0.10, check_total_calculations),
                QualityCheck("Status Consistency", "paid ↔ amount_paid ≥ total, pending/overdue ↔ amount_paid < total", 0.12, check_status_consistency),
                QualityCheck("Date Logic", "due_date ≥ invoice_date, invoice_date ≤ today", 0.10, check_date_logic),
                QualityCheck("Positive Amounts", "All monetary values must be non-negative", 0.08, check_positive_amounts),
                QualityCheck("Customer References", "Each customer_id maps to exactly one customer_name", 0.10, check_customer_references),
                QualityCheck("Required Fields", "invoice_id, customer_id, subtotal, total, status not null", 0.10, check_no_nulls_required),
                QualityCheck("Standard Categories", "Categories must match the canonical expense list", 0.08, check_consistent_categories),
                QualityCheck("Valid Currencies", "Currency must be USD, EUR, or GBP", 0.08, check_currency_consistency),
            ],
        )

    def generate_data(self, seed: int = 42) -> Dict[str, pd.DataFrame]:
        fake = Faker()
        Faker.seed(seed)
        rng = np.random.default_rng(seed)
        n = 300

        # Build a stable customer_id → name mapping
        customer_ids = [f"CUST-{i:04d}" for i in range(1, 21)]
        customer_names = [fake.company() for _ in range(20)]
        cid_to_name = dict(zip(customer_ids, customer_names))

        cids = rng.choice(customer_ids, n).tolist()
        subtotals = np.round(rng.uniform(100, 50_000, n), 2)
        tax_rates = rng.choice([0.05, 0.07, 0.08, 0.10, 0.12, 0.15], n).astype(float)
        tax_amounts = np.round(subtotals * tax_rates, 2)
        totals = np.round(subtotals + tax_amounts, 2)

        statuses = []
        amounts_paid = []
        for i in range(n):
            s = rng.choice(["paid", "pending", "overdue"], p=[0.5, 0.3, 0.2])
            statuses.append(s)
            if s == "paid":
                amounts_paid.append(float(totals[i]))
            elif s == "pending":
                amounts_paid.append(round(float(totals[i]) * rng.uniform(0, 0.5), 2))
            else:
                amounts_paid.append(0.0)

        categories = rng.choice(EXPENSE_CATEGORIES, n).tolist()

        df = pd.DataFrame({
            "invoice_id": [f"INV-{i:05d}" for i in range(1, n + 1)],
            "customer_id": cids,
            "customer_name": [cid_to_name[c] for c in cids],
            "invoice_date": [fake.date_between("-2y", "today").isoformat() for _ in range(n)],
            "due_date": [fake.date_between("today", "+60d").isoformat() for _ in range(n)],
            "subtotal": subtotals.tolist(),
            "tax_rate": tax_rates.tolist(),
            "tax_amount": tax_amounts.tolist(),
            "total": totals.tolist(),
            "amount_paid": amounts_paid,
            "status": statuses,
            "currency": rng.choice(["USD", "EUR", "GBP"], n, p=[0.7, 0.2, 0.1]).tolist(),
            "category": categories,
            "notes": [fake.sentence(nb_words=6) for _ in range(n)],
        })

        # --- Aggressive Corruptions (target ~0.45 initial quality) ---

        # 1. ~60 duplicate invoices
        dup_rows = df.iloc[rng.choice(n, 60, replace=False)].copy()
        df = pd.concat([df, dup_rows], ignore_index=True)
        N = len(df)

        # 2. ~150 tax calculation errors
        for idx in rng.choice(N, 150, replace=False):
            offset = rng.choice([-0.5, 0.5, -1, 1, -5, 5, 10, -10, 25, -25])
            df.at[idx, "tax_amount"] = round(float(df.at[idx, "tax_amount"]) + offset, 2)

        # 3. ~140 total calculation errors
        for idx in rng.choice(N, 140, replace=False):
            offset = rng.choice([-1, 1, -5, 5, -50, 50, 100, -100])
            df.at[idx, "total"] = round(float(df.at[idx, "total"]) + offset, 2)

        # 4. ~120 status inconsistencies
        for idx in rng.choice(N, 120, replace=False):
            total_val = float(df.at[idx, "total"])
            if df.at[idx, "status"] == "paid":
                df.at[idx, "amount_paid"] = round(total_val * rng.uniform(0, 0.5), 2)
            else:
                df.at[idx, "amount_paid"] = float(total_val)

        # 5. ~100 date logic violations
        for idx in rng.choice(N, 100, replace=False):
            v = rng.integers(0, 3)
            if v == 0:
                df.at[idx, "invoice_date"] = "2027-06-15"
            elif v == 1:
                df.at[idx, "due_date"] = "2022-01-01"
            else:
                df.at[idx, "invoice_date"] = "2028-12-31"

        # 6. ~80 negative amounts
        for idx in rng.choice(N, 80, replace=False):
            col = rng.choice(["subtotal", "tax_amount", "total", "amount_paid"])
            val = float(df.at[idx, col]) if pd.notna(df.at[idx, col]) else 100.0
            df.at[idx, col] = -abs(val)

        # 7. ~60 customer ID/name mismatches
        for idx in rng.choice(N, 60, replace=False):
            df.at[idx, "customer_name"] = rng.choice(customer_names)

        # 8. ~50 null required fields
        null_cols = ["invoice_id", "customer_id", "subtotal", "total", "status"]
        for idx in rng.choice(N, 50, replace=False):
            df.at[idx, rng.choice(null_cols)] = None

        # 9. ~120 non-standard categories
        bad_cats = [
            "software licenses", "HARDWARE", "consulting services",
            "travel expenses", "office", "Mktg", "training & development",
            "maint.", "cloud", "prof. services", "misc", "Other",
            "IT Services", "Subscriptions", "Utilities",
        ]
        for idx in rng.choice(N, 120, replace=False):
            df.at[idx, "category"] = rng.choice(bad_cats)

        # 10. ~60 invalid currencies
        bad_curr = ["usd", "Eur", "US Dollar", "€", "$", "gbp", "JPY", "CAD"]
        for idx in rng.choice(N, 60, replace=False):
            df.at[idx, "currency"] = rng.choice(bad_curr)

        return {"main": df}
