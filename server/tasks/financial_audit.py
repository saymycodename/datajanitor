"""Task 3 — Financial Audit (Hard): Invoice records with complex interdependent issues."""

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

CUSTOMER_NAMES = [
    "Acme Corp", "Globex Industries", "Initech LLC", "Umbrella Co", "Wayne Enterprises",
    "Stark Industries", "Cyberdyne Systems", "Soylent Corp", "Massive Dynamic", "Hooli Inc",
    "Pied Piper", "Dunder Mifflin", "Sterling Cooper", "Wonka Industries", "Tyrell Corp",
    "Weyland-Yutani", "InGen Labs", "Oscorp", "LexCorp", "Aperture Science",
]

EXPENSE_CATEGORIES = [
    "Software Licenses", "Hardware", "Consulting", "Travel", "Office Supplies",
    "Marketing", "Training", "Maintenance", "Cloud Services", "Professional Services",
]


# ---------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------

def check_no_duplicate_invoices(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    id_col = "invoice_id" if "invoice_id" in df.columns else next(
        (c for c in df.columns if "invoice" in c.lower() and "id" in c.lower()), None
    )
    if id_col is None:
        return 0.5, "Cannot identify invoice_id column"
    dup_mask = df.duplicated(subset=[id_col], keep="first")
    dup_count = int(dup_mask.sum())
    if dup_count == 0:
        return 1.0, "No duplicate invoices"
    return max(0.0, 1.0 - dup_count / len(df)), f"{dup_count} duplicate invoice IDs found"


def check_tax_calculations(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    needed = {"subtotal", "tax_rate", "tax_amount"}
    cols = {c.lower(): c for c in df.columns}
    if not needed.issubset(set(cols)):
        return 0.5, f"Missing columns for tax check. Have: {list(df.columns)}"
    total = len(df)
    valid = 0
    for _, row in df.iterrows():
        try:
            sub = float(row[cols["subtotal"]])
            rate = float(row[cols["tax_rate"]])
            tax = float(row[cols["tax_amount"]])
            expected = round(sub * rate, 2)
            if abs(tax - expected) < 0.02:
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
    if not needed.issubset(set(cols)):
        return 0.5, f"Missing columns for total check"
    total_rows = len(df)
    valid = 0
    for _, row in df.iterrows():
        try:
            sub = float(row[cols["subtotal"]])
            tax = float(row[cols["tax_amount"]])
            tot = float(row[cols["total"]])
            expected = round(sub + tax, 2)
            if abs(tot - expected) < 0.02:
                valid += 1
        except (ValueError, TypeError):
            pass
    if valid == total_rows:
        return 1.0, "All totals equal subtotal + tax_amount"
    return valid / total_rows, f"{total_rows - valid}/{total_rows} rows have incorrect total"


def check_status_consistency(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    status_col = "status" if "status" in df.columns else None
    paid_col = "amount_paid" if "amount_paid" in df.columns else None
    total_col = "total" if "total" in df.columns else None
    if not all([status_col, paid_col, total_col]):
        return 0.5, "Missing columns for status consistency check"
    total_rows = len(df)
    valid = 0
    for _, row in df.iterrows():
        try:
            status = str(row[status_col]).strip().lower()
            paid = float(row[paid_col])
            total_val = float(row[total_col])
            if status == "paid" and paid >= total_val - 0.01:
                valid += 1
            elif status in ("pending", "overdue") and paid < total_val - 0.01:
                valid += 1
            elif status not in ("paid", "pending", "overdue"):
                pass
            # else inconsistent
        except (ValueError, TypeError):
            pass
    if valid == total_rows:
        return 1.0, "Payment status is consistent with amount_paid vs total"
    return valid / total_rows, f"{total_rows - valid}/{total_rows} rows have status/payment mismatch"


def check_date_logic(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    inv_col = "invoice_date" if "invoice_date" in df.columns else None
    due_col = "due_date" if "due_date" in df.columns else None
    if not all([inv_col, due_col]):
        return 0.5, "Missing date columns"
    total_rows = len(df)
    valid = 0
    issues = {"future_invoice": 0, "due_before_invoice": 0, "bad_format": 0}
    for _, row in df.iterrows():
        try:
            inv = pd.to_datetime(str(row[inv_col]).strip())
            due = pd.to_datetime(str(row[due_col]).strip())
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
    return valid / total_rows, f"Date issues: {dict((k, v) for k, v in issues.items() if v > 0)}"


def check_positive_amounts(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    amount_cols = [c for c in df.columns if any(
        k in c.lower() for k in ("subtotal", "tax_amount", "total", "amount_paid")
    )]
    if not amount_cols:
        return 0.5, "No amount columns found"
    total = len(df) * len(amount_cols)
    negative = 0
    for col in amount_cols:
        for val in df[col]:
            try:
                if float(val) < 0:
                    negative += 1
            except (ValueError, TypeError):
                pass
    if negative == 0:
        return 1.0, "All monetary amounts are non-negative"
    return 1.0 - negative / total, f"{negative} negative monetary values found"


def check_customer_references(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    cid_col = "customer_id" if "customer_id" in df.columns else None
    cname_col = "customer_name" if "customer_name" in df.columns else None
    if not all([cid_col, cname_col]):
        return 0.5, "Missing customer columns"
    pairs = df[[cid_col, cname_col]].dropna().drop_duplicates()
    id_to_names = pairs.groupby(cid_col)[cname_col].nunique()
    inconsistent = int((id_to_names > 1).sum())
    total_ids = len(id_to_names)
    if inconsistent == 0:
        return 1.0, "All customer IDs map to a single customer name"
    return 1.0 - inconsistent / max(total_ids, 1), (
        f"{inconsistent}/{total_ids} customer IDs map to multiple names"
    )


def check_no_nulls_required(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    required = ["invoice_id", "customer_id", "subtotal", "total", "status"]
    existing = [c for c in required if c in df.columns]
    if not existing:
        return 0.5, "Required columns not found"
    total = len(df) * len(existing)
    nulls = sum(int(df[c].isnull().sum()) for c in existing)
    if nulls == 0:
        return 1.0, "No nulls in required invoice fields"
    return 1.0 - nulls / total, f"{nulls} null values in required columns {existing}"


def check_consistent_categories(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    col = "category" if "category" in df.columns else None
    if col is None:
        return 0.5, "No category column"
    clean_set = set(EXPENSE_CATEGORIES)
    non_null = df[col].dropna()
    valid = int(non_null.isin(clean_set).sum())
    total = len(df)
    if valid == total:
        return 1.0, "All categories are from the standard set"
    bad = non_null[~non_null.isin(clean_set)].unique()[:6]
    return valid / total, f"{total - valid}/{total} non-standard categories. Examples: {list(bad)}"


def check_currency_consistency(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    col = "currency" if "currency" in df.columns else None
    if col is None:
        return 0.5, "No currency column"
    non_null = df[col].dropna()
    valid_currencies = {"USD", "EUR", "GBP"}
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
            difficulty="hard",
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
        rng = np.random.default_rng(seed)
        n = 300

        customer_ids = [f"CUST-{i:04d}" for i in range(1, 21)]
        cid_to_name = dict(zip(customer_ids, CUSTOMER_NAMES))

        from datetime import datetime, timedelta

        ids = [f"INV-{i:05d}" for i in range(1, n + 1)]
        cids = rng.choice(customer_ids, n).tolist()
        cnames = [cid_to_name[cid] for cid in cids]

        base_date = datetime(2023, 1, 1)
        inv_dates = [(base_date + timedelta(days=int(rng.integers(0, 730)))).strftime("%Y-%m-%d") for _ in range(n)]
        due_dates = []
        for d_str in inv_dates:
            d = datetime.strptime(d_str, "%Y-%m-%d")
            due = d + timedelta(days=int(rng.integers(15, 60)))
            due_dates.append(due.strftime("%Y-%m-%d"))

        subtotals = np.round(rng.uniform(100.0, 50000.0, n), 2)
        tax_rates = np.round(rng.choice([0.05, 0.07, 0.08, 0.10, 0.12, 0.15], n), 2)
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
        currencies = rng.choice(["USD", "EUR", "GBP"], n, p=[0.7, 0.2, 0.1]).tolist()
        notes = [f"Invoice for {cat.lower()}" for cat in categories]

        df = pd.DataFrame(
            {
                "invoice_id": ids,
                "customer_id": cids,
                "customer_name": cnames,
                "invoice_date": inv_dates,
                "due_date": due_dates,
                "subtotal": subtotals.tolist(),
                "tax_rate": tax_rates.tolist(),
                "tax_amount": tax_amounts.tolist(),
                "total": totals.tolist(),
                "amount_paid": amounts_paid,
                "status": statuses,
                "currency": currencies,
                "category": categories,
                "notes": notes,
            }
        )

        # --- Corruptions ---

        # 1. Duplicate invoices (~15 exact copies)
        dup_idx = rng.choice(n, 15, replace=False)
        dup_rows = df.iloc[dup_idx].copy()
        df = pd.concat([df, dup_rows], ignore_index=True)
        total_rows = len(df)

        # 2. Tax calculation errors (~25 rows)
        tax_bad = rng.choice(total_rows, 25, replace=False)
        for idx in tax_bad:
            offset = rng.choice([-0.50, 0.50, -1.00, 1.00, -5.00, 5.00, 10.00, -10.00])
            df.at[idx, "tax_amount"] = round(float(df.at[idx, "tax_amount"]) + offset, 2)

        # 3. Total calculation errors (~20 rows, some overlap with tax errors)
        total_bad = rng.choice(total_rows, 20, replace=False)
        for idx in total_bad:
            offset = rng.choice([-1.00, 1.00, -5.00, 5.00, -0.01, 0.01, 50.00, -50.00])
            df.at[idx, "total"] = round(float(df.at[idx, "total"]) + offset, 2)

        # 4. Status inconsistencies (~15 rows)
        status_bad = rng.choice(total_rows, 15, replace=False)
        for idx in status_bad:
            current_status = df.at[idx, "status"]
            total_val = float(df.at[idx, "total"])
            if current_status == "paid":
                df.at[idx, "amount_paid"] = round(total_val * rng.uniform(0.0, 0.5), 2)
            else:
                df.at[idx, "amount_paid"] = float(total_val)

        # 5. Date logic violations (~12 rows)
        date_bad = rng.choice(total_rows, 12, replace=False)
        for idx in date_bad:
            v = rng.integers(0, 3)
            if v == 0:
                df.at[idx, "invoice_date"] = "2027-06-15"
            elif v == 1:
                inv = df.at[idx, "invoice_date"]
                df.at[idx, "due_date"] = "2022-01-01"
            else:
                df.at[idx, "invoice_date"] = "2028-12-31"

        # 6. Negative amounts (~10 rows)
        neg_bad = rng.choice(total_rows, 10, replace=False)
        for idx in neg_bad:
            col = rng.choice(["subtotal", "tax_amount", "total", "amount_paid"])
            val = float(df.at[idx, col])
            df.at[idx, col] = -abs(val)

        # 7. Customer ID / name inconsistencies (~10 rows)
        cust_bad = rng.choice(total_rows, 10, replace=False)
        for idx in cust_bad:
            wrong_name = rng.choice(CUSTOMER_NAMES)
            df.at[idx, "customer_name"] = wrong_name

        # 8. Null required fields (~12 rows)
        null_bad = rng.choice(total_rows, 12, replace=False)
        null_cols = ["invoice_id", "customer_id", "subtotal", "total", "status"]
        for idx in null_bad:
            col = rng.choice(null_cols)
            df.at[idx, col] = None

        # 9. Non-standard categories (~15 rows)
        cat_bad = rng.choice(total_rows, 15, replace=False)
        bad_cats = [
            "software licenses", "HARDWARE", "consulting services",
            "travel expenses", "office", "Mktg", "training & development",
            "maint.", "cloud", "prof. services", "misc", "Other",
            "IT Services", "Subscriptions", "Utilities",
        ]
        for i, idx in enumerate(cat_bad):
            df.at[idx, "category"] = bad_cats[i % len(bad_cats)]

        # 10. Invalid currencies (~8 rows)
        curr_bad = rng.choice(total_rows, 8, replace=False)
        bad_curr = ["usd", "Eur", "US Dollar", "€", "$", "gbp", "JPY", "CAD"]
        for i, idx in enumerate(curr_bad):
            df.at[idx, "currency"] = bad_curr[i % len(bad_curr)]

        return {"main": df}
