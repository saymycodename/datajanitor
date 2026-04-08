"""Task 2 — Schema Wrangling (Medium): Product catalog merged from multiple sources."""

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

CATEGORIES_CLEAN = [
    "Electronics > Phones", "Electronics > Laptops", "Electronics > Audio",
    "Electronics > Wearables", "Electronics > Tablets",
    "Clothing > Shirts", "Clothing > Jackets", "Clothing > Activewear",
    "Home > Kitchen", "Home > Office", "Home > Lighting",
    "Sports > Fitness", "Sports > Equipment",
    "Accessories > Cables", "Accessories > Peripherals",
]

CATEGORY_VARIANTS: dict[str, list[str]] = {
    "Electronics > Phones": ["electronics/phones", "ELECTRONICS - PHONES", "Electronics>Phones", "Phones"],
    "Electronics > Laptops": ["electronics/laptops", "ELECTRONICS - LAPTOPS", "Laptops"],
    "Electronics > Audio": ["electronics/audio", "ELECTRONICS - AUDIO", "Audio"],
    "Clothing > Shirts": ["clothing/shirts", "CLOTHING - SHIRTS", "Shirts"],
    "Home > Kitchen": ["home/kitchen", "HOME - KITCHEN", "Kitchen"],
    "Home > Office": ["home/office", "HOME - OFFICE", "Office"],
    "Sports > Fitness": ["sports/fitness", "SPORTS - FITNESS", "Fitness"],
}


# ---------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------

def check_snake_case_columns(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    snake_re = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")
    bad = [c for c in df.columns if not snake_re.match(c)]
    if not bad:
        return 1.0, "All column names are snake_case"
    return 1.0 - len(bad) / len(df.columns), f"Non-snake_case columns: {bad}"


def check_no_duplicates(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    name_col = next((c for c in df.columns if "name" in c.lower() and "product" in c.lower()), None)
    name_col = name_col or next((c for c in df.columns if "name" in c.lower()), None)
    brand_col = next((c for c in df.columns if "brand" in c.lower()), None)
    if name_col is None:
        return 0.5, "Cannot identify product name column for dedup check"
    dedup_cols = [name_col] + ([brand_col] if brand_col else [])
    dup_count = int(df.duplicated(subset=dedup_cols, keep="first").sum())
    if dup_count == 0:
        return 1.0, "No duplicate products found"
    return max(0.0, 1.0 - dup_count / len(df)), f"{dup_count} duplicate rows (by {dedup_cols})"


def check_iso_dates(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    date_col = next((c for c in df.columns if "date" in c.lower()), None)
    if date_col is None:
        return 0.5, "No date column found"
    iso_re = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    total = len(df)
    valid = int(df[date_col].dropna().apply(lambda x: bool(iso_re.match(str(x).strip()))).sum())
    if valid == total:
        return 1.0, f"All {date_col} values in ISO format"
    return valid / total, f"{total - valid}/{total} dates not in YYYY-MM-DD format"


def check_numeric_prices(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    price_col = next((c for c in df.columns if "price" in c.lower()), None)
    if price_col is None:
        return 0.0, "No price column found"
    total = len(df)
    valid = 0
    for val in df[price_col]:
        try:
            p = float(str(val).replace("$", "").replace(",", ".").replace("USD", "").strip())
            if 0 < p < 10000:
                valid += 1
        except (ValueError, TypeError):
            pass
    if valid == total:
        return 1.0, "All prices are valid positive numbers under 10,000"
    return valid / total, f"{total - valid}/{total} prices are invalid, negative, or outliers"


def check_categories_standardized(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    cat_col = next((c for c in df.columns if "categ" in c.lower()), None)
    if cat_col is None:
        return 0.5, "No category column found"
    clean_set = set(CATEGORIES_CLEAN)
    non_null = df[cat_col].dropna()
    valid = int(non_null.isin(clean_set).sum())
    total = len(df)
    if valid == total:
        return 1.0, "All categories use the standard taxonomy"
    bad_vals = non_null[~non_null.isin(clean_set)].unique()[:8]
    return valid / total, f"{total - valid}/{total} non-standard categories. Examples: {list(bad_vals)}"


def check_boolean_stock(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    col = next((c for c in df.columns if "stock" in c.lower()), None)
    if col is None:
        return 0.5, "No stock column found"
    total = len(df)
    valid = sum(1 for val in df[col] if isinstance(val, (bool, np.bool_)))
    if valid == total:
        return 1.0, "All in_stock values are boolean"
    return valid / total, f"{total - valid}/{total} in_stock values are not boolean type"


def check_no_nulls_required(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    required = [c for c in df.columns if any(k in c.lower() for k in ("name", "price"))]
    if not required:
        return 0.5, "Cannot identify required columns"
    total = len(df) * len(required)
    nulls = sum(int(df[c].isnull().sum()) for c in required)
    if nulls == 0:
        return 1.0, "No nulls in required columns"
    return 1.0 - nulls / total, f"{nulls} null values in columns: {required}"


def check_rating_range(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    col = next((c for c in df.columns if "rating" in c.lower()), None)
    if col is None:
        return 0.5, "No rating column found"
    total = len(df)
    valid = 0
    for val in df[col]:
        try:
            if 0.0 <= float(val) <= 5.0:
                valid += 1
        except (ValueError, TypeError):
            pass
    if valid == total:
        return 1.0, "All ratings between 0.0 and 5.0"
    return valid / total, f"{total - valid}/{total} ratings outside 0-5 range"


# ---------------------------------------------------------------------------
# Task class
# ---------------------------------------------------------------------------

class SchemaWranglingTask(Task):
    def __init__(self) -> None:
        super().__init__(
            task_id="schema_wrangling",
            name="Product Catalog Standardization",
            description=(
                "You have a product catalog with ~200 records merged from multiple sources. "
                "The data suffers from integration issues:\n"
                "• Column names use mixed conventions (camelCase, PascalCase, UPPER)\n"
                "• Duplicate products (same name + brand)\n"
                "• Dates in mixed formats (YYYY-MM-DD, MM/DD/YYYY, Mon DD, YYYY)\n"
                "• Prices as strings with currency symbols ('$29.99', '29,99')\n"
                "• Inconsistent category taxonomy across sources\n"
                "• Boolean in_stock stored as strings ('yes', 'True', '1')\n"
                "• Missing values in required fields\n"
                "• Ratings outside the valid 0-5 range\n\n"
                "Standardize everything and submit a clean catalog."
            ),
            difficulty="medium",
            max_steps=40,
            quality_checks=[
                QualityCheck("Snake Case Columns", "All column names must be snake_case", 0.10, check_snake_case_columns),
                QualityCheck("No Duplicate Products", "No duplicate rows by product_name + brand", 0.15, check_no_duplicates),
                QualityCheck("ISO Date Format", "date_added must be YYYY-MM-DD", 0.12, check_iso_dates),
                QualityCheck("Valid Numeric Prices", "Prices: numeric, positive, < 10000", 0.15, check_numeric_prices),
                QualityCheck("Standard Categories", "Categories must match canonical taxonomy", 0.13, check_categories_standardized),
                QualityCheck("Boolean Stock Values", "in_stock must be True/False boolean", 0.10, check_boolean_stock),
                QualityCheck("Required Fields Present", "product_name and price must not be null", 0.15, check_no_nulls_required),
                QualityCheck("Rating in Range", "rating must be between 0.0 and 5.0", 0.10, check_rating_range),
            ],
        )

    def generate_data(self, seed: int = 42) -> Dict[str, pd.DataFrame]:
        fake = Faker()
        Faker.seed(seed)
        rng = np.random.default_rng(seed)
        n = 200

        df = pd.DataFrame({
            "productId": range(1, n + 1),
            "product_name": [fake.catch_phrase() for _ in range(n)],
            "Brand": [fake.company() for _ in range(n)],
            "PRICE": [str(round(rng.uniform(5, 2000), 2)) for _ in range(n)],
            "category": rng.choice(CATEGORIES_CLEAN, n).tolist(),
            "dateAdded": [fake.date_between("-5y", "today").isoformat() for _ in range(n)],
            "InStock": rng.choice([True, False], n, p=[0.7, 0.3]).tolist(),
            "Rating": rng.uniform(1.0, 5.0, n).tolist(),
            "Description": [fake.sentence(nb_words=8) for _ in range(n)],
        })
        df["PRICE"] = df["PRICE"].astype(object)
        df["InStock"] = df["InStock"].astype(object)
        df["Rating"] = df["Rating"].astype(object)

        # --- Corruptions (target ~0.30 initial quality) ---

        # 1. ~40 duplicate rows
        dup_rows = df.iloc[rng.choice(n, 40, replace=False)].copy()
        dup_rows["productId"] = range(n + 1, n + 41)
        df = pd.concat([df, dup_rows], ignore_index=True)
        N = len(df)

        # 2. ~80 price strings with symbols
        for idx in rng.choice(N, 80, replace=False):
            p = df.at[idx, "PRICE"]
            v = rng.integers(0, 5)
            df.at[idx, "PRICE"] = [
                f"${p}", f"{p} USD", str(p).replace(".", ","),
                f"${p} USD", f"  {p}  ",
            ][v]

        # 3. ~80 mixed date formats
        for idx in rng.choice(N, 80, replace=False):
            try:
                d = pd.to_datetime(df.at[idx, "dateAdded"])
            except Exception:
                continue
            v = rng.integers(0, 4)
            df.at[idx, "dateAdded"] = [
                d.strftime("%m/%d/%Y"), d.strftime("%d-%m-%Y"),
                d.strftime("%b %d, %Y"), d.strftime("%Y/%m/%d"),
            ][v]

        # 4. ~100 category variants
        for idx in rng.choice(N, 100, replace=False):
            cat = df.at[idx, "category"]
            if cat in CATEGORY_VARIANTS:
                df.at[idx, "category"] = rng.choice(CATEGORY_VARIANTS[cat])
            else:
                v = rng.integers(0, 3)
                df.at[idx, "category"] = [
                    cat.lower().replace(" > ", "/"),
                    cat.upper().replace(" > ", " - "),
                    cat.split(" > ")[-1],
                ][v]

        # 5. ALL InStock → string representations
        for idx in range(N):
            val = df.at[idx, "InStock"]
            is_true = val if isinstance(val, bool) else str(val).lower() == "true"
            if is_true:
                df.at[idx, "InStock"] = rng.choice(["yes", "Yes", "YES", "True", "true", "1", "Y"])
            else:
                df.at[idx, "InStock"] = rng.choice(["no", "No", "NO", "False", "false", "0", "N"])

        # 6. ~15 outlier prices
        for idx in rng.choice(N, 15, replace=False):
            df.at[idx, "PRICE"] = rng.choice(["-99.99", "99999.99", "0"])

        # 7. ~25 null required fields
        for idx in rng.choice(N, 25, replace=False):
            col = rng.choice(["product_name", "PRICE"])
            df.at[idx, col] = None

        # 8. ~30 bad ratings
        bad_ratings = [-1.0, 5.5, 6.0, 10.0, -0.5, 7.2, -2.0, 99.0, 8.0, 5.1]
        for idx in rng.choice(N, 30, replace=False):
            df.at[idx, "Rating"] = rng.choice(bad_ratings)

        return {"main": df}
