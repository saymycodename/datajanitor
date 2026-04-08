"""Task 2 — Schema Wrangling (Medium): Product catalog merged from multiple sources."""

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

PRODUCT_NAMES = [
    "ProPhone X1", "SmartCell Z5", "CallMax Ultra", "PhoneGo Lite", "TalkPro 9",
    "UltraBook Pro", "CodeMaster 17", "SwiftPad Air", "DevStation X", "NotePad Elite",
    "Classic Oxford Shirt", "Urban Flex Tee", "Comfort Polo", "Silk Blazer", "Denim Jacket",
    "Chef Knife Set", "Blender Pro 3000", "Espresso Maker", "Air Fryer XL", "Food Processor",
    "FitBand Pro", "RunTrack Elite", "YogaMat Ultra", "DumbbellSet 50", "SpinBike V2",
    "Wireless Earbuds X", "SoundBar HD", "SmartWatch Pro", "Tablet Mini 8", "E-Reader Plus",
    "Gaming Mouse RGB", "Mech Keyboard V3", "USB-C Hub 7in1", "Webcam 4K", "Monitor 27QHD",
    "Desk Lamp LED", "Standing Desk Pro", "Ergonomic Chair", "Cable Organizer", "Power Strip 8",
]

BRANDS = [
    "TechCorp", "NovaTech", "PrimeBrand", "GlobalGoods", "EcoLine",
    "LuxeStyle", "FitPro", "HomeEssentials", "DigitalEdge", "PureComfort",
]

CATEGORIES_CLEAN = [
    "Electronics > Phones", "Electronics > Laptops", "Electronics > Audio",
    "Electronics > Wearables", "Electronics > Tablets",
    "Clothing > Shirts", "Clothing > Jackets", "Clothing > Activewear",
    "Home > Kitchen", "Home > Office", "Home > Lighting",
    "Sports > Fitness", "Sports > Equipment",
    "Accessories > Cables", "Accessories > Peripherals",
]

CATEGORY_VARIANTS = {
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
    score = 1.0 - len(bad) / len(df.columns)
    return score, f"Non-snake_case columns: {bad}"


def check_no_duplicates(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    name_col = "product_name" if "product_name" in df.columns else next(
        (c for c in df.columns if "name" in c.lower()), None
    )
    brand_col = "brand" if "brand" in df.columns else next(
        (c for c in df.columns if "brand" in c.lower()), None
    )
    if name_col is None:
        return 0.5, "Cannot identify product name column for dedup check"
    dedup_cols = [name_col] + ([brand_col] if brand_col else [])
    dup_mask = df.duplicated(subset=dedup_cols, keep="first")
    dup_count = int(dup_mask.sum())
    if dup_count == 0:
        return 1.0, "No duplicate products found"
    score = 1.0 - dup_count / len(df)
    return score, f"{dup_count} duplicate rows (by {dedup_cols})"


def check_iso_dates(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    date_col = "date_added" if "date_added" in df.columns else next(
        (c for c in df.columns if "date" in c.lower()), None
    )
    if date_col is None:
        return 0.5, "No date column found"
    iso_re = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    non_null = df[date_col].dropna()
    valid = int(non_null.apply(lambda x: bool(iso_re.match(str(x).strip()))).sum())
    total = len(df)
    if valid == total:
        return 1.0, f"All {date_col} values in ISO format"
    return valid / total, f"{total - valid}/{total} dates not in YYYY-MM-DD format"


def check_numeric_prices(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    price_col = "price" if "price" in df.columns else next(
        (c for c in df.columns if "price" in c.lower()), None
    )
    if price_col is None:
        return 0.0, "No price column found"
    total = len(df)
    valid = 0
    for val in df[price_col]:
        try:
            p = float(str(val).replace("$", "").replace(",", ".").replace(" USD", "").strip())
            if 0 < p < 10000:
                valid += 1
        except (ValueError, TypeError):
            pass
    if valid == total:
        return 1.0, "All prices are valid positive numbers under 10,000"
    return valid / total, f"{total - valid}/{total} prices are invalid, negative, or outliers"


def check_categories_standardized(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    cat_col = "category" if "category" in df.columns else next(
        (c for c in df.columns if "categ" in c.lower()), None
    )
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
    col = "in_stock" if "in_stock" in df.columns else next(
        (c for c in df.columns if "stock" in c.lower()), None
    )
    if col is None:
        return 0.5, "No stock column found"
    total = len(df)
    valid = 0
    for val in df[col]:
        if isinstance(val, (bool, np.bool_)):
            valid += 1
        elif val is True or val is False:
            valid += 1
    if valid == total:
        return 1.0, "All in_stock values are boolean"
    return valid / total, f"{total - valid}/{total} in_stock values are not boolean type"


def check_no_nulls_required(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    req_patterns = ["name", "price"]
    required = []
    for pat in req_patterns:
        for c in df.columns:
            if pat in c.lower():
                required.append(c)
                break
    if not required:
        return 0.5, "Cannot identify required columns"
    total = len(df) * len(required)
    nulls = sum(int(df[c].isnull().sum()) for c in required)
    if nulls == 0:
        return 1.0, "No nulls in required columns"
    return 1.0 - nulls / total, f"{nulls} null values in columns: {required}"


def check_rating_range(engine: DataEngine) -> Tuple[float, str]:
    df = engine.get_table("main")
    col = "rating" if "rating" in df.columns else None
    if col is None:
        return 0.5, "No rating column found"
    total = len(df)
    valid = 0
    for val in df[col]:
        try:
            r = float(val)
            if 0.0 <= r <= 5.0:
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
                "You have a product catalog with 200 records merged from multiple sources. "
                "The data suffers from integration issues:\n"
                "• Column names use mixed conventions (camelCase, PascalCase, UPPER)\n"
                "• ~20 duplicate products (same name + brand)\n"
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
        rng = np.random.default_rng(seed)
        n = 200

        names = rng.choice(PRODUCT_NAMES, n).tolist()
        brands = rng.choice(BRANDS, n).tolist()
        categories = rng.choice(CATEGORIES_CLEAN, n).tolist()
        prices = [str(round(p, 2)) for p in rng.uniform(5.0, 2000.0, n)]
        ratings = rng.uniform(1.0, 5.0, n).tolist()
        in_stock: list = rng.choice([True, False], n, p=[0.7, 0.3]).tolist()

        from datetime import datetime, timedelta

        base = datetime(2020, 1, 1)
        dates = [(base + timedelta(days=int(rng.integers(0, 1800)))).strftime("%Y-%m-%d") for _ in range(n)]

        descriptions = [f"High quality {name.lower()} by {brand}" for name, brand in zip(names, brands)]

        df = pd.DataFrame(
            {
                "productId": list(range(1, n + 1)),
                "product_name": names,
                "Brand": brands,
                "PRICE": prices,
                "category": categories,
                "dateAdded": dates,
                "InStock": in_stock,
                "Rating": ratings,
                "Description": descriptions,
            }
        )
        # Ensure mixed-type-safe columns
        df["PRICE"] = df["PRICE"].astype(object)
        df["InStock"] = df["InStock"].astype(object)
        df["Rating"] = df["Rating"].astype(object)

        # --- Aggressive Corruptions (target initial quality ~0.25-0.35) ---

        # 1. Insert ~40 duplicate rows
        dup_indices = rng.choice(n, 40, replace=False)
        dup_rows = df.iloc[dup_indices].copy()
        dup_rows["productId"] = list(range(n + 1, n + 41))
        df = pd.concat([df, dup_rows], ignore_index=True)
        total_rows = len(df)

        # 2. Price as strings with symbols (~80 rows)
        price_bad = rng.choice(total_rows, 80, replace=False)
        for idx in price_bad:
            p = df.at[idx, "PRICE"]
            fmt = rng.integers(0, 5)
            if fmt == 0:
                df.at[idx, "PRICE"] = f"${p}"
            elif fmt == 1:
                df.at[idx, "PRICE"] = f"{p} USD"
            elif fmt == 2:
                df.at[idx, "PRICE"] = str(p).replace(".", ",")
            elif fmt == 3:
                df.at[idx, "PRICE"] = f"${p} USD"
            else:
                df.at[idx, "PRICE"] = f"  {p}  "

        # 3. Mixed date formats (~80 rows)
        date_bad = rng.choice(total_rows, 80, replace=False)
        for idx in date_bad:
            from datetime import datetime as dt
            ds = df.at[idx, "dateAdded"]
            try:
                d = dt.strptime(str(ds), "%Y-%m-%d")
            except (ValueError, TypeError):
                continue
            fmt = rng.integers(0, 4)
            if fmt == 0:
                df.at[idx, "dateAdded"] = d.strftime("%m/%d/%Y")
            elif fmt == 1:
                df.at[idx, "dateAdded"] = d.strftime("%d-%m-%Y")
            elif fmt == 2:
                df.at[idx, "dateAdded"] = d.strftime("%b %d, %Y")
            else:
                df.at[idx, "dateAdded"] = d.strftime("%Y/%m/%d")

        # 4. Category variants (~100 rows)
        cat_bad = rng.choice(total_rows, 100, replace=False)
        for idx in cat_bad:
            cat = df.at[idx, "category"]
            if cat in CATEGORY_VARIANTS:
                df.at[idx, "category"] = rng.choice(CATEGORY_VARIANTS[cat])
            else:
                v = rng.integers(0, 3)
                if v == 0:
                    df.at[idx, "category"] = cat.lower().replace(" > ", "/")
                elif v == 1:
                    df.at[idx, "category"] = cat.upper().replace(" > ", " - ")
                else:
                    df.at[idx, "category"] = cat.split(" > ")[-1]

        # 5. ALL InStock as strings
        for idx in range(total_rows):
            original = df.at[idx, "InStock"]
            bool_val = original if isinstance(original, bool) else str(original).lower() == "true"
            if bool_val:
                df.at[idx, "InStock"] = rng.choice(["yes", "Yes", "YES", "True", "true", "1", "Y"])
            else:
                df.at[idx, "InStock"] = rng.choice(["no", "No", "NO", "False", "false", "0", "N"])

        # 6. Outlier / invalid prices (~15 rows)
        outlier_idx = rng.choice(total_rows, 15, replace=False)
        for idx in outlier_idx:
            v = rng.integers(0, 3)
            if v == 0:
                df.at[idx, "PRICE"] = "-99.99"
            elif v == 1:
                df.at[idx, "PRICE"] = "99999.99"
            else:
                df.at[idx, "PRICE"] = "0"

        # 7. Null required fields (~25 rows)
        null_idx = rng.choice(total_rows, 25, replace=False)
        for idx in null_idx:
            if rng.random() < 0.5:
                df.at[idx, "product_name"] = None
            else:
                df.at[idx, "PRICE"] = None

        # 8. Bad ratings (~30 rows)
        rating_bad = rng.choice(total_rows, 30, replace=False)
        bad_rating_pool = [-1.0, 5.5, 6.0, 10.0, -0.5, 7.2, -2.0, 99.0, 8.0, 5.1]
        for idx in rating_bad:
            df.at[idx, "Rating"] = rng.choice(bad_rating_pool)

        return {"main": df}
