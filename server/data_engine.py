"""Data manipulation engine powering the DataJanitor environment.

Supports SQL queries (via sqlite3), structured transforms, and inspection.
All operations are performed on in-memory pandas DataFrames.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


class DataEngine:
    """Manages tabular datasets and exposes query / transform / inspect APIs."""

    def __init__(self) -> None:
        self.tables: Dict[str, pd.DataFrame] = {}
        self._snapshots: Dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------
    # Table management
    # ------------------------------------------------------------------

    def load_table(self, name: str, df: pd.DataFrame) -> None:
        self.tables[name] = df.copy()
        self._snapshots[name] = df.copy()

    def get_table(self, name: str) -> pd.DataFrame:
        if name not in self.tables:
            raise KeyError(f"Table '{name}' not found. Available: {list(self.tables)}")
        return self.tables[name]

    # ------------------------------------------------------------------
    # Inspect
    # ------------------------------------------------------------------

    def inspect(self, table_name: str = "main") -> str:
        df = self.get_table(table_name)
        lines: List[str] = []
        lines.append(f"=== Table: {table_name} ===")
        lines.append(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns\n")

        lines.append("Schema:")
        lines.append(f"  {'Column':<25} {'Type':<12} {'Non-Null':<12} {'Unique':<8} Sample Values")
        lines.append("  " + "-" * 90)
        for col in df.columns:
            dtype = str(df[col].dtype)
            non_null = f"{df[col].notna().sum()}/{len(df)}"
            unique = str(df[col].nunique())
            samples = df[col].dropna().head(3).tolist()
            sample_str = ", ".join(str(s)[:30] for s in samples)
            lines.append(f"  {col:<25} {dtype:<12} {non_null:<12} {unique:<8} {sample_str}")

        lines.append(f"\nSample Rows (first 5):")
        lines.append(df.head(5).to_string(index=False, max_colwidth=30))

        numeric = df.select_dtypes(include=["number"])
        if not numeric.empty:
            lines.append(f"\nNumeric Statistics:")
            lines.append(numeric.describe().round(2).to_string())

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # SQL Query
    # ------------------------------------------------------------------

    def query(self, sql: str) -> str:
        if not sql.strip():
            return "Error: Empty query"
        conn = sqlite3.connect(":memory:")
        try:
            for name, df in self.tables.items():
                df.to_sql(name, conn, index=False, if_exists="replace")
            result = pd.read_sql_query(sql, conn)
            nrows = len(result)
            if nrows == 0:
                return "Query returned 0 rows."
            if nrows > 50:
                table_str = result.head(50).to_string(index=False, max_colwidth=40)
                return f"Query returned {nrows} rows (showing first 50):\n{table_str}"
            return f"Query returned {nrows} rows:\n{result.to_string(index=False, max_colwidth=40)}"
        except Exception as exc:
            return f"SQL Error: {exc}"
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Transforms
    # ------------------------------------------------------------------

    _TRANSFORM_HELP = (
        "Available transforms:\n"
        "  fill_null        — Fill nulls. Params: strategy (mean|median|mode|constant|forward|backward), value\n"
        "  drop_null        — Drop rows with nulls. Params: columns (list), how (any|all)\n"
        "  cast_type        — Cast column dtype. Params: dtype (int|float|str|datetime|bool)\n"
        "  rename_column    — Rename column. Params: new_name\n"
        "  standardize_text — Normalize text. Params: case (lower|upper|title|strip)\n"
        "  regex_replace    — Regex substitution. Params: pattern, replacement\n"
        "  replace_values   — Replace specific values. Params: old_value, new_value\n"
        "  map_values       — Map multiple values. Params: mapping {old: new}\n"
        "  drop_duplicates  — Remove duplicates. Params: columns (list), keep (first|last|none)\n"
        "  drop_column      — Remove a column.\n"
        "  drop_rows        — Remove rows by SQL condition. Params: condition (SQL WHERE)\n"
        "  clip_values      — Clip to range. Params: min, max\n"
        "  strip_whitespace — Trim whitespace. Applies to target column or all string columns.\n"
        "  convert_placeholders — Replace placeholder strings with null. Params: placeholders (list)\n"
        "  parse_date       — Parse dates to YYYY-MM-DD. Params: format (optional strptime fmt)\n"
        "  add_column       — Add computed column. Params: name, expression (Python expr using row[col])\n"
        "  sort             — Sort rows. Params: ascending (bool)\n"
        "  set_value        — Set column values by condition. Params: condition (SQL WHERE), value\n"
        "  recalculate      — Recalculate column from expression. Params: expression (Python)\n"
    )

    def transform(
        self,
        table_name: str,
        transform_type: str,
        column: str,
        params: Dict[str, Any],
    ) -> str:
        if not transform_type:
            return self._TRANSFORM_HELP

        df = self.get_table(table_name)
        original_shape = df.shape

        handler = getattr(self, f"_tx_{transform_type}", None)
        if handler is None:
            return f"Unknown transform '{transform_type}'.\n{self._TRANSFORM_HELP}"

        try:
            df, msg = handler(df, column, params)
            self.tables[table_name] = df
            new_shape = df.shape
            shape_note = ""
            if new_shape != original_shape:
                shape_note = f" Shape: {original_shape[0]}×{original_shape[1]} → {new_shape[0]}×{new_shape[1]}"
            return f"✓ {transform_type}: {msg}{shape_note}"
        except Exception as exc:
            return f"Transform error ({transform_type}): {exc}"

    # --- Individual transform implementations ---

    def _tx_fill_null(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        strategy = params.get("strategy", "constant")
        value = params.get("value")
        cols = [column] if column else df.columns.tolist()
        filled = 0
        for col in cols:
            if col not in df.columns:
                continue
            n_before = int(df[col].isnull().sum())
            if strategy == "mean":
                df[col] = df[col].fillna(df[col].mean())
            elif strategy == "median":
                df[col] = df[col].fillna(df[col].median())
            elif strategy == "mode":
                mode_val = df[col].mode()
                if len(mode_val) > 0:
                    df[col] = df[col].fillna(mode_val.iloc[0])
            elif strategy == "forward":
                df[col] = df[col].ffill()
            elif strategy == "backward":
                df[col] = df[col].bfill()
            elif strategy == "constant":
                if value is not None:
                    df[col] = df[col].fillna(value)
            filled += n_before - int(df[col].isnull().sum())
        return df, f"Filled {filled} null values in {cols} using {strategy}"

    def _tx_drop_null(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        columns = params.get("columns") or ([column] if column else None)
        how = params.get("how", "any")
        before = len(df)
        df = df.dropna(subset=columns, how=how) if columns else df.dropna(how=how)
        return df.reset_index(drop=True), f"Dropped {before - len(df)} rows with nulls"

    def _tx_cast_type(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        if not column or column not in df.columns:
            return df, f"Column '{column}' not found"
        dtype = params.get("dtype", "str")
        before_nulls = int(df[column].isnull().sum())
        if dtype == "int":
            df[column] = pd.to_numeric(df[column], errors="coerce").astype("Int64")
        elif dtype == "float":
            df[column] = pd.to_numeric(df[column], errors="coerce")
        elif dtype == "str":
            df[column] = df[column].astype(str)
        elif dtype == "datetime":
            df[column] = pd.to_datetime(df[column], errors="coerce")
        elif dtype == "bool":
            true_vals = {"true", "1", "yes", "y", "t"}
            df[column] = df[column].apply(
                lambda x: True if str(x).strip().lower() in true_vals
                else (False if pd.notna(x) else None)
            )
        after_nulls = int(df[column].isnull().sum())
        coerced = after_nulls - before_nulls
        note = f" ({coerced} values coerced to null)" if coerced > 0 else ""
        return df, f"Cast '{column}' to {dtype}{note}"

    def _tx_rename_column(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        new_name = params.get("new_name", "")
        if not column or column not in df.columns:
            return df, f"Column '{column}' not found"
        if not new_name:
            return df, "Parameter 'new_name' is required"
        df = df.rename(columns={column: new_name})
        return df, f"Renamed '{column}' → '{new_name}'"

    def _tx_standardize_text(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        case = params.get("case", "strip")
        cols = [column] if column and column in df.columns else df.select_dtypes(include=["object"]).columns.tolist()
        changed = 0
        for col in cols:
            mask = df[col].notna()
            before = df[col].copy()
            if case == "lower":
                df.loc[mask, col] = df.loc[mask, col].astype(str).str.lower()
            elif case == "upper":
                df.loc[mask, col] = df.loc[mask, col].astype(str).str.upper()
            elif case == "title":
                df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip().str.title()
            elif case == "strip":
                df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()
                df.loc[mask, col] = df.loc[mask, col].astype(str).str.replace(r"\s+", " ", regex=True)
            changed += int((before != df[col]).sum())
        return df, f"Standardized text ({case}) in {len(cols)} column(s), {changed} values changed"

    def _tx_regex_replace(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        pattern = params.get("pattern", "")
        replacement = params.get("replacement", "")
        if not column or column not in df.columns:
            return df, f"Column '{column}' not found"
        if not pattern:
            return df, "Parameter 'pattern' is required"
        try:
            re.compile(pattern)
        except re.error as e:
            return df, f"Invalid regex pattern: {e}"
        mask = df[column].notna()
        before = df[column].copy()
        df.loc[mask, column] = df.loc[mask, column].astype(str).str.replace(pattern, replacement, regex=True)
        changed = int((before != df[column]).sum())
        return df, f"Regex replace in '{column}': {changed} values changed"

    def _tx_replace_values(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        old_value = params.get("old_value")
        new_value = params.get("new_value")
        if not column or column not in df.columns:
            return df, f"Column '{column}' not found"
        count = int((df[column] == old_value).sum())
        df[column] = df[column].replace(old_value, new_value)
        return df, f"Replaced {count} occurrences of '{old_value}' with '{new_value}' in '{column}'"

    def _tx_map_values(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        mapping = params.get("mapping", {})
        if not column or column not in df.columns:
            return df, f"Column '{column}' not found"
        if not mapping:
            return df, "Parameter 'mapping' (dict) is required"
        before = df[column].copy()
        df[column] = df[column].replace(mapping)
        changed = int((before != df[column]).sum())
        return df, f"Mapped {changed} values in '{column}'"

    def _tx_drop_duplicates(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        columns = params.get("columns") or ([column] if column else None)
        keep = params.get("keep", "first")
        before = len(df)
        if keep == "none":
            keep = False
        df = df.drop_duplicates(subset=columns, keep=keep).reset_index(drop=True)
        return df, f"Dropped {before - len(df)} duplicate rows"

    def _tx_drop_column(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        if not column or column not in df.columns:
            return df, f"Column '{column}' not found"
        df = df.drop(columns=[column])
        return df, f"Dropped column '{column}'"

    def _tx_drop_rows(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        condition = params.get("condition", "")
        if not condition:
            return df, "Parameter 'condition' (SQL WHERE clause) is required"
        conn = sqlite3.connect(":memory:")
        try:
            table_name = "__temp__"
            df.to_sql(table_name, conn, index=False, if_exists="replace")
            to_drop = pd.read_sql_query(f"SELECT rowid FROM {table_name} WHERE {condition}", conn)
            drop_indices = to_drop["rowid"].tolist()
            before = len(df)
            drop_idx = [i - 1 for i in drop_indices]
            df = df.drop(index=[i for i in drop_idx if i < len(df)]).reset_index(drop=True)
            return df, f"Dropped {before - len(df)} rows matching condition"
        except Exception as e:
            return df, f"Error evaluating condition: {e}"
        finally:
            conn.close()

    def _tx_clip_values(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        if not column or column not in df.columns:
            return df, f"Column '{column}' not found"
        lo = params.get("min")
        hi = params.get("max")
        try:
            lo = float(lo) if lo is not None else None
            hi = float(hi) if hi is not None else None
        except (ValueError, TypeError):
            return df, f"Invalid min/max values: min={lo!r}, max={hi!r} (must be numeric)"
        df[column] = pd.to_numeric(df[column], errors="coerce")
        before = df[column].copy()
        df[column] = df[column].clip(lower=lo, upper=hi)
        changed = int((before != df[column]).sum())
        return df, f"Clipped {changed} values in '{column}' to [{lo}, {hi}]"

    def _tx_strip_whitespace(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        cols = [column] if column and column in df.columns else df.select_dtypes(include=["object"]).columns.tolist()
        changed = 0
        for col in cols:
            mask = df[col].notna()
            before = df[col].copy()
            df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()
            df.loc[mask, col] = df.loc[mask, col].astype(str).str.replace(r"\s+", " ", regex=True)
            changed += int((before != df[col]).sum())
        return df, f"Stripped whitespace from {len(cols)} column(s), {changed} values changed"

    def _tx_convert_placeholders(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        default_placeholders = ["n/a", "na", "null", "none", "", "-", "not provided", "tbd", "unknown"]
        placeholders = params.get("placeholders", default_placeholders)
        placeholder_set = frozenset(p.lower().strip() for p in placeholders)
        cols = [column] if column and column in df.columns else df.select_dtypes(include=["object"]).columns.tolist()
        converted = 0
        for col in cols:
            mask = df[col].notna() & df[col].astype(str).str.strip().str.lower().isin(placeholder_set)
            converted += int(mask.sum())
            df.loc[mask, col] = None
        return df, f"Converted {converted} placeholder values to null across {len(cols)} column(s)"

    def _tx_parse_date(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        if not column or column not in df.columns:
            return df, f"Column '{column}' not found"
        fmt = params.get("format")
        before_nulls = int(df[column].isnull().sum())
        if fmt:
            df[column] = pd.to_datetime(df[column], format=fmt, errors="coerce")
        else:
            parsed = pd.to_datetime(df[column], errors="coerce", dayfirst=False)
            # Retry unparsed values with dayfirst=True (handles DD-MM-YYYY)
            mask = parsed.isna() & df[column].notna()
            if mask.any():
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    retry = pd.to_datetime(df[column][mask], errors="coerce", dayfirst=True)
                parsed[mask] = retry
            df[column] = parsed
        df[column] = df[column].dt.strftime("%Y-%m-%d")
        df[column] = df[column].replace("NaT", None)
        after_nulls = int(df[column].isnull().sum())
        coerced = after_nulls - before_nulls
        note = f" ({coerced} unparseable → null)" if coerced > 0 else ""
        return df, f"Parsed '{column}' to ISO dates{note}"

    def _tx_add_column(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        name = params.get("name", column)
        expression = str(params.get("expression", "")).strip()
        if not name or not expression:
            return df, "Parameters 'name' and 'expression' are required"
        _BLOCKED = {"import", "exec", "eval(", "__", "open(", "os.", "sys.", "subprocess"}
        if any(kw in expression.lower() for kw in _BLOCKED):
            return df, f"Expression contains blocked keyword"
        try:
            df[name] = df.eval(expression)
            return df, f"Added column '{name}' = {expression}"
        except Exception:
            safe_ns = {"__builtins__": {}, "abs": abs, "round": round,
                        "float": float, "int": int, "str": str, "pd": pd, "np": np}
            results = []
            for _, row in df.iterrows():
                try:
                    results.append(eval(expression, safe_ns, {"row": row}))
                except Exception:
                    results.append(None)
            df[name] = results
            return df, f"Added column '{name}' via row-level expression"

    def _tx_sort(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        if not column or column not in df.columns:
            return df, f"Column '{column}' not found"
        ascending = params.get("ascending", True)
        df = df.sort_values(column, ascending=ascending).reset_index(drop=True)
        return df, f"Sorted by '{column}' ({'asc' if ascending else 'desc'})"

    def _tx_set_value(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        condition = params.get("condition", "")
        value = params.get("value")
        if not column or column not in df.columns:
            return df, f"Column '{column}' not found"
        if not condition:
            return df, "Parameter 'condition' (SQL WHERE clause) is required"
        conn = sqlite3.connect(":memory:")
        try:
            df.to_sql("__temp__", conn, index=False, if_exists="replace")
            matching = pd.read_sql_query(f"SELECT rowid FROM __temp__ WHERE {condition}", conn)
            indices = [r - 1 for r in matching["rowid"].tolist() if r - 1 < len(df)]
            df.loc[indices, column] = value
            return df, f"Set '{column}' = {value!r} for {len(indices)} matching rows"
        except Exception as e:
            return df, f"Error: {e}"
        finally:
            conn.close()

    def _tx_recalculate(self, df: pd.DataFrame, column: str, params: Dict) -> tuple:
        expression = str(params.get("expression", "")).strip()
        if not column or column not in df.columns:
            return df, f"Column '{column}' not found"
        if not expression:
            return df, "Parameter 'expression' is required"
        _BLOCKED = {"import", "exec", "eval(", "__", "open(", "os.", "sys.", "subprocess"}
        if any(kw in expression.lower() for kw in _BLOCKED):
            return df, f"Expression contains blocked keyword"
        try:
            df[column] = df.eval(expression)
            return df, f"Recalculated '{column}' = {expression}"
        except Exception:
            safe_ns = {"__builtins__": {}, "abs": abs, "round": round,
                        "float": float, "int": int, "str": str, "pd": pd, "np": np}
            results = []
            for _, row in df.iterrows():
                try:
                    results.append(eval(expression, safe_ns, {"row": row}))
                except Exception:
                    results.append(None)
            df[column] = results
            return df, f"Recalculated '{column}' via row-level expression"
