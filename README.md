---
title: DataJanitor
emoji: 🧹
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
tags:
  - openenv
---

# DataJanitor — A Data Cleaning RL Environment

**DataJanitor** is a reinforcement learning environment that simulates the most
time-consuming task in data science: **cleaning dirty tabular data**. Data
scientists spend 60-80% of their time wrangling messy datasets — fixing nulls,
standardizing formats, deduplicating records, correcting calculations, and
enforcing business rules. This environment turns that process into a structured
RL problem with rich, incremental reward signals.

## Why Data Cleaning?

| Criterion | How DataJanitor Delivers |
|---|---|
| **Real-world utility** | Genuine data cleaning task that practitioners face daily |
| **Task diversity** | 3 tasks: financial invoices, product catalogs, employee records |
| **Partial credit** | Weighted quality checks with continuous 0.0-1.0 scoring per rule |
| **Meaningful reward** | Per-step quality deltas; destructive transforms rolled back |
| **Determinism** | Seeded data generation; deterministic graders |
| **Novelty** | First data-cleaning environment in OpenEnv |

## Environment Overview

### Action Space

The agent interacts via structured `DataJanitorAction` messages:

| Action Type | Description | Key Parameters |
|---|---|---|
| `inspect` | View table schema, samples, statistics | `target_table` |
| `query` | Run SQL (SQLite) against the data | `query` (SQL string) |
| `transform` | Apply a data transformation | `transform_type`, `column`, `params` |
| `validate` | Get detailed quality report | — |
| `submit` | Submit cleaned data for final grading | — |

### Available Transforms

| Transform | Purpose | Key Params |
|---|---|---|
| `convert_placeholders` | Replace 'N/A', 'null', etc. with proper nulls | `placeholders` (list) |
| `fill_null` | Fill null values | `strategy` (mean/median/mode/constant), `value` |
| `strip_whitespace` | Remove leading/trailing/double spaces | `column` (optional) |
| `standardize_text` | Normalize text casing | `case` (lower/upper/title/strip) |
| `cast_type` | Change column data type | `dtype` (int/float/str/datetime/bool) |
| `drop_duplicates` | Remove duplicate rows | `columns`, `keep` (first/last) |
| `rename_column` | Rename a column | `new_name` |
| `regex_replace` | Pattern substitution | `pattern`, `replacement` |
| `map_values` | Map specific values | `mapping` ({old: new}) |
| `parse_date` | Parse dates to ISO format | `format` (optional) |
| `clip_values` | Clip numeric range | `min`, `max` |
| `drop_null` | Remove rows with nulls | `columns`, `how` (any/all) |
| `drop_rows` | Remove rows by condition | `condition` (SQL WHERE) |
| `set_value` | Set values conditionally | `condition`, `value` |
| `recalculate` | Recompute a column | `expression` (pandas eval) |
| `add_column` | Create new column | `name`, `expression` |
| `sort` | Sort rows | `ascending` |

### Observation Space

Each step returns a `DataJanitorObservation` with:

- `output` — Human-readable result of the action
- `quality_score` — Current score from 0.0 to 1.0
- `issues` — List of remaining quality problems with severity
- `tables` — Available table names
- `row_count`, `column_count` — Current data dimensions
- `step_number`, `max_steps` — Episode progress
- `action_history` — Last 10 actions with reward deltas
- `done`, `reward` — Standard RL signals

## Tasks

### Task 1: Financial Invoice Audit (Easy)

**~360 records** (300 + duplicates) with structured, well-separated issues:
- Duplicate invoice records
- Tax calculation errors (tax_amount != subtotal x tax_rate)
- Total calculation errors (total != subtotal + tax_amount)
- Status/payment inconsistencies
- Date logic violations
- Negative monetary amounts
- Customer reference mismatches
- Non-standard categories and currencies

**10 quality checks** · **50 max steps** · Initial score: ~0.63

### Task 2: Product Catalog Standardization (Medium)

**~240 records** (200 + duplicates) merged from multiple sources:
- Mixed column naming conventions (camelCase, PascalCase)
- Duplicate products
- Prices as strings with currency symbols
- Mixed date formats across sources
- Inconsistent category taxonomy
- Boolean values stored as strings
- Outlier prices and missing fields

**8 quality checks** · **40 max steps** · Initial score: ~0.67

### Task 3: Employee Directory Cleanup (Hard)

**100 records** with interacting data quality issues where transforms
can conflict with each other — standardizing text can break title-case checks,
converting placeholders can introduce nulls that fail required-field checks:
- Placeholder strings instead of nulls across all columns
- Missing values in required fields (name, email, department)
- Invalid email formats
- Inconsistent department casing
- Non-numeric age values
- Whitespace issues in text fields
- Mixed date formats in hire_date

**7 quality checks** · **30 max steps** · Initial score: ~0.70

## Reward Design

| Phase | Signal |
|---|---|
| **Exploration** (inspect/query) | +0.01 per action (first 10 only) |
| **Transform** | Quality improvement rounded to 2dp (0.0 if no improvement) |
| **Validate** | 0.0 (informational only) |
| **Terminal** (submit/timeout) | Final quality_score (0.0-1.0) |

All rewards are in the **0.0-1.0** range, rounded to **2 decimal places**.
Destructive transforms are **automatically rolled back** — the data reverts
to its pre-transform state and the agent receives 0.0 reward.

## Setup & Usage

### Prerequisites

- Python >= 3.10
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- Docker (for containerized deployment)

### Local Development

```bash
uv sync

uv run uvicorn server.app:app --host 0.0.0.0 --port 8000
```

### Docker

```bash
docker build -t datajanitor .
docker run -p 8000:8000 datajanitor
```

### Running Inference

```bash
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"
export HF_TOKEN="your-api-key"
export IMAGE_NAME="datajanitor"

python inference.py
```

## Baseline Scores

| Task | Difficulty | Qwen 2.5 72B | Llama 3.3 70B |
|---|---|---|---|
| financial_audit | Easy | ~0.86 | ~0.81 |
| schema_wrangling | Medium | ~0.82 | ~0.81 |
| basic_cleanup | Hard | ~0.70 | ~0.70 |

Scores are approximate and may vary with model temperature and rollback behavior.

## Project Structure

```
datajanitor/
├── openenv.yaml          # OpenEnv spec manifest
├── pyproject.toml         # Dependencies (uv/pip)
├── Dockerfile            # Multi-stage Docker build
├── inference.py          # Baseline inference script
├── models.py             # Pydantic Action/Observation/State models
├── client.py             # EnvClient subclass
├── __init__.py           # Package exports
├── README.md
└── server/
    ├── app.py            # FastAPI app (create_app wrapper)
    ├── environment.py    # Core environment (reset/step/state)
    ├── data_engine.py    # Pandas DataFrames + SQL queries + 19 transforms
    └── tasks/
        ├── base.py              # Task + QualityCheck base classes
        ├── financial_audit.py   # Easy: invoice audit
        ├── schema_wrangling.py  # Medium: product catalog
        └── basic_cleanup.py     # Hard: employee directory
```

## OpenEnv Spec Compliance

- [x] `openenv.yaml` with spec_version, name, type, runtime, app, port
- [x] Typed Pydantic models for Action, Observation, State
- [x] `step()` / `reset()` / `state()` implementation
- [x] 3 tasks with deterministic graders (0.0-1.0 scoring)
- [x] Meaningful reward with partial progress signals
- [x] Baseline `inference.py` with [START]/[STEP]/[END] logging
- [x] Working Dockerfile
- [x] HF Space tags (`openenv`)

## License

MIT
