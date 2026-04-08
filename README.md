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
scientists spend 60–80% of their time wrangling messy datasets — fixing nulls,
standardizing formats, deduplicating records, correcting calculations, and
enforcing business rules. This environment turns that process into a structured
RL problem with rich, incremental reward signals.

## Why Data Cleaning?

| Criterion | How DataJanitor Delivers |
|---|---|
| **Real-world utility** | Genuine data cleaning task that practitioners face daily |
| **Task diversity** | 3 tasks spanning employee records → product catalogs → financial audits |
| **Partial credit** | Weighted quality checks with continuous 0.0–1.0 scoring per rule |
| **Meaningful reward** | Per-step quality deltas for transform actions; exploration bonuses |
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
- `done`, `reward` — Standard RL signals

## Tasks

### Task 1: Employee Directory Cleanup (Easy)

**100 records** with common data quality issues:
- Placeholder strings instead of nulls
- Missing required fields (name, email, department)
- Invalid email formats
- Inconsistent department casing
- Non-numeric age values
- Whitespace issues
- Mixed date formats

**7 quality checks** · **30 max steps** · Initial score: ~0.45

### Task 2: Product Catalog Standardization (Medium)

**220 records** (200 + duplicates) merged from multiple sources:
- Mixed column naming conventions (camelCase, PascalCase)
- Duplicate products
- Prices as strings with currency symbols
- Mixed date formats across sources
- Inconsistent category taxonomy
- Boolean values stored as strings
- Outlier prices and missing fields

**8 quality checks** · **40 max steps** · Initial score: ~0.30

### Task 3: Financial Invoice Audit (Hard)

**315 records** (300 + duplicates) with interdependent business logic issues:
- Duplicate invoice records
- Tax calculation errors (tax_amount ≠ subtotal × tax_rate)
- Total calculation errors (total ≠ subtotal + tax_amount)
- Status/payment inconsistencies
- Date logic violations
- Negative monetary amounts
- Customer reference mismatches
- Non-standard categories and currencies

**10 quality checks** · **50 max steps** · Initial score: ~0.20

## Reward Design

| Phase | Signal |
|---|---|
| **Exploration** (inspect/query) | +0.005 per action (first 10 only) |
| **Transform** | Quality score delta (positive if improved, negative if degraded) |
| **Validate** | 0.0 (informational only) |
| **Terminal** (submit/timeout) | Final quality_score (0.0–1.0) |

The grader score for each task equals the final `quality_score`.

## Setup & Usage

### Prerequisites

- Python ≥ 3.10
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- Docker (for containerized deployment)

### Local Development

```bash
# Install dependencies with uv
uv sync

# Start the server
uv run uvicorn server.app:app --host 0.0.0.0 --port 8000

# Server endpoints:
#   POST /reset  — Reset environment (body: {"task_id": "basic_cleanup"})
#   POST /step   — Execute action (body: DataJanitorAction JSON)
#   GET  /state  — Current episode state
#   GET  /health — Health check
#   GET  /schema — Action/Observation JSON schemas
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

| Task | Difficulty | GPT-4o-mini | Steps Used |
|---|---|---|---|
| basic_cleanup | Easy | ~0.85 | ~12 |
| schema_wrangling | Medium | ~0.65 | ~25 |
| financial_audit | Hard | ~0.45 | ~35 |

*Scores are approximate and may vary slightly with model temperature.*

## Project Structure

```
datajanitor/
├── openenv.yaml          # OpenEnv spec manifest
├── pyproject.toml        # Dependencies (uv/pip)
├── Dockerfile            # Multi-stage Docker build
├── inference.py          # Baseline inference script
├── models.py             # Pydantic Action/Observation/State models
├── client.py             # EnvClient subclass (HTTP client)
├── __init__.py           # Package exports
├── README.md             # This file
└── server/
    ├── app.py            # FastAPI app (create_app wrapper)
    ├── environment.py    # Core environment (reset/step/state)
    ├── data_engine.py    # SQL queries + 20 structured transforms
    └── tasks/
        ├── base.py              # Task + QualityCheck base classes
        ├── basic_cleanup.py     # Easy: employee directory
        ├── schema_wrangling.py  # Medium: product catalog
        └── financial_audit.py   # Hard: invoice audit
```

## OpenEnv Spec Compliance

- [x] `openenv.yaml` with spec_version, name, type, runtime, app, port
- [x] Typed Pydantic models for Action, Observation, State
- [x] `step()` / `reset()` / `state()` implementation
- [x] 3 tasks with deterministic graders (0.0–1.0 scoring)
- [x] Meaningful reward with partial progress signals
- [x] Baseline `inference.py` with [START]/[STEP]/[END] logging
- [x] Working Dockerfile
- [x] HF Space tags (`openenv`)

## License

MIT
