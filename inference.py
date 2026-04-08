#!/usr/bin/env python3
"""Baseline inference script for the DataJanitor environment.

Reads environment variables:
    API_BASE_URL  — LLM API endpoint
    MODEL_NAME    — Model identifier
    HF_TOKEN      — Hugging Face / API key

Emits structured [START], [STEP], [END] logs as required by the OpenEnv spec.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

from openai import OpenAI

from client import DataJanitorEnv
from models import DataJanitorAction

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
API_KEY = os.environ.get("HF_TOKEN") or os.environ.get("OPENAI_API_KEY", "")
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")
IMAGE_NAME = os.environ.get("IMAGE_NAME", "datajanitor")

TASKS = ["basic_cleanup", "schema_wrangling", "financial_audit"]
MAX_STEPS = {"basic_cleanup": 28, "schema_wrangling": 38, "financial_audit": 48}
SUCCESS_THRESHOLD = 0.70

SYSTEM_PROMPT = """\
You are an expert data cleaning agent. You interact with a DataJanitor environment
that contains dirty tabular data. Your goal is to maximize the data quality score
by applying cleaning operations.

Available actions (respond with valid JSON):

1. Inspect: {"action_type": "inspect"}
2. Query:   {"action_type": "query", "query": "<SQL on table 'main'>"}
3. Transform: {"action_type": "transform", "transform_type": "<type>", "column": "<col>", "params": {...}}
4. Validate: {"action_type": "validate"}
5. Submit:  {"action_type": "submit"}

Key transforms:
- convert_placeholders: Replace 'N/A','null',etc. with proper nulls
- fill_null: Fill nulls. params: {strategy: mean|median|mode|constant, value: ...}
- strip_whitespace: Remove whitespace from string columns
- standardize_text: params: {case: lower|upper|title|strip}
- cast_type: params: {dtype: int|float|str|datetime|bool}
- drop_duplicates: params: {columns: [...], keep: first|last}
- rename_column: params: {new_name: "..."}
- regex_replace: params: {pattern: "...", replacement: "..."}
- map_values: params: {mapping: {old: new, ...}}
- parse_date: Parse dates to YYYY-MM-DD
- clip_values: params: {min: ..., max: ...}
- drop_null: Drop rows with nulls. params: {columns: [...], how: any|all}
- set_value: Set values by condition. params: {condition: "SQL WHERE", value: ...}
- recalculate: Recompute column. params: {expression: "pandas eval expr"}

Strategy:
1. Start with inspect and validate to understand issues.
2. Fix issues systematically from most impactful to least.
3. Validate periodically to check progress.
4. Submit when quality is high enough or running low on steps.

Respond with ONLY a JSON object for the action. No explanation needed.
"""


# ---------------------------------------------------------------------------
# Structured logging
# ---------------------------------------------------------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(
        f"[START] task={task} env={env} model={model}",
        flush=True,
    )


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    print(
        f"[STEP] step={step} action={action} reward={reward:.4f} done={done} error={error}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    print(
        f"[END] success={success} steps={steps} score={score:.4f} "
        f"total_reward={sum(rewards):.4f} rewards={[round(r, 4) for r in rewards]}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# LLM interaction
# ---------------------------------------------------------------------------

def parse_action(text: str) -> DataJanitorAction:
    """Extract a JSON action from the model response."""
    text = text.strip()
    if "```" in text:
        for block in text.split("```"):
            block = block.strip()
            if block.startswith("json"):
                block = block[4:].strip()
            if block.startswith("{"):
                text = block
                break
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        text = text[start:end]
    try:
        data = json.loads(text)
        return DataJanitorAction(**data)
    except Exception:
        return DataJanitorAction(action_type="validate")


def get_model_action(
    client: OpenAI,
    step_num: int,
    observation_text: str,
    quality_score: float,
    issues: List[Dict],
    history: List[str],
    steps_left: int,
) -> DataJanitorAction:
    """Ask the LLM to choose the next cleaning action."""
    issue_summary = "\n".join(
        f"  - [{i['severity']}] {i['name']}: {i['description']}" for i in issues
    )

    user_msg = (
        f"Step {step_num} | Quality: {quality_score:.4f} | Steps left: {steps_left}\n\n"
        f"Last action result:\n{observation_text[:3000]}\n\n"
        f"Current issues:\n{issue_summary}\n\n"
        f"Choose your next action (respond with JSON only):"
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]
    for h in history[-6:]:
        messages.append({"role": "assistant", "content": h})
    messages.append({"role": "user", "content": user_msg})

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.1,
            max_tokens=512,
        )
        text = response.choices[0].message.content or ""
        return parse_action(text)
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        return DataJanitorAction(action_type="validate")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

async def run_task(task_id: str) -> float:
    """Run a single task and return the final quality score."""
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    env = await DataJanitorEnv.from_docker_image(IMAGE_NAME)

    history: List[str] = []
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    max_steps = MAX_STEPS.get(task_id, 40)

    log_start(task=task_id, env="datajanitor", model=MODEL_NAME)

    try:
        result = await env.reset(task_id=task_id)
        obs = result.observation
        last_output = obs.output
        last_quality = obs.quality_score
        last_issues = obs.issues

        for step in range(1, max_steps + 1):
            if result.done:
                break

            steps_left = max_steps - step
            action = get_model_action(
                client, step, last_output, last_quality, last_issues, history, steps_left
            )

            if steps_left <= 1 and action.action_type != "submit":
                action = DataJanitorAction(action_type="submit")

            result = await env.step(action)
            obs = result.observation
            reward = result.reward or 0.0
            done = result.done

            rewards.append(reward)
            steps_taken = step
            last_output = obs.output
            last_quality = obs.quality_score
            last_issues = obs.issues

            action_str = json.dumps(
                {"type": action.action_type, "transform": action.transform_type, "col": action.column},
                default=str,
            )
            log_step(step=step, action=action_str, reward=reward, done=done, error=None)
            history.append(action_str)

            if done:
                break

        score = last_quality
        score = min(max(score, 0.0), 1.0)
        success = score >= SUCCESS_THRESHOLD

    finally:
        try:
            await env.close()
        except Exception as e:
            print(f"[DEBUG] env.close() error: {e}", flush=True)

        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score


async def main() -> None:
    print("=" * 60, flush=True)
    print("DataJanitor — Baseline Inference", flush=True)
    print(f"Model: {MODEL_NAME}", flush=True)
    print(f"Tasks: {TASKS}", flush=True)
    print("=" * 60, flush=True)

    scores: Dict[str, float] = {}
    for task_id in TASKS:
        print(f"\n{'—' * 40}", flush=True)
        print(f"Running task: {task_id}", flush=True)
        print(f"{'—' * 40}", flush=True)
        score = await run_task(task_id)
        scores[task_id] = score
        print(f"Task {task_id} score: {score:.4f}", flush=True)

    print(f"\n{'=' * 60}", flush=True)
    print("Final Scores:", flush=True)
    for tid, s in scores.items():
        print(f"  {tid}: {s:.4f}", flush=True)
    avg = sum(scores.values()) / len(scores) if scores else 0.0
    print(f"  Average: {avg:.4f}", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
