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
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set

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

TASKS = ["financial_audit", "schema_wrangling", "basic_cleanup"]
MAX_STEPS = {"financial_audit": 50, "schema_wrangling": 40, "basic_cleanup": 30}
SUCCESS_THRESHOLD = 0.70
HIGH_QUALITY_THRESHOLD = 0.85

SYSTEM_PROMPT = """\
You are an expert data cleaning agent. You interact with a DataJanitor environment
that contains dirty tabular data. Your goal is to maximize the data quality score.

RESPOND WITH ONLY A SINGLE JSON OBJECT. No explanation, no markdown.

Available actions:

1. {"action_type": "inspect"}
2. {"action_type": "query", "query": "<SQL on table 'main'>"}
3. {"action_type": "transform", "transform_type": "<type>", "column": "<col>", "params": {...}}
4. {"action_type": "validate"}
5. {"action_type": "submit"}

Key transforms:
- convert_placeholders: Replace 'N/A','null','none','' with proper nulls. Apply ONCE.
- fill_null: Fill nulls. params: {strategy: mean|median|mode|constant, value: ...}
- strip_whitespace: Trim whitespace from string columns
- standardize_text: params: {case: lower|upper|title|strip}
- cast_type: params: {dtype: int|float|str|datetime|bool}
- drop_duplicates: params: {columns: [...], keep: first|last}
- rename_column: params: {new_name: "..."}
- regex_replace: params: {pattern: "...", replacement: "..."}
- map_values: params: {mapping: {old: new, ...}}
- replace_values: params: {old_value: "...", new_value: "..."}
- parse_date: Parse dates to YYYY-MM-DD. params: {format: "..."} (optional)
- clip_values: params: {min: ..., max: ...}
- drop_null: Drop rows with nulls. params: {columns: [...], how: any|all}
- set_value: Set values by condition. params: {condition: "SQL WHERE", value: ...}
- recalculate: Recompute column. params: {expression: "pandas eval expr"}

CRITICAL RULES:
- NEVER repeat a transform+column combo that already returned reward=0.
- Each transform should fix a SPECIFIC issue from the quality report.
- If quality > 0.85 and you can't find more issues, submit.
- When you've addressed all fixable issues, submit immediately. Don't waste steps.
- Check the BLOCKED ACTIONS list — those combos have been tried and failed.
"""


# ---------------------------------------------------------------------------
# Structured logging
# ---------------------------------------------------------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={done} error={error}", flush=True)


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    print(
        f"[END] success={success} steps={steps} score={score:.2f} "
        f"total_reward={sum(rewards):.2f} rewards={[round(r, 2) for r in rewards]}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# LLM interaction
# ---------------------------------------------------------------------------

def parse_action(text: str) -> DataJanitorAction:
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


def build_user_message(
    step_num: int,
    observation_text: str,
    quality_score: float,
    issues: List[Dict],
    steps_left: int,
    action_log: List[Dict[str, Any]],
    phase: str,
    blocked_actions: Set[str],
    column_status: Dict[str, Dict],
) -> str:
    issue_summary = "\n".join(
        f"  - [{i['severity']}] {i['name']} (score: {i.get('score', '?'):.2f}): {i['description'][:120]}"
        for i in issues
    ) if issues else "  None — all checks passing!"

    history_lines = []
    for entry in action_log[-8:]:
        act = entry.get("action", "?")
        tx = entry.get("transform") or ""
        col = entry.get("column") or ""
        delta = entry.get("quality_delta", 0)
        tag = f"{act}"
        if tx:
            tag += f"/{tx}"
        if col:
            tag += f"({col})"
        sign = "+" if delta > 0 else ""
        history_lines.append(f"    step {entry['step']}: {tag} -> d={sign}{delta:.2f}")
    history_block = "\n".join(history_lines) if history_lines else "    (none yet)"

    blocked_str = ", ".join(sorted(blocked_actions)[-15:]) if blocked_actions else "(none)"

    col_lines = []
    for col, info in sorted(column_status.items()):
        attempts = info.get("attempts", 0)
        best = info.get("best_delta", 0)
        last_tx = info.get("last_transform", "-")
        if attempts > 0:
            col_lines.append(f"    {col}: {attempts} transforms, best d={best:+.2f}, last={last_tx}")
    col_block = "\n".join(col_lines) if col_lines else "    (no transforms applied yet)"

    msg = (
        f"Step {step_num}/{step_num + steps_left} | Quality: {quality_score:.2f} | Steps left: {steps_left}\n"
        f"Phase: {phase}\n\n"
        f"Last action result:\n{observation_text[:2000]}\n\n"
        f"Quality issues:\n{issue_summary}\n\n"
        f"Action history (recent):\n{history_block}\n\n"
        f"Column status:\n{col_block}\n\n"
        f"BLOCKED (already tried, no effect): {blocked_str}\n\n"
    )

    if phase == "explore":
        msg += (
            "You are in the EXPLORATION phase. Use inspect, validate, or query to understand the data.\n"
            "Do NOT apply transforms yet. Respond with JSON only."
        )
    elif phase == "reassess":
        msg += (
            "Your recent transforms had NO effect. Study the quality issues above carefully.\n"
            "Pick a COMPLETELY DIFFERENT strategy — different transform AND column than "
            "anything in your blocked list. If quality is already >0.85, just submit.\n"
            "Respond with JSON only."
        )
    elif phase == "plan":
        msg += (
            "Choose the SINGLE most impactful transform to fix the highest-severity issue.\n"
            "Target a SPECIFIC column. Do NOT pick anything from the BLOCKED list.\n"
            "Respond with JSON only."
        )
    else:
        msg += "Choose your next action. Respond with JSON only."

    return msg


def get_model_action(
    client: OpenAI,
    user_msg: str,
    conversation: List[Dict[str, str]],
) -> DataJanitorAction:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(conversation[-12:])
    messages.append({"role": "user", "content": user_msg})

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.1,
            max_tokens=400,
        )
        text = response.choices[0].message.content or ""
        return parse_action(text)
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        return DataJanitorAction(action_type="validate")


# ---------------------------------------------------------------------------
# Agent control logic
# ---------------------------------------------------------------------------

def action_key(action: DataJanitorAction) -> str:
    parts = [action.action_type]
    if action.transform_type:
        parts.append(action.transform_type)
    if action.column:
        parts.append(action.column)
    return "|".join(parts)


def consecutive_zero_transforms(action_log: List[Dict[str, Any]]) -> int:
    """Count consecutive transform steps with zero reward from the end."""
    count = 0
    for entry in reversed(action_log):
        if entry.get("action") != "transform":
            continue
        if abs(entry.get("quality_delta", 0)) < 0.005:
            count += 1
        else:
            break
    return count


def detect_loop(action_log: List[Dict[str, Any]], window: int = 6) -> bool:
    """Detect A->B->A->B oscillation among transforms."""
    transform_steps = [e for e in action_log if e.get("action") == "transform"]
    if len(transform_steps) < window:
        return False
    recent_keys = [
        f"{e.get('transform')}|{e.get('column')}"
        for e in transform_steps[-window:]
    ]
    return len(set(recent_keys)) <= 2


EXPLORE_SEQUENCE = [
    DataJanitorAction(action_type="inspect"),
    DataJanitorAction(action_type="validate"),
    DataJanitorAction(action_type="query", query="SELECT COUNT(*) as total_rows FROM main"),
]


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

async def run_task(task_id: str) -> float:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    env = await DataJanitorEnv.from_docker_image(IMAGE_NAME, message_timeout_s=120.0)

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    max_steps = MAX_STEPS.get(task_id, 40)

    action_log: List[Dict[str, Any]] = []
    blocked_actions: Set[str] = set()
    column_status: Dict[str, Dict] = defaultdict(lambda: {"attempts": 0, "best_delta": 0.0, "last_transform": ""})
    conversation: List[Dict[str, str]] = []
    reassess_count = 0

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

            # --- Phase selection ---
            if step <= len(EXPLORE_SEQUENCE):
                phase = "explore"
                action = EXPLORE_SEQUENCE[step - 1]

            elif steps_left <= 1:
                phase = "submit"
                action = DataJanitorAction(action_type="submit")

            elif detect_loop(action_log, window=6):
                phase = "submit"
                action = DataJanitorAction(action_type="submit")

            elif consecutive_zero_transforms(action_log) >= 3:
                reassess_count += 1
                if reassess_count <= 2:
                    phase = "reassess"
                    user_msg = build_user_message(
                        step, last_output, last_quality, last_issues,
                        steps_left, action_log, "reassess",
                        blocked_actions, dict(column_status),
                    )
                    action = get_model_action(client, user_msg, conversation)
                    key = action_key(action)
                    retry = 0
                    while key in blocked_actions and retry < 2:
                        nudge = f"Action {key} is BLOCKED. Pick something completely different."
                        conversation.append({"role": "user", "content": nudge})
                        action = get_model_action(client, nudge, conversation)
                        key = action_key(action)
                        retry += 1
                    conversation.append({"role": "user", "content": user_msg})
                    conversation.append({"role": "assistant", "content": json.dumps(
                        {"action_type": action.action_type,
                         "transform_type": action.transform_type,
                         "column": action.column}, default=str
                    )})
                else:
                    phase = "submit"
                    action = DataJanitorAction(action_type="submit")

            elif last_quality >= HIGH_QUALITY_THRESHOLD and not last_issues:
                phase = "submit"
                action = DataJanitorAction(action_type="submit")

            else:
                phase = "plan"
                user_msg = build_user_message(
                    step, last_output, last_quality, last_issues,
                    steps_left, action_log, phase,
                    blocked_actions, dict(column_status),
                )
                action = get_model_action(client, user_msg, conversation)

                key = action_key(action)
                retry = 0
                while key in blocked_actions and retry < 2:
                    conversation.append({"role": "user", "content": user_msg})
                    conversation.append({"role": "assistant", "content": json.dumps(
                        {"action_type": action.action_type,
                         "transform_type": action.transform_type,
                         "column": action.column}, default=str
                    )})
                    nudge = (
                        f"Action ({key}) is BLOCKED — it already failed. "
                        f"Pick a DIFFERENT transform and/or column."
                    )
                    conversation.append({"role": "user", "content": nudge})
                    action = get_model_action(client, nudge, conversation)
                    key = action_key(action)
                    retry += 1

                conversation.append({"role": "user", "content": user_msg})
                conversation.append({"role": "assistant", "content": json.dumps(
                    {"action_type": action.action_type,
                     "transform_type": action.transform_type,
                     "column": action.column}, default=str
                )})

            # --- Execute ---
            result = await env.step(action)
            obs = result.observation
            reward = result.reward or 0.0
            done = result.done

            rewards.append(reward)
            steps_taken = step

            quality_delta = obs.quality_score - last_quality
            last_output = obs.output
            last_quality = obs.quality_score
            last_issues = obs.issues

            action_log.append({
                "step": step,
                "action": action.action_type,
                "transform": action.transform_type or None,
                "column": action.column or None,
                "reward": round(reward, 2),
                "quality_delta": round(quality_delta, 2),
            })

            if action.action_type == "transform":
                col = action.column or ""
                cs = column_status[col]
                cs["attempts"] += 1
                cs["last_transform"] = action.transform_type or ""
                cs["best_delta"] = max(cs["best_delta"], quality_delta)

                if abs(quality_delta) < 0.005:
                    blocked_actions.add(action_key(action))
                else:
                    reassess_count = 0

            action_str = json.dumps(
                {"type": action.action_type, "transform": action.transform_type, "col": action.column},
                default=str,
            )
            log_step(step=step, action=action_str, reward=reward, done=done, error=None)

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
        print(f"\n{'=' * 40}", flush=True)
        print(f"Running task: {task_id}", flush=True)
        print(f"{'=' * 40}", flush=True)
        score = await run_task(task_id)
        scores[task_id] = score
        print(f"Task {task_id} score: {score:.2f}", flush=True)

    print(f"\n{'=' * 60}", flush=True)
    print("Final Scores:", flush=True)
    for tid, s in scores.items():
        print(f"  {tid}: {s:.2f}", flush=True)
    avg = sum(scores.values()) / len(scores) if scores else 0.0
    print(f"  Average: {avg:.2f}", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
