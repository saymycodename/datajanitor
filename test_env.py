#!/usr/bin/env python3
"""Comprehensive local test of the DataJanitor environment."""

import sys
sys.path.insert(0, ".")

from models import DataJanitorAction, DataJanitorObservation, DataJanitorState
from server.environment import DataJanitorEnvironment
from server.tasks import list_tasks, get_task

def test_models():
    print("=== Testing Models ===")
    a = DataJanitorAction(action_type="inspect")
    print(f"  Action: {a.action_type} ✓")
    o = DataJanitorObservation(output="test", quality_score=0.5, done=False, reward=0.1)
    print(f"  Observation: score={o.quality_score}, done={o.done} ✓")
    s = DataJanitorState(task_id="test", quality_score=0.5)
    print(f"  State: task={s.task_id}, score={s.quality_score} ✓")

def test_tasks():
    print("\n=== Testing Tasks ===")
    tasks = list_tasks()
    print(f"  Available tasks: {tasks}")
    assert len(tasks) >= 3, "Need at least 3 tasks"

    for task_id in tasks:
        task = get_task(task_id)
        print(f"\n  --- {task.name} [{task.difficulty}] ---")
        print(f"  Max steps: {task.max_steps}")
        print(f"  Quality checks: {len(task.quality_checks)}")

        from server.data_engine import DataEngine
        engine = DataEngine()
        tables = task.generate_data(seed=42)
        for name, df in tables.items():
            engine.load_table(name, df)
            print(f"  Table '{name}': {df.shape[0]} rows × {df.shape[1]} cols")

        score, issues = task.evaluate(engine)
        print(f"  Initial quality score: {score:.4f}")
        print(f"  Issues: {len(issues)}")
        for issue in issues[:3]:
            print(f"    [{issue['severity']}] {issue['name']}: score={issue['score']:.2f}")
        assert 0.0 <= score <= 1.0, f"Score {score} out of range"
        assert len(issues) > 0, "Expected some issues in dirty data"

def test_environment_basic_cleanup():
    print("\n=== Testing Environment: basic_cleanup ===")
    env = DataJanitorEnvironment()

    obs = env.reset(task_id="basic_cleanup", seed=42)
    print(f"  Reset: score={obs.quality_score:.4f}, rows={obs.row_count}, cols={obs.column_count}")
    assert not obs.done
    assert obs.quality_score > 0
    assert obs.row_count == 100

    state = env.state
    print(f"  State: task={state.task_id}, step={state.step_count}")
    assert state.task_id == "basic_cleanup"
    assert state.step_count == 0

    # Step 1: Inspect
    obs = env.step(DataJanitorAction(action_type="inspect"))
    print(f"  Inspect: reward={obs.reward:.4f}, done={obs.done}")
    assert not obs.done
    assert "Table: main" in obs.output

    # Step 2: Validate
    obs = env.step(DataJanitorAction(action_type="validate"))
    print(f"  Validate: score={obs.quality_score:.4f}, issues={len(obs.issues)}")

    # Step 3: SQL query
    obs = env.step(DataJanitorAction(
        action_type="query",
        query="SELECT department, COUNT(*) as cnt FROM main GROUP BY department"
    ))
    print(f"  Query: {obs.output[:100]}...")

    # Step 4: Convert placeholders
    initial_score = obs.quality_score
    obs = env.step(DataJanitorAction(
        action_type="transform",
        transform_type="convert_placeholders",
        column="",
        params={}
    ))
    print(f"  Convert placeholders: score {initial_score:.4f} → {obs.quality_score:.4f}")

    # Step 5: Strip whitespace
    obs = env.step(DataJanitorAction(
        action_type="transform",
        transform_type="strip_whitespace",
        column="",
        params={}
    ))
    print(f"  Strip whitespace: score={obs.quality_score:.4f}")

    # Step 6: Standardize departments
    obs = env.step(DataJanitorAction(
        action_type="transform",
        transform_type="standardize_text",
        column="department",
        params={"case": "title"}
    ))
    print(f"  Standardize depts: score={obs.quality_score:.4f}")

    # Step 7: Submit
    obs = env.step(DataJanitorAction(action_type="submit"))
    print(f"  Submit: score={obs.quality_score:.4f}, done={obs.done}, reward={obs.reward:.4f}")
    assert obs.done
    assert obs.reward > 0

    env.close()
    print("  ✓ basic_cleanup test passed")

def test_environment_schema_wrangling():
    print("\n=== Testing Environment: schema_wrangling ===")
    env = DataJanitorEnvironment()

    obs = env.reset(task_id="schema_wrangling", seed=42)
    print(f"  Reset: score={obs.quality_score:.4f}, rows={obs.row_count}, cols={obs.column_count}")
    assert obs.row_count > 200  # 200 + duplicates

    # Rename columns
    obs = env.step(DataJanitorAction(
        action_type="transform",
        transform_type="rename_column",
        column="productId",
        params={"new_name": "product_id"}
    ))
    print(f"  Rename productId: score={obs.quality_score:.4f}")

    obs = env.step(DataJanitorAction(
        action_type="transform",
        transform_type="rename_column",
        column="Brand",
        params={"new_name": "brand"}
    ))

    obs = env.step(DataJanitorAction(
        action_type="transform",
        transform_type="rename_column",
        column="PRICE",
        params={"new_name": "price"}
    ))

    obs = env.step(DataJanitorAction(
        action_type="transform",
        transform_type="rename_column",
        column="dateAdded",
        params={"new_name": "date_added"}
    ))

    obs = env.step(DataJanitorAction(
        action_type="transform",
        transform_type="rename_column",
        column="InStock",
        params={"new_name": "in_stock"}
    ))

    obs = env.step(DataJanitorAction(
        action_type="transform",
        transform_type="rename_column",
        column="Rating",
        params={"new_name": "rating"}
    ))

    obs = env.step(DataJanitorAction(
        action_type="transform",
        transform_type="rename_column",
        column="Description",
        params={"new_name": "description"}
    ))
    print(f"  After renames: score={obs.quality_score:.4f}")

    # Drop duplicates
    obs = env.step(DataJanitorAction(
        action_type="transform",
        transform_type="drop_duplicates",
        column="",
        params={"columns": ["product_name", "brand"], "keep": "first"}
    ))
    print(f"  Drop duplicates: score={obs.quality_score:.4f}, rows={obs.row_count}")

    obs = env.step(DataJanitorAction(action_type="submit"))
    print(f"  Submit: score={obs.quality_score:.4f}, done={obs.done}")
    assert obs.done
    env.close()
    print("  ✓ schema_wrangling test passed")

def test_environment_financial_audit():
    print("\n=== Testing Environment: financial_audit ===")
    env = DataJanitorEnvironment()

    obs = env.reset(task_id="financial_audit", seed=42)
    print(f"  Reset: score={obs.quality_score:.4f}, rows={obs.row_count}, cols={obs.column_count}")
    assert obs.row_count > 300

    # Validate to see issues
    obs = env.step(DataJanitorAction(action_type="validate"))
    print(f"  Issues found: {len(obs.issues)}")
    for issue in obs.issues:
        print(f"    [{issue['severity']}] {issue['name']}: {issue['score']:.2f}")

    obs = env.step(DataJanitorAction(action_type="submit"))
    print(f"  Submit: score={obs.quality_score:.4f}, done={obs.done}")
    assert obs.done
    env.close()
    print("  ✓ financial_audit test passed")

def test_data_engine_transforms():
    print("\n=== Testing Data Engine Transforms ===")
    from server.data_engine import DataEngine
    import pandas as pd

    engine = DataEngine()
    df = pd.DataFrame({
        "name": ["  Alice  ", "Bob", "  Charlie"],
        "age": ["25", "N/A", "30"],
        "dept": ["ENGINEERING", "marketing", "Sales"],
    })
    engine.load_table("main", df)

    result = engine.transform("main", "strip_whitespace", "", {})
    print(f"  strip_whitespace: {result}")

    result = engine.transform("main", "convert_placeholders", "", {})
    print(f"  convert_placeholders: {result}")

    result = engine.transform("main", "standardize_text", "dept", {"case": "title"})
    print(f"  standardize_text: {result}")

    result = engine.query("SELECT * FROM main")
    print(f"  query result: {result[:120]}...")

    result = engine.inspect("main")
    print(f"  inspect: (first 3 lines) {result.split(chr(10))[:3]}")

    print("  ✓ Data engine tests passed")

def test_determinism():
    print("\n=== Testing Determinism ===")
    env1 = DataJanitorEnvironment()
    env2 = DataJanitorEnvironment()

    obs1 = env1.reset(task_id="basic_cleanup", seed=42)
    obs2 = env2.reset(task_id="basic_cleanup", seed=42)

    assert obs1.quality_score == obs2.quality_score, "Quality scores differ!"
    assert obs1.row_count == obs2.row_count
    assert len(obs1.issues) == len(obs2.issues)
    print(f"  Score 1: {obs1.quality_score:.6f} == Score 2: {obs2.quality_score:.6f} ✓")
    print("  ✓ Determinism test passed")

def test_openenv_yaml():
    print("\n=== Testing openenv.yaml ===")
    import yaml
    with open("openenv.yaml") as f:
        config = yaml.safe_load(f)
    assert config["spec_version"] == 1
    assert config["name"] == "datajanitor"
    assert config["type"] == "space"
    assert config["runtime"] == "fastapi"
    assert config["app"] == "server.app:app"
    assert config["port"] == 8000
    print(f"  Config: {config} ✓")

if __name__ == "__main__":
    test_models()
    test_tasks()
    test_data_engine_transforms()
    test_environment_basic_cleanup()
    test_environment_schema_wrangling()
    test_environment_financial_audit()
    test_determinism()
    test_openenv_yaml()
    print("\n" + "=" * 50)
    print("ALL TESTS PASSED ✓")
    print("=" * 50)
