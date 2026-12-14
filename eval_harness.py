import os
import time
from typing import Dict, List
from agent import build_triage_brief, run_triage_agent

TEST_CASES: List[Dict] = [
    {
        "id": "CASE-1-NORMAL",
        "topic": "agent memory",
        "max_steps": 5,
        "simulate_web_failure": False,
        "expect_completed": True,
        "expect_fallback": False,
    },
    {
        "id": "CASE-2-STEP-CAP",
        "topic": "agent failure modes",
        "max_steps": 1,
        "simulate_web_failure": False,
        "expect_completed": False,
        "expect_fallback": False,
    },
    {
        "id": "CASE-3-FALLBACK",
        "topic": "evaluation harness",
        "max_steps": 5,
        "simulate_web_failure": True,
        "expect_completed": True,
        "expect_fallback": True,
    },
]

def evaluate_suite() -> None:
    ckpt = "data/checkpoint.json"
    passed_count = 0

    print(f"{'Case ID':<18} | {'Status':<16} | {'Fallback':<8} | {'Latency':<8} | {'Result'}")
    print("-" * 75)

    for idx, case in enumerate(TEST_CASES, start=1):
        if os.path.exists(ckpt):
            os.remove(ckpt)

        start_t = time.perf_counter()
        state = run_triage_agent(
            brief_id=f"EVAL-{idx}",
            topic=case["topic"],
            max_steps=case["max_steps"],
            resume=False,
            simulate_web_failure=case["simulate_web_failure"],
        )
        elapsed_ms = (time.perf_counter() - start_t) * 1000

        is_completed = state.status == "completed"
        had_fallback = len(state.errors) > 0
        brief_text = build_triage_brief(state)

        checks = [
            is_completed == case["expect_completed"],
            had_fallback == case["expect_fallback"],
            len(state.findings) >= 1,
            "# Research & Triage Brief:" in brief_text,
            state.steps_used <= case["max_steps"],
        ]
        passed = all(checks)
        if passed:
            passed_count += 1

        print(
            f"{case['id']:<18} | {state.status:<16} | {str(had_fallback):<8} | "
            f"{elapsed_ms:>6.1f}ms | {'PASS' if passed else 'FAIL'}"
        )

    print("-" * 75)
    print(f"Score: {passed_count}/{len(TEST_CASES)} test cases passed.")

if __name__ == "__main__":
    evaluate_suite()
