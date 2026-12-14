# Research & Triage Agent

A stateful Python agent prototype built for step-by-step research and triage with checkpointing, step limits, fallback handling, and an automated evaluation harness.

## Key Capabilities
- **Planner & Sub-Question Breakdown:** Splits a research or triage brief into structured sub-questions.
- **Checkpointed State (`data/checkpoint.json`):** Tracks `completed_index`, `findings`, `errors`, and `status` so runs can pause and resume without losing completed steps.
- **Bounded Execution & Error Fallback:** Enforces `max_steps` to prevent runaway loops and falls back from external web lookup to a local knowledge base when errors occur.
- **Automated Evaluation Harness (`eval_harness.py`):** Runs regression test cases covering normal completion, step caps, and fallback behavior, measuring status, fallbacks, output contract, and latency.

## Project Files
- `tools.py`: Local knowledge base lookup and external summary lookup tool.
- `agent.py`: Typed Pydantic state, planner, checkpoint save/load, bounded loop, and Markdown brief generator.
- `llm_planner.py`: Optional free-tier LLM planner hook with deterministic fallback.
- `eval_harness.py`: Test suite and pass/fail scoring harness.
- `run_demo.py`: End-to-end demonstration of pause, resume, and fallback.
