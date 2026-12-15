from datetime import datetime, timezone
import json
import os
import time
from typing import Any, Dict, List
from pydantic import BaseModel, Field
from tools import search_local_kb, web_summary_lookup

CHECKPOINT_PATH = "data/checkpoint.json"


class Finding(BaseModel):
    sub_question: str
    source_used: str
    summary: str
    fallback_triggered: bool = False


class ErrorRecord(BaseModel):
    step: int
    sub_question: str
    error_type: str
    message: str
    timestamp_utc: str


class AgentState(BaseModel):
    brief_id: str
    topic: str
    sub_questions: List[str] = Field(default_factory=list)
    completed_index: int = 0
    steps_used: int = 0
    max_steps: int = 6
    findings: List[Finding] = Field(default_factory=list)
    errors: List[ErrorRecord] = Field(default_factory=list)
    skipped_duplicates: int = 0
    status: str = "initialized"


def plan_sub_questions(topic: str) -> List[str]:
    clean = topic.strip()
    return [
        f"Core concepts and overview of {clean}",
        f"Key perspectives, debates, or challenges in {clean}",
        f"Practical applications and evaluation of {clean}",
    ]


def save_checkpoint(state: AgentState, path: str = CHECKPOINT_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state.model_dump(), f, indent=2)


def load_checkpoint(path: str = CHECKPOINT_PATH) -> Dict[str, Any] | None:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_duplicate_finding(state: AgentState, new_finding: Finding) -> bool:
    new_q_key = new_finding.sub_question.strip().lower()
    new_sum_key = new_finding.summary.strip().lower()
    for existing in state.findings:
        if existing.sub_question.strip().lower() == new_q_key:
            return True
        if existing.summary.strip().lower() == new_sum_key:
            return True
    return False


def gather_for_sub_question(
    question: str,
    step_num: int,
    simulate_web_failure: bool = False,
) -> tuple[Finding, ErrorRecord | None]:
    try:
        web_result = web_summary_lookup(question, force_fail=simulate_web_failure)
        if "No instant web summary found" not in web_result:
            finding = Finding(
                sub_question=question,
                source_used="web_summary_lookup",
                summary=web_result[:450],
                fallback_triggered=False,
            )
            return finding, None
    except Exception as exc:
        err_record = ErrorRecord(
            step=step_num,
            sub_question=question,
            error_type=type(exc).__name__,
            message=str(exc) or "External lookup failed",
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )
        kb_fallback = search_local_kb(question)
        finding = Finding(
            sub_question=question,
            source_used="search_local_kb (fallback)",
            summary=f"[Fallback after {err_record.error_type}] {kb_fallback[:400]}",
            fallback_triggered=True,
        )
        return finding, err_record

    kb_result = search_local_kb(question)
    finding = Finding(
        sub_question=question,
        source_used="search_local_kb",
        summary=kb_result[:450],
        fallback_triggered=False,
    )
    return finding, None


def run_triage_agent(
    brief_id: str,
    topic: str,
    max_steps: int = 6,
    resume: bool = True,
    simulate_web_failure: bool = False,
) -> AgentState:
    existing = load_checkpoint() if resume else None

    if existing and existing.get("brief_id") == brief_id and existing.get("status") != "completed":
        state = AgentState(**existing)
        state.max_steps = max_steps
    else:
        state = AgentState(
            brief_id=brief_id,
            topic=topic,
            sub_questions=plan_sub_questions(topic),
            max_steps=max_steps,
            status="in_progress",
        )
        save_checkpoint(state)

    while state.completed_index < len(state.sub_questions):
        if state.steps_used >= state.max_steps:
            state.status = "paused_max_steps"
            save_checkpoint(state)
            return state

        state.steps_used += 1
        current_q = state.sub_questions[state.completed_index]

        finding, err_record = gather_for_sub_question(
            current_q,
            step_num=state.steps_used,
            simulate_web_failure=simulate_web_failure,
        )
        if err_record is not None:
            state.errors.append(err_record)

        if is_duplicate_finding(state, finding):
            state.skipped_duplicates += 1
        else:
            state.findings.append(finding)

        state.completed_index += 1
        state.status = "in_progress"
        save_checkpoint(state)
        time.sleep(0.2)

    state.status = "completed"
    save_checkpoint(state)
    return state


def build_triage_brief(state: AgentState) -> str:
    lines = [
        f"# Research & Triage Brief: {state.topic}",
        f"- Brief ID: {state.brief_id}",
        f"- Status: {state.status}",
        f"- Steps Used: {state.steps_used}/{state.max_steps}",
        f"- Fallbacks / Errors Logged: {len(state.errors)}",
        f"- Duplicates Skipped: {state.skipped_duplicates}",
        "",
        "## Findings by Sub-Question",
    ]
    for idx, item in enumerate(state.findings, start=1):
        lines.append(f"{idx}. **{item.sub_question}** ({item.source_used})")
        lines.append(f"   - {item.summary}")

    if state.errors:
        lines.append("")
        lines.append("## Structured Error Log")
        for err in state.errors:
            lines.append(
                f"- Step {err.step} | `{err.error_type}` on *{err.sub_question}*: "
                f"{err.message} ({err.timestamp_utc})"
            )

    return "\n".join(lines)
