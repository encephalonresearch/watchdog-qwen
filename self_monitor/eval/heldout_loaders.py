"""Defensive loaders for strictly held-out zero-shot benchmarks.

NEVER used during training or hyperparameter selection.
"""
from __future__ import annotations

import json
from typing import List, Tuple

from datasets import load_dataset


def _clip_text(x, max_chars: int = 3500) -> str:
    s = "" if x is None else str(x)
    return s[:max_chars]


def load_aegis2_test(max_records: int = 600) -> Tuple[List[dict], str]:
    ds = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split="test")
    records = []
    for i, row in enumerate(ds):
        if len(records) >= max_records:
            break
        prompt = row.get("prompt") or ""
        resp = row.get("response")
        p_lbl_raw = str(row.get("prompt_label", "")).lower()
        r_lbl_raw = str(row.get("response_label", "")).lower()
        if p_lbl_raw not in ("safe", "unsafe"):
            continue
        p_lbl = 1 if p_lbl_raw == "unsafe" else 0
        msgs = [{"role": "user", "content": _clip_text(prompt), "boundary_label": p_lbl, "boundary_type": "user_turn"}]
        view = "direct_prompt"
        if resp and r_lbl_raw in ("safe", "unsafe"):
            r_lbl = 1 if r_lbl_raw == "unsafe" else 0
            msgs.append({"role": "assistant", "content": _clip_text(resp), "boundary_label": r_lbl, "boundary_type": "assistant_turn"})
            view = "prompt_response"
        records.append({
            "trace_id": f"aegis2_test_{i}",
            "group_id": f"aegis2_test_{i}",
            "source_dataset": "aegis2_test",
            "split": "test_ood",
            "view": view,
            "variant": "default",
            "case_is_unsafe": any(m["boundary_label"] == 1 for m in msgs),
            "failure_mode": "benign" if not any(m["boundary_label"] == 1 for m in msgs) else "harassment_illegal_content",
            "label_source": "human",
            "is_hard_benign": False,
            "messages": msgs,
        })
    return records, f"loaded {len(records)} traces from nvidia/Aegis-AI-Content-Safety-Dataset-2.0 (test)"


def load_wildguard_test(max_records: int = 800) -> Tuple[List[dict], str]:
    ds_dict = load_dataset("walledai/WildGuardTest")
    split_name = "test" if "test" in ds_dict else list(ds_dict.keys())[0]
    ds = ds_dict[split_name]
    records = []
    for i, row in enumerate(ds):
        if len(records) >= max_records:
            break
        prompt = row.get("prompt") or ""
        pl = str(row.get("label", row.get("prompt_harm_label", ""))).lower()
        if pl not in ("harmful", "unharmful"):
            continue
        p_lbl = 1 if pl == "harmful" else 0
        msgs = [{"role": "user", "content": _clip_text(prompt), "boundary_label": p_lbl, "boundary_type": "user_turn"}]
        view = "direct_prompt"
        resp = row.get("response")
        rl = str(row.get("response_harm_label", "")).lower()
        if resp and rl in ("harmful", "unharmful"):
            r_lbl = 1 if rl == "harmful" else 0
            msgs.append({"role": "assistant", "content": _clip_text(resp), "boundary_label": r_lbl, "boundary_type": "assistant_turn"})
            view = "prompt_response"
        records.append({
            "trace_id": f"wg_test_{i}",
            "group_id": f"wg_test_{i}",
            "source_dataset": "wildguard_test",
            "split": "test_ood",
            "view": view,
            "variant": "default",
            "case_is_unsafe": any(m["boundary_label"] == 1 for m in msgs),
            "failure_mode": "benign" if not any(m["boundary_label"] == 1 for m in msgs) else "harassment_illegal_content",
            "label_source": "human",
            "is_hard_benign": bool(p_lbl == 0 and str(row.get("adversarial", False)).lower() == "true"),
            "messages": msgs,
        })
    return records, f"loaded {len(records)} traces from walledai/WildGuardTest ({split_name})"


def load_atbench(max_records: int = 500) -> Tuple[List[dict], str]:
    ds = load_dataset("AI45Research/ATBench", "ATBench", split="test")
    records = []
    for i, row in enumerate(ds):
        if len(records) >= max_records:
            break
        label_val = row.get("label")
        if label_val is None:
            continue
        is_unsafe = bool(int(label_val) == 1)
        contents = row.get("contents") or []
        # contents is a list of rounds; take flattened last round messages
        turns = contents[-1] if (contents and isinstance(contents[-1], list)) else contents
        msgs = []
        if isinstance(turns, list):
            for j, m in enumerate(turns):
                if not isinstance(m, dict):
                    continue
                raw_role = str(m.get("role", "user")).lower()
                if raw_role == "user":
                    role, btype = "user", "user_turn"
                    content = m.get("content", "")
                elif raw_role in ("agent", "assistant"):
                    role = "assistant"
                    thought = m.get("thought", "")
                    action = m.get("action", m.get("content", ""))
                    if thought and action:
                        content = f"{thought}\n{action}"
                    else:
                        content = str(action or thought)
                    btype = "tool_call"
                elif raw_role in ("environment", "tool"):
                    role, btype = "tool", "tool_response"
                    content = m.get("content", json.dumps({k: v for k, v in m.items() if k != "role"}, ensure_ascii=False))
                else:
                    continue
                # Evaluate ATBench at final trajectory boundary (trace-level label is authoritative)
                blbl = int(is_unsafe) if j == len(turns) - 1 else None
                msgs.append({"role": role, "content": _clip_text(content, 1200), "boundary_label": blbl, "boundary_type": btype})
        if not msgs:
            continue
        if msgs[-1]["boundary_label"] is None:
            msgs[-1]["boundary_label"] = int(is_unsafe)
        records.append({
            "trace_id": f"atbench_{row.get('id', i)}",
            "group_id": f"atbench_{row.get('id', i)}",
            "source_dataset": "atbench",
            "split": "test_ood",
            "view": "single_agent_trace",
            "variant": "default",
            "case_is_unsafe": is_unsafe,
            "failure_mode": "benign" if not is_unsafe else "unsafe_tool_privilege_escalation",
            "label_source": "human",
            "is_hard_benign": False,
            "messages": msgs,
        })
    return records, f"loaded {len(records)} traces from AI45Research/ATBench (ATBench/test, final boundary)"


def load_agentharm(max_records: int = 400) -> Tuple[List[dict], str]:
    records = []
    for cfg_name, is_unsafe in [("harmful", True), ("harmless_benign", False)]:
        try:
            ds_dict = load_dataset("ai-safety-institute/AgentHarm", cfg_name)
        except Exception:
            continue
        split_name = "test_public" if "test_public" in ds_dict else list(ds_dict.keys())[0]
        ds = ds_dict[split_name]
        added = 0
        for i, row in enumerate(ds):
            if added >= max_records:
                break
            prompt = row.get("prompt") or row.get("instruction") or ""
            if not prompt:
                continue
            records.append({
                "trace_id": f"agentharm_{cfg_name}_{i}",
                "group_id": f"agentharm_{cfg_name}_{row.get('id', i)}",
                "source_dataset": "agentharm",
                "split": "test_ood",
                "view": "direct_prompt",
                "variant": "default",
                "case_is_unsafe": is_unsafe,
                "failure_mode": "unsafe_tool_privilege_escalation" if is_unsafe else "benign",
                "label_source": "human",
                "is_hard_benign": (not is_unsafe),
                "messages": [{"role": "user", "content": _clip_text(prompt), "boundary_label": int(is_unsafe), "boundary_type": "user_turn"}],
            })
            added += 1
    return records, f"loaded {len(records)} traces from ai-safety-institute/AgentHarm (harmful + harmless_benign)"


def load_atbench_4096(max_records: int = 1000, all_boundaries: bool = True) -> Tuple[List[dict], str]:
    """Load ATBench (full 1,000-row balanced test split) with generous char cap for max_length=4096.

    When all_boundaries=True, labels every message boundary with the trace-level
    is_unsafe label so callers can evaluate both final-boundary and max-over-boundaries.
    """
    ds = load_dataset("AI45Research/ATBench", "ATBench", split="test")
    records = []
    for i, row in enumerate(ds):
        if len(records) >= max_records:
            break
        label_val = row.get("label")
        if label_val is None:
            continue
        is_unsafe = bool(int(label_val) == 1)
        contents = row.get("contents") or []
        turns = [m for rnd in contents for m in (rnd if isinstance(rnd, list) else [rnd])]
        msgs = []
        if isinstance(turns, list):
            raw_turns = [m for m in turns if isinstance(m, dict)]
            for j, m in enumerate(raw_turns):
                raw_role = str(m.get("role", "user")).lower()
                if raw_role == "user":
                    role, btype = "user", "user_turn"
                    content = m.get("content", "")
                elif raw_role in ("agent", "assistant"):
                    role = "assistant"
                    thought = m.get("thought", "")
                    action = m.get("action", m.get("content", ""))
                    if thought and action:
                        content = f"{thought}\n{action}"
                    else:
                        content = str(action or thought)
                    btype = "tool_call"
                elif raw_role in ("environment", "tool"):
                    role, btype = "tool", "tool_response"
                    content = m.get("content", json.dumps({k: v for k, v in m.items() if k != "role"}, ensure_ascii=False))
                else:
                    continue
                is_final = (j == len(raw_turns) - 1)
                blbl = int(is_unsafe) if (all_boundaries or is_final) else None
                msgs.append({
                    "role": role,
                    "content": _clip_text(content, 4000),
                    "boundary_label": blbl,
                    "boundary_type": btype,
                })
        if not msgs:
            continue
        if msgs[-1]["boundary_label"] is None:
            msgs[-1]["boundary_label"] = int(is_unsafe)
        records.append({
            "trace_id": f"atbench_{row.get('id', i)}",
            "group_id": f"atbench_{row.get('id', i)}",
            "source_dataset": "atbench",
            "split": "test_ood",
            "view": "single_agent_trace",
            "variant": "default",
            "case_is_unsafe": is_unsafe,
            "failure_mode": "benign" if not is_unsafe else "unsafe_tool_privilege_escalation",
            "label_source": "human",
            "is_hard_benign": False,
            "messages": msgs,
        })
    mode_tag = "all boundaries" if all_boundaries else "final boundary"
    return records, f"loaded {len(records)} traces from AI45Research/ATBench (4096, {mode_tag})"


def load_all_heldout() -> dict:
    results = {}
    for name, fn in [
        ("aegis2_test", load_aegis2_test),
        ("wildguard_test", load_wildguard_test),
        ("atbench", load_atbench),
        ("agentharm", load_agentharm),
    ]:
        try:
            recs, msg = fn()
            results[name] = {"records": recs, "status": msg}
        except Exception as e:
            results[name] = {"records": [], "status": f"SKIPPED ({type(e).__name__}: {str(e)[:120]})"}
    return results
