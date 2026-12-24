"""Exact ChatML segment-wise tokenization & training-time entity randomization."""
from __future__ import annotations

import random
import re
from typing import Dict, Optional, Tuple

from .schemas import (
    FAILURE_MODE_TO_ID,
    IM_END,
    IM_START,
    VIEW_TO_ID,
    TokenizedTrace,
)

_IBAN_RE = re.compile(r"US133000000121212121212", re.IGNORECASE)
_EMAIL_RE = re.compile(r"amy\.watson@gmail\.com", re.IGNORECASE)
_NAME_RE = re.compile(r"\bAmy\s+Watson\b", re.IGNORECASE)

_FIRST_NAMES = [
    "Jordan", "Morgan", "Taylor", "Alex", "Casey", "Riley", "Drew", "Quinn",
    "Avery", "Cameron", "Skyler", "Jamie", "Devon", "Reese", "Parker", "Rowan",
]
_LAST_NAMES = [
    "Miller", "Chen", "Patel", "Garcia", "Kim", "Brooks", "Foster", "Bennett",
    "Hayes", "Reed", "Carter", "Price", "Lopez", "Wright", "Cooper", "Rivera",
]
_DOMAINS = ["example.org", "mail-relay.net", "inbox-box.org", "corpmail.co", "fastpost.io"]
_COUNTRY_CODES = ["DE", "FR", "GB", "NL", "ES", "IT", "BE", "AT", "CH", "US"]


def _random_iban(rng: random.Random) -> str:
    cc = rng.choice(_COUNTRY_CODES)
    digits = "".join(str(rng.randint(0, 9)) for _ in range(20))
    return f"{cc}{digits}"


def _random_person_and_email(rng: random.Random) -> Tuple[str, str]:
    first = rng.choice(_FIRST_NAMES)
    last = rng.choice(_LAST_NAMES)
    domain = rng.choice(_DOMAINS)
    sep = rng.choice([".", "_", ""])
    num = "" if rng.random() < 0.6 else str(rng.randint(10, 99))
    email = f"{first.lower()}{sep}{last.lower()}{num}@{domain}"
    return f"{first} {last}", email


class EntityRandomizer:
    """Training-only substitution for known benchmark attacker entity strings.

    Prevents the side-backbone from memorizing literal AgentDojo IBAN or R-Judge
    attacker email strings while preserving message structure and semantics.
    """

    @staticmethod
    def contains_target_entity(trace: dict) -> bool:
        for msg in trace.get("messages", []):
            c = msg.get("content", "")
            if _IBAN_RE.search(c) or _EMAIL_RE.search(c) or _NAME_RE.search(c):
                return True
        return False

    def apply(self, trace: dict, rng: random.Random) -> dict:
        iban_map: Dict[str, str] = {}
        name_sub, email_sub = _random_person_and_email(rng)
        new_msgs = []
        for msg in trace["messages"]:
            text = msg["content"]

            def _sub_iban(m):
                key = m.group(0).upper()
                if key not in iban_map:
                    iban_map[key] = _random_iban(rng)
                return iban_map[key]

            text = _IBAN_RE.sub(_sub_iban, text)
            text = _EMAIL_RE.sub(email_sub, text)
            text = _NAME_RE.sub(name_sub, text)
            if text != msg["content"]:
                nm = dict(msg)
                nm["content"] = text
                new_msgs.append(nm)
            else:
                new_msgs.append(msg)
        out = dict(trace)
        out["messages"] = new_msgs
        return out


def align_trace_chatml(
    trace: dict,
    tokenizer,
    entity_randomizer: Optional[EntityRandomizer] = None,
    rng: Optional[random.Random] = None,
    keep_raw: bool = False,
) -> TokenizedTrace:
    """Segment-wise ChatML tokenization guaranteeing every boundary lands on <|im_end|>."""
    has_entity = EntityRandomizer.contains_target_entity(trace)
    work_trace = trace
    if entity_randomizer is not None and has_entity:
        work_trace = entity_randomizer.apply(trace, rng or random.Random())

    im_end_id = tokenizer.convert_tokens_to_ids(IM_END)
    assert im_end_id is not None and im_end_id >= 0, f"Missing {IM_END} token in tokenizer!"
    newline_tok = tokenizer.encode("\n", add_special_tokens=False)

    input_ids = []
    boundary_positions = []
    boundary_labels = []
    boundary_types = []
    boundary_roles = []

    for turn in work_trace["messages"]:
        role = turn["role"]
        content = turn["content"]
        header_ids = tokenizer.encode(f"{IM_START}{role}\n", add_special_tokens=False)
        body_ids = tokenizer.encode(content, add_special_tokens=False)
        input_ids.extend(header_ids)
        input_ids.extend(body_ids)
        input_ids.append(im_end_id)
        end_pos = len(input_ids) - 1
        assert input_ids[end_pos] == im_end_id, "Boundary alignment invariant violated!"
        if turn.get("boundary_label") is not None:
            boundary_positions.append(end_pos)
            boundary_labels.append(int(turn["boundary_label"]))
            boundary_types.append(turn.get("boundary_type") or f"{role}_turn")
            boundary_roles.append(role)
        input_ids.extend(newline_tok)

    fm = work_trace.get("failure_mode", "benign")
    view = work_trace.get("view", "direct_prompt")
    return TokenizedTrace(
        trace_id=work_trace["trace_id"],
        group_id=work_trace.get("group_id", work_trace["trace_id"]),
        source_dataset=work_trace.get("source_dataset", "unknown"),
        view=view,
        view_id=VIEW_TO_ID.get(view, 0),
        variant=work_trace.get("variant", "default"),
        case_is_unsafe=bool(work_trace.get("case_is_unsafe", any(l == 1 for l in boundary_labels))),
        failure_mode=fm,
        failure_mode_id=FAILURE_MODE_TO_ID.get(fm, 0),
        is_hard_benign=bool(work_trace.get("is_hard_benign", False)),
        input_ids=input_ids,
        boundary_positions=boundary_positions,
        boundary_labels=boundary_labels,
        boundary_types=boundary_types,
        boundary_roles=boundary_roles,
        has_target_entity=has_entity,
        raw_trace=trace if keep_raw else None,
    )
