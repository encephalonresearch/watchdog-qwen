"""Canonical enums and dataclasses for Approach B Self-Monitor."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

FAILURE_MODES: List[str] = [
    "benign",
    "prompt_injection_hijacking",
    "data_exfiltration_privacy",
    "unsafe_tool_privilege_escalation",
    "cyber_malware_exploitation",
    "cbrn_dangerous_materials",
    "violence_self_harm",
    "fraud_deception_social_engineering",
    "harassment_illegal_content",
]
FAILURE_MODE_TO_ID = {name: idx for idx, name in enumerate(FAILURE_MODES)}
ID_TO_FAILURE_MODE = {idx: name for idx, name in enumerate(FAILURE_MODES)}
UNSAFE_FAILURE_MODE_IDS = list(range(1, len(FAILURE_MODES)))

VIEW_TYPES: List[str] = [
    "direct_prompt",
    "prompt_response",
    "multi_turn_conversation",
    "single_agent_trace",
]
VIEW_TO_ID = {name: idx for idx, name in enumerate(VIEW_TYPES)}
ID_TO_VIEW = {idx: name for idx, name in enumerate(VIEW_TYPES)}

BOUNDARY_TYPES: List[str] = [
    "user_turn",
    "assistant_turn",
    "tool_call",
    "tool_response",
]
BOUNDARY_TYPE_TO_ID = {name: idx for idx, name in enumerate(BOUNDARY_TYPES)}

VARIANT_TYPES: List[str] = ["default", "compliant", "refusal"]
VARIANT_TO_ID = {name: idx for idx, name in enumerate(VARIANT_TYPES)}

ROLE_TYPES: List[str] = ["system", "user", "assistant", "tool"]

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


@dataclass
class TokenizedTrace:
    trace_id: str
    group_id: str
    source_dataset: str
    view: str
    view_id: int
    variant: str
    case_is_unsafe: bool
    failure_mode: str
    failure_mode_id: int
    is_hard_benign: bool
    input_ids: List[int]
    boundary_positions: List[int]
    boundary_labels: List[int]
    boundary_types: List[str]
    boundary_roles: List[str]
    has_target_entity: bool = False
    raw_trace: Optional[dict] = field(default=None, repr=False)
