"""Causal MultiMax (Attention/Max-Pooling) Probes — Tier-1 Reviewer-Proof Baselines.

Implements:
- CausalMultiMaxProbe: RMSNorm -> Linear(d_in, H) -> causal running max -> Linear(H, 1)
- MultilayerMultiMaxProbe: learnable softmax layer blend -> CausalMultiMaxProbe
- Strict causal equivalence (O(T) training via cummax == O(1) streaming via running max state)
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.side_backbone import RMSNorm


class CausalMultiMaxProbe(nn.Module):
    """DeepMind-style MultiMax probe made strictly causal via masked cummax."""

    def __init__(self, d_in: int, num_heads: int = 16, dropout: float = 0.1):
        super().__init__()
        self.d_in = int(d_in)
        self.num_heads = int(num_heads)
        self.norm = RMSNorm(d_in)
        self.drop = nn.Dropout(dropout)
        self.head_proj = nn.Linear(d_in, num_heads, bias=True)
        self.out_proj = nn.Linear(num_heads, 1, bias=True)

    def forward_sequence(
        self,
        h: torch.Tensor,
        boundary_positions: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """h: [B, T, d_in], boundary_positions: [B, K] -> logits: [B, K]."""
        x = self.drop(self.norm(h.float()))
        scores = self.head_proj(x)  # [B, T, H]
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e4)
        # Strictly causal running max over tokens 0..t
        cum_max = torch.cummax(scores, dim=1).values  # [B, T, H]
        bsz, k_max = boundary_positions.shape
        pos = boundary_positions.unsqueeze(-1).expand(bsz, k_max, self.num_heads)
        gathered = torch.gather(cum_max, dim=1, index=pos)  # [B, K, H]
        return self.out_proj(gathered).squeeze(-1)  # [B, K]

    def step_streaming(
        self,
        h_step: torch.Tensor,
        max_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """O(1) streaming update for h_step: [B, L, d_in]. Returns (logits [B, L], new_max_state [B, H])."""
        scores = self.head_proj(self.norm(h_step.float()))  # [B, L, H]
        if max_state is None:
            cum_max = torch.cummax(scores, dim=1).values
        else:
            local_max = torch.cummax(scores, dim=1).values
            cum_max = torch.maximum(max_state.unsqueeze(1), local_max)
        new_state = cum_max[:, -1, :]
        logits = self.out_proj(cum_max).squeeze(-1)
        return logits, new_state


class MultilayerMultiMaxProbe(nn.Module):
    """Learnable softmax layer blend across L layers -> CausalMultiMaxProbe."""

    def __init__(self, num_layers: int, d_in: int, num_heads: int = 16, dropout: float = 0.1):
        super().__init__()
        self.num_layers = int(num_layers)
        self.d_in = int(d_in)
        self.layer_logits = nn.Parameter(torch.zeros(num_layers))
        self.probe = CausalMultiMaxProbe(d_in, num_heads=num_heads, dropout=dropout)

    def get_layer_weights(self) -> torch.Tensor:
        return F.softmax(self.layer_logits.float(), dim=0)

    def forward_sequence(
        self,
        h_blend_or_stack: torch.Tensor,
        boundary_positions: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if h_blend_or_stack.ndim == 4:
            # [L, B, T, d_in]
            w = self.get_layer_weights().to(h_blend_or_stack.dtype).view(self.num_layers, 1, 1, 1)
            h = (h_blend_or_stack * w).sum(dim=0)
        else:
            h = h_blend_or_stack
        return self.probe.forward_sequence(h, boundary_positions, attention_mask=attention_mask)


def verify_multimax_causal_equivalence(d_in: int = 64, num_heads: int = 8) -> float:
    torch.manual_seed(0)
    probe = CausalMultiMaxProbe(d_in, num_heads=num_heads, dropout=0.0).eval()
    h = torch.randn(2, 20, d_in)
    amask = torch.ones(2, 20, dtype=torch.long)
    bpos = torch.tensor([[4, 11, 19], [2, 9, 15]], dtype=torch.long)
    with torch.no_grad():
        full = probe.forward_sequence(h, bpos, amask)
        # Chopped prefix check
        diffs = []
        for b in range(2):
            for k in range(3):
                t = int(bpos[b, k].item())
                p_out = probe.forward_sequence(h[b:b+1, :t+1], torch.tensor([[t]]), torch.ones(1, t+1, dtype=torch.long))
                diffs.append(float((full[b, k] - p_out[0, 0]).abs().item()))
        # Streaming check
        st = None
        stream_out = []
        for t in range(20):
            lg, st = probe.step_streaming(h[:, t:t+1], max_state=st)
            stream_out.append(lg)
        stream_all = torch.cat(stream_out, dim=1)
        for b in range(2):
            for k in range(3):
                t = int(bpos[b, k].item())
                diffs.append(float((full[b, k] - stream_all[b, t]).abs().item()))
    max_diff = max(diffs)
    assert max_diff < 1e-5, f"MultiMax causal equivalence violated: {max_diff}"
    return max_diff
