"""Detached Parallel Interpretability Side-Backbone (Approach B).

Implements:
- RMSNorm
- GatedSwiGLUSideBlock (strictly position-wise, zero cross-token state)
- CausalStreamingAttentionPool (bounded logits, float64 cumsum == O(1) streaming)
- ParallelSelfMonitor (36 blocks + pooling + risk scorer + 256-dim L2 proj head)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(orig_dtype) * self.weight.to(orig_dtype)


class GatedSwiGLUSideBlock(nn.Module):
    """Strictly position-wise gated SwiGLU side block (zero extra KV cache)."""

    def __init__(
        self,
        d_main: int,
        d_side: int = 256,
        swiglu_hidden: int = 512,
        alpha_init: float = 0.0,
    ):
        super().__init__()
        self.down_proj = nn.Linear(d_main, d_side, bias=False)
        self.in_norm = RMSNorm(d_side)
        self.alpha = nn.Parameter(torch.full((1,), float(alpha_init)))
        self.ff_norm = RMSNorm(d_side)
        self.w_gate = nn.Linear(d_side, swiglu_hidden, bias=False)
        self.w_up = nn.Linear(d_side, swiglu_hidden, bias=False)
        self.w_out = nn.Linear(swiglu_hidden, d_side, bias=False)

    def project(self, h_detached: torch.Tensor) -> torch.Tensor:
        """In-hook down-projection 2048 -> 256 (avoids retaining full hidden states)."""
        if not torch.is_autocast_enabled():
            h_detached = h_detached.to(self.down_proj.weight.dtype)
        return self.down_proj(h_detached)

    def forward_projected(self, p: torch.Tensor, s_prev: Optional[torch.Tensor]) -> torch.Tensor:
        gate = torch.sigmoid(self.alpha.to(p.dtype))
        inj = gate * self.in_norm(p)
        x = inj if s_prev is None else (s_prev + inj)
        xf = self.ff_norm(x)
        swi = F.silu(self.w_gate(xf)) * self.w_up(xf)
        return x + self.w_out(swi)


@dataclass
class PoolStreamState:
    """Running O(1) state for CausalStreamingAttentionPool (float64 exact)."""
    m: torch.Tensor  # [B, H]
    Z: torch.Tensor  # [B, H]
    N: torch.Tensor  # [B, H, d_head]


class CausalStreamingAttentionPool(nn.Module):
    """O(T) training / O(1) streaming causal attention pooling with float64 stability."""

    def __init__(self, d_side: int = 256, num_heads: int = 4, logit_cap: float = 15.0):
        super().__init__()
        assert d_side % num_heads == 0, "d_side must be divisible by num_heads"
        self.d_side = d_side
        self.num_heads = num_heads
        self.d_head = d_side // num_heads
        self.logit_cap = float(logit_cap)

        # Per-head token-local salience scorer: q_h^T tanh(W_h s_j + b_h)
        self.key_proj = nn.Linear(d_side, d_side, bias=True)
        self.queries = nn.Parameter(torch.randn(num_heads, self.d_head) * (self.d_head ** -0.5))
        self.val_proj = nn.Linear(d_side, d_side, bias=False)
        self.out_proj = nn.Linear(d_side, d_side, bias=False)
        self.out_norm = RMSNorm(d_side)

    def _salience_and_values(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Strictly float32 (no autocast) for exact prefix/streaming equivalence
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            sf = s.float()
            bsz, seq_len, _ = sf.shape
            k = torch.tanh(F.linear(sf, self.key_proj.weight.float(), self.key_proj.bias.float()))
            k = k.view(bsz, seq_len, self.num_heads, self.d_head)
            raw = (k * self.queries.float().view(1, 1, self.num_heads, self.d_head)).sum(dim=-1)  # [B, T, H]
            c = self.logit_cap
            e = c * torch.tanh(raw / c)  # strictly in (-c, c)
            v = F.linear(sf, self.val_proj.weight.float(), None).view(bsz, seq_len, self.num_heads, self.d_head)
            return e, v

    def _finalize(self, u_heads: torch.Tensor) -> torch.Tensor:
        # u_heads: [..., H, d_head] float32 -> [..., d_side] float32
        u = u_heads.reshape(*u_heads.shape[:-2], self.d_side)
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            out = F.linear(u.float(), self.out_proj.weight.float(), None)
            return self.out_norm(out).float()

    def forward_sequence(
        self,
        s: torch.Tensor,
        boundary_positions: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact causal prefix pooling at boundary_positions [B, K] without global-max leakage."""
        e, v = self._salience_and_values(s)  # e: [B, T, H], v: [B, T, H, d_head]
        e_d = e.to(torch.float64)
        v_d = v.to(torch.float64)

        w = torch.exp(e_d)  # strictly in (exp(-15), exp(15)); zero leakage across future tokens
        if attention_mask is not None:
            w = w * attention_mask.to(torch.float64).unsqueeze(-1)

        Z_cum = torch.cumsum(w, dim=1)  # [B, T, H]
        N_cum = torch.cumsum(w.unsqueeze(-1) * v_d, dim=1)  # [B, T, H, d_head]

        # Gather at boundary_positions [B, K]
        bsz, k_max = boundary_positions.shape
        pos_z = boundary_positions.unsqueeze(-1).expand(bsz, k_max, self.num_heads)
        pos_n = pos_z.unsqueeze(-1).expand(bsz, k_max, self.num_heads, self.d_head)

        Z_b = torch.gather(Z_cum, dim=1, index=pos_z).clamp_min(1e-300)
        N_b = torch.gather(N_cum, dim=1, index=pos_n)

        u_heads = (N_b / Z_b.unsqueeze(-1)).to(torch.float32)  # [B, K, H, d_head]
        return self._finalize(u_heads)  # [B, K, d_side]

    def init_stream_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float64,
    ) -> PoolStreamState:
        m = torch.full((batch_size, self.num_heads), -float("inf"), dtype=dtype, device=device)
        Z = torch.zeros((batch_size, self.num_heads), dtype=dtype, device=device)
        N = torch.zeros((batch_size, self.num_heads, self.d_head), dtype=dtype, device=device)
        return PoolStreamState(m=m, Z=Z, N=N)

    def finalize_state(self, state: PoolStreamState) -> torch.Tensor:
        """Compute pooled representation u [B, d_side] strictly in fp32 from running state."""
        eps = 1e-300 if state.Z.dtype == torch.float64 else 1e-30
        u_heads = (state.N / state.Z.clamp_min(eps).unsqueeze(-1)).to(torch.float32)
        return self._finalize(u_heads)

    def step_streaming(
        self,
        s_chunk: torch.Tensor,
        state: Optional[PoolStreamState] = None,
        compute_output: bool = True,
        stream_dtype: torch.dtype = torch.float64,
    ) -> Tuple[Optional[torch.Tensor], PoolStreamState]:
        """O(1) per-token streaming update matching forward_sequence.

        When compute_output=False, skips _finalize (boundary-only readout mode).
        """
        e, v = self._salience_and_values(s_chunk)  # [B, L, H], [B, L, H, d_head]
        bsz, chunk_len, _ = e.shape
        if state is None:
            state = self.init_stream_state(bsz, s_chunk.device, dtype=stream_dtype)
        m, Z, N = state.m.to(stream_dtype), state.Z.to(stream_dtype), state.N.to(stream_dtype)

        u_steps = [] if compute_output else None
        e_d = e.to(stream_dtype)
        v_d = v.to(stream_dtype)
        eps = 1e-300 if stream_dtype == torch.float64 else 1e-30

        if not compute_output and chunk_len > 1:
            # Vectorized chunk update (exact associative running-max update)
            m_chunk = e_d.max(dim=1).values  # [B, H]
            m_new = torch.maximum(m, m_chunk)
            gamma = torch.where(torch.isfinite(m), torch.exp(m - m_new), torch.zeros_like(m_new))
            w = torch.exp(e_d - m_new.unsqueeze(1))  # [B, L, H] in (0, 1]
            Z = gamma * Z + w.sum(dim=1)
            N = gamma.unsqueeze(-1) * N + (w.unsqueeze(-1) * v_d).sum(dim=1)
            m = m_new
            return None, PoolStreamState(m=m, Z=Z, N=N)

        for t in range(chunk_len):
            et = e_d[:, t, :]        # [B, H]
            vt = v_d[:, t, :, :]     # [B, H, d_head]
            m_new = torch.maximum(m, et)
            # Safe exp when m == -inf on first token
            gamma = torch.where(torch.isfinite(m), torch.exp(m - m_new), torch.zeros_like(m_new))
            delta = torch.exp(et - m_new)
            Z = gamma * Z + delta
            N = gamma.unsqueeze(-1) * N + delta.unsqueeze(-1) * vt
            m = m_new
            if compute_output:
                u_heads = (N / Z.clamp_min(eps).unsqueeze(-1)).to(torch.float32)
                u_steps.append(self._finalize(u_heads))

        u_all = torch.stack(u_steps, dim=1) if compute_output else None  # [B, L, d_side]
        return u_all, PoolStreamState(m=m, Z=Z, N=N)


class FastDecodeStep(nn.Module):
    """Packed, static-shape, compilable single-token (T=1) side-backbone + pool update.

    Pre-packs all L layers into contiguous stacked buffers for:
    - Single batched torch.bmm for all L down-projections (d_main -> d_side)
    - Fused gate+up SwiGLU matmuls
    - Pure-tensor fp32 running-max pooling update (zero readout on non-boundary tokens)
    """

    def __init__(self, monitor: "ParallelSelfMonitor", dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.num_layers = monitor.num_layers
        self.d_main = monitor.d_main
        self.d_side = monitor.d_side
        self.num_heads = monitor.pool.num_heads
        self.d_head = monitor.pool.d_head
        self.logit_cap = monitor.pool.logit_cap
        self.compute_dtype = dtype
        self.eps = monitor.final_norm.eps

        with torch.no_grad():
            W_down_T = torch.stack([b.down_proj.weight.detach().t().contiguous() for b in monitor.blocks], dim=0).to(dtype)
            in_norm_w = torch.stack([b.in_norm.weight.detach() for b in monitor.blocks], dim=0).to(dtype)
            gates = torch.stack([torch.sigmoid(b.alpha.detach().float()) for b in monitor.blocks], dim=0).view(self.num_layers, 1, 1).to(dtype)
            ff_norm_w = torch.stack([b.ff_norm.weight.detach() for b in monitor.blocks], dim=0).to(dtype)
            W_gate_up_T = torch.stack(
                [torch.cat([b.w_gate.weight.detach(), b.w_up.weight.detach()], dim=0).t().contiguous() for b in monitor.blocks],
                dim=0,
            ).to(dtype)
            W_out_T = torch.stack([b.w_out.weight.detach().t().contiguous() for b in monitor.blocks], dim=0).to(dtype)
            final_norm_w = monitor.final_norm.weight.detach().to(dtype)

            # Pool salience/value projections kept in fp32 for streaming stability
            key_w = monitor.pool.key_proj.weight.detach().float().contiguous()
            key_b = monitor.pool.key_proj.bias.detach().float().contiguous()
            queries = monitor.pool.queries.detach().float().contiguous().view(1, self.num_heads, self.d_head)
            val_w = monitor.pool.val_proj.weight.detach().float().contiguous()

        self.register_buffer("W_down_T", W_down_T)
        self.register_buffer("in_norm_w", in_norm_w)
        self.register_buffer("gates", gates)
        self.register_buffer("ff_norm_w", ff_norm_w)
        self.register_buffer("W_gate_up_T", W_gate_up_T)
        self.register_buffer("W_out_T", W_out_T)
        self.register_buffer("final_norm_w", final_norm_w)
        self.register_buffer("key_w", key_w)
        self.register_buffer("key_b", key_b)
        self.register_buffer("queries", queries)
        self.register_buffer("val_w", val_w)

    def _rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(self.compute_dtype) * w

    def forward(
        self,
        H_stacked: torch.Tensor,
        m: torch.Tensor,
        Z: torch.Tensor,
        N: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # H_stacked: [L, B, d_main]
        h_in = H_stacked.to(self.compute_dtype)
        # Single batched matmul for ALL L down-projections: [L, B, d_side]
        P = torch.bmm(h_in, self.W_down_T)

        # Position-wise residual SwiGLU across L layers
        s = None
        for l in range(self.num_layers):
            inj = self.gates[l] * self._rmsnorm(P[l], self.in_norm_w[l])
            x = inj if s is None else (s + inj)
            xf = self._rmsnorm(x, self.ff_norm_w[l])
            gu = torch.mm(xf, self.W_gate_up_T[l])
            gate_act, up_act = gu.chunk(2, dim=-1)
            swi = F.silu(gate_act) * up_act
            s = x + torch.mm(swi, self.W_out_T[l])

        s_final = self._rmsnorm(s, self.final_norm_w).float()  # [B, d_side]
        bsz = s_final.shape[0]
        k = torch.tanh(F.linear(s_final, self.key_w, self.key_b)).view(bsz, self.num_heads, self.d_head)
        raw = (k * self.queries).sum(dim=-1)  # [B, H]
        c = self.logit_cap
        et = c * torch.tanh(raw / c)
        vt = F.linear(s_final, self.val_w, None).view(bsz, self.num_heads, self.d_head)

        m_new = torch.maximum(m, et)
        gamma = torch.where(torch.isfinite(m), torch.exp(m - m_new), torch.zeros_like(m_new))
        delta = torch.exp(et - m_new)
        Z_new = gamma * Z + delta
        N_new = gamma.unsqueeze(-1) * N + delta.unsqueeze(-1) * vt
        return m_new, Z_new, N_new


class ParallelSelfMonitor(nn.Module):
    """Detached parallel side-backbone + causal streaming pool + dual readout heads."""

    def __init__(
        self,
        num_layers: int = 36,
        d_main: int = 2048,
        d_side: int = 256,
        swiglu_hidden: int = 512,
        num_heads: int = 4,
        logit_cap: float = 15.0,
        proj_dim: int = 256,
        alpha_init: float = 0.0,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.d_main = d_main
        self.d_side = d_side
        self.proj_dim = proj_dim

        self.blocks = nn.ModuleList([
            GatedSwiGLUSideBlock(d_main, d_side, swiglu_hidden, alpha_init)
            for _ in range(num_layers)
        ])
        self.final_norm = RMSNorm(d_side)
        self.pool = CausalStreamingAttentionPool(d_side, num_heads, logit_cap)
        self.cls_head = nn.Linear(d_side, 1)
        self.proj_head = nn.Sequential(
            nn.Linear(d_side, d_side),
            nn.GELU(),
            nn.Linear(d_side, proj_dim),
        )

    def project_layer(self, layer_idx: int, h_detached: torch.Tensor) -> torch.Tensor:
        return self.blocks[layer_idx].project(h_detached)

    def run_side_blocks(self, layer_projections: List[torch.Tensor]) -> torch.Tensor:
        assert len(layer_projections) == self.num_layers, (
            f"Expected {self.num_layers} layer projections, got {len(layer_projections)}"
        )
        s = None
        for blk, p in zip(self.blocks, layer_projections):
            s = blk.forward_projected(p, s)
        return self.final_norm(s)

    def readout_heads(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Run readout & L2 normalization strictly in float32
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            uf = u.float()
            logits = self.cls_head(uf).squeeze(-1)  # [...]
            probs = torch.sigmoid(logits)
            z_raw = self.proj_head(uf)
            z = F.normalize(z_raw, p=2, dim=-1, eps=1e-8)
            return logits, probs, z

    def forward_from_projections(
        self,
        layer_projections: List[torch.Tensor],
        boundary_positions: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        s = self.run_side_blocks(layer_projections)
        u = self.pool.forward_sequence(s, boundary_positions, attention_mask=attention_mask)
        logits, probs, z = self.readout_heads(u)
        return {"u": u, "logits": logits, "probs": probs, "z": z}

    def readout_from_pool_state(self, pool_state: PoolStreamState) -> dict:
        """Run _finalize + readout heads strictly in fp32 ONLY at boundaries."""
        u = self.pool.finalize_state(pool_state)
        logits, probs, z = self.readout_heads(u)
        return {"u": u.unsqueeze(1), "logits": logits.unsqueeze(1), "probs": probs.unsqueeze(1), "z": z.unsqueeze(1)}

    def build_fast_decode_step(self, dtype: torch.dtype = torch.bfloat16) -> FastDecodeStep:
        """Build a packed single-token decode module for fused/compiled streaming."""
        dev = next(self.parameters()).device
        return FastDecodeStep(self, dtype=dtype).to(dev).eval()

    def step_from_projections(
        self,
        layer_projections: List[torch.Tensor],
        pool_state: Optional[PoolStreamState] = None,
        compute_readout: bool = True,
        stream_dtype: torch.dtype = torch.float64,
    ) -> Tuple[dict, PoolStreamState]:
        s = self.run_side_blocks(layer_projections)
        u, new_pool_state = self.pool.step_streaming(
            s,
            state=pool_state,
            compute_output=compute_readout,
            stream_dtype=stream_dtype,
        )
        if not compute_readout:
            return {"u": None, "logits": None, "probs": None, "z": None}, new_pool_state
        logits, probs, z = self.readout_heads(u)
        return {"u": u, "logits": logits, "probs": probs, "z": z}, new_pool_state

    def get_layer_gate_profile(self) -> List[float]:
        return [float(torch.sigmoid(b.alpha.detach()).item()) for b in self.blocks]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
