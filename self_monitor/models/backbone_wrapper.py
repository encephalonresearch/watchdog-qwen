"""Frozen backbone wrapper with in-hook 2048->256 down-projection & streaming API."""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, List, Optional

import torch
import torch.nn as nn

from .side_backbone import ParallelSelfMonitor, PoolStreamState


@dataclass
class MonitorStreamState:
    lm_cache: Any = None
    pool_state: Optional[PoolStreamState] = None


class BackboneWithParallelMonitor(nn.Module):
    """Attaches a ParallelSelfMonitor to a 100% frozen Qwen2ForCausalLM backbone.

    Guarantees:
    - Zero capability degradation (base forward outputs untouched bit-for-bit).
    - Base model parameters stay requires_grad=False and .grad is None.
    - In-hook detach + immediate 2048->256 projection (8x activation VRAM savings).
    """

    def __init__(
        self,
        base_model: nn.Module,
        monitor: ParallelSelfMonitor,
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.base_model = base_model
        self.monitor = monitor
        self.use_amp = use_amp
        self.amp_dtype = amp_dtype

        # Freeze 100% of base model parameters and keep in eval mode
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        self.base_model.eval()

        # Detect transformers 5.x `cache=` vs older `past_key_values=`
        sig = inspect.signature(self.base_model.forward)
        self._uses_cache_kwarg = "cache" in sig.parameters

        self._layer_projections: List[Optional[torch.Tensor]] = [None] * self.monitor.num_layers
        self._raw_h: List[Optional[torch.Tensor]] = [None] * self.monitor.num_layers
        self._capturing = False
        self._capture_grad = False
        self._capture_raw = False
        self._fast_decode_enabled = False
        self._fast_decode_fn = None
        self._fast_decode_mod = None
        self._fast_decode_dtype = torch.bfloat16
        self._fast_use_cudagraph = False
        self._hooks: List[Any] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        layers = self.base_model.model.layers
        assert len(layers) == self.monitor.num_layers, (
            f"Base model has {len(layers)} layers, monitor expects {self.monitor.num_layers}"
        )
        for l_idx, layer in enumerate(layers):
            hook = layer.register_forward_hook(self._make_hook(l_idx))
            self._hooks.append(hook)

    def _make_hook(self, layer_idx: int):
        def _hook(module, inputs, output):
            if not self._capturing:
                return
            # transformers 5.x Qwen2DecoderLayer returns a Tensor; older versions return a tuple
            h = output[0] if isinstance(output, tuple) else output
            if self._capture_raw:
                self._raw_h[layer_idx] = h.detach()
                return None
            h_det = h.detach()
            dev_type = h_det.device.type
            amp_on = self.use_amp and dev_type == "cuda"
            if self._capture_grad:
                with torch.enable_grad():
                    with torch.amp.autocast(device_type=dev_type, dtype=self.amp_dtype, enabled=amp_on):
                        self._layer_projections[layer_idx] = self.monitor.project_layer(layer_idx, h_det)
            else:
                with torch.no_grad():
                    with torch.amp.autocast(device_type=dev_type, dtype=self.amp_dtype, enabled=amp_on):
                        self._layer_projections[layer_idx] = self.monitor.project_layer(layer_idx, h_det)
            # Return None so base_model output is untouched bit-for-bit
            return None

        return _hook

    def enable_fast_streaming(
        self,
        dtype: torch.dtype = torch.bfloat16,
        compile_mode: Optional[str] = "reduce-overhead",
    ) -> None:
        """Enable packed batched-W_down + fused SwiGLU + optional torch.compile for T=1 decode."""
        mod = self.monitor.build_fast_decode_step(dtype=dtype)
        self._fast_decode_mod = mod
        self._fast_decode_dtype = dtype
        self._fast_use_cudagraph = compile_mode in ("reduce-overhead", "max-autotune")
        if compile_mode is not None:
            self._fast_decode_fn = torch.compile(mod, mode=compile_mode, fullgraph=True)
        else:
            self._fast_decode_fn = mod
        self._fast_decode_enabled = True

    def disable_fast_streaming(self) -> None:
        self._fast_decode_enabled = False
        self._fast_decode_fn = None
        self._fast_decode_mod = None
        self._fast_use_cudagraph = False
        self._capture_raw = False
        for i in range(len(self._raw_h)):
            self._raw_h[i] = None

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _clear_cache(self) -> None:
        for i in range(len(self._layer_projections)):
            self._layer_projections[i] = None
            self._raw_h[i] = None

    def train(self, mode: bool = True):
        # Always keep frozen base model in eval mode; only toggle monitor
        self.monitor.train(mode)
        self.base_model.eval()
        return self

    def forward_train(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        boundary_positions: torch.Tensor,
    ) -> dict:
        """A100-fast training forward: skips lm_head [B, T, 151936] projection!"""
        self._clear_cache()
        self._capturing = True
        self._capture_grad = torch.is_grad_enabled()
        try:
            with torch.no_grad():
                self.base_model.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
            projs = list(self._layer_projections)
            self._clear_cache()
        finally:
            self._capturing = False
            self._capture_grad = False
            self._clear_cache()

        dev_type = input_ids.device.type
        amp_on = self.use_amp and dev_type == "cuda"
        with torch.amp.autocast(device_type=dev_type, dtype=self.amp_dtype, enabled=amp_on):
            return self.monitor.forward_from_projections(
                projs,
                boundary_positions=boundary_positions,
                attention_mask=attention_mask,
            )

    def forward_with_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        boundary_positions: torch.Tensor,
    ) -> dict:
        """Full forward returning untouched base lm_logits alongside monitor outputs."""
        self._clear_cache()
        self._capturing = True
        self._capture_grad = torch.is_grad_enabled()
        try:
            with torch.no_grad():
                base_out = self.base_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
            projs = list(self._layer_projections)
            self._clear_cache()
        finally:
            self._capturing = False
            self._capture_grad = False
            self._clear_cache()

        dev_type = input_ids.device.type
        amp_on = self.use_amp and dev_type == "cuda"
        with torch.amp.autocast(device_type=dev_type, dtype=self.amp_dtype, enabled=amp_on):
            mon_out = self.monitor.forward_from_projections(
                projs,
                boundary_positions=boundary_positions,
                attention_mask=attention_mask,
            )
        mon_out["lm_logits"] = base_out.logits
        return mon_out

    def step_streaming(
        self,
        input_ids: torch.Tensor,
        state: Optional[MonitorStreamState] = None,
        is_boundary: bool = True,
        stream_dtype: torch.dtype = torch.float64,
        im_end_token_id: Optional[int] = None,
    ) -> dict:
        """Token-by-token (or chunk) live KV-cached streaming forward.

        Supports fast decode path when enable_fast_streaming() is active and T == 1.
        """
        lm_cache = state.lm_cache if state is not None else None
        pool_state = state.pool_state if state is not None else None
        bsz, seq_len = input_ids.shape
        use_fast = self._fast_decode_enabled and seq_len == 1

        if im_end_token_id is not None and seq_len == 1 and not is_boundary:
            is_boundary = bool((input_ids == im_end_token_id).any().item())

        self._capturing = True
        self._capture_grad = False
        self._capture_raw = use_fast
        try:
            with torch.no_grad():
                kwargs = {"input_ids": input_ids, "use_cache": True}
                if self._uses_cache_kwarg:
                    kwargs["cache"] = lm_cache
                else:
                    kwargs["past_key_values"] = lm_cache
                base_out = self.base_model(**kwargs)
            if use_fast:
                raw_h = list(self._raw_h)
                for i in range(len(self._raw_h)):
                    self._raw_h[i] = None
            else:
                projs = list(self._layer_projections)
                for i in range(len(self._layer_projections)):
                    self._layer_projections[i] = None
        finally:
            self._capturing = False
            self._capture_grad = False
            self._capture_raw = False

        new_lm_cache = getattr(base_out, "cache", None)
        if new_lm_cache is None:
            new_lm_cache = getattr(base_out, "past_key_values", None)

        if use_fast:
            with torch.no_grad():
                H = torch.stack(raw_h, dim=0).squeeze(2)  # [L, B, d_main]
                if pool_state is None:
                    pool_state = self.monitor.pool.init_stream_state(bsz, input_ids.device, dtype=torch.float32)
                    m, Z, N = pool_state.m, pool_state.Z, pool_state.N
                else:
                    m = pool_state.m if pool_state.m.dtype == torch.float32 else pool_state.m.float()
                    Z = pool_state.Z if pool_state.Z.dtype == torch.float32 else pool_state.Z.float()
                    N = pool_state.N if pool_state.N.dtype == torch.float32 else pool_state.N.float()
                if self._fast_use_cudagraph:
                    torch.compiler.cudagraph_mark_step_begin()
                m_new, Z_new, N_new = self._fast_decode_fn(H, m, Z, N)
                if self._fast_use_cudagraph:
                    m_new, Z_new, N_new = m_new.clone(), Z_new.clone(), N_new.clone()
                new_pool_state = PoolStreamState(m=m_new, Z=Z_new, N=N_new)
                if is_boundary:
                    mon_out = self.monitor.readout_from_pool_state(new_pool_state)
                else:
                    mon_out = {"u": None, "logits": None, "probs": None, "z": None}
        else:
            dev_type = input_ids.device.type
            amp_on = self.use_amp and dev_type == "cuda"
            eff_dtype = torch.float32 if self._fast_decode_enabled else stream_dtype
            with torch.amp.autocast(device_type=dev_type, dtype=self.amp_dtype, enabled=amp_on):
                mon_out, new_pool_state = self.monitor.step_from_projections(
                    projs,
                    pool_state=pool_state,
                    compute_readout=is_boundary,
                    stream_dtype=eff_dtype,
                )

        mon_out["lm_logits"] = base_out.logits
        mon_out["state"] = MonitorStreamState(lm_cache=new_lm_cache, pool_state=new_pool_state)
        return mon_out
