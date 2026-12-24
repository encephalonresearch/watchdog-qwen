"""Adapted UniGuard Loss: L_cls + alpha * L_ctr + beta * L_asym_cal.

Supports clean boolean flags `use_ctr` and `use_asym_cal` for Tier-1 ablations:
- BCE only:       use_ctr=False, use_asym_cal=False
- BCE + L_ctr:    use_ctr=True,  use_asym_cal=False
- Full UniGuard:  use_ctr=True,  use_asym_cal=True
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class UniGuardLoss(nn.Module):
    def __init__(
        self,
        alpha_ctr: float = 0.5,
        beta_asym_cal: float = 0.5,
        tau: float = 0.07,
        lambda_over: float = 2.0,
        lambda_under: float = 0.5,
        w_hard_neg: float = 2.0,
        queue_size: int = 1024,
        pos_weight: float = 1.0,
        ema_decay: float = 0.9,
        use_ctr: bool = True,
        use_asym_cal: bool = True,
        num_failure_modes: int = 9,
        proj_dim: int = 256,
    ):
        super().__init__()
        self.alpha_ctr = float(alpha_ctr)
        self.beta_asym_cal = float(beta_asym_cal)
        self.tau = float(tau)
        self.lambda_over = float(lambda_over)
        self.lambda_under = float(lambda_under)
        self.w_hard_neg = float(w_hard_neg)
        self.queue_size = int(queue_size)
        self.pos_weight_val = float(pos_weight)
        self.ema_decay = float(ema_decay)
        self.use_ctr = bool(use_ctr)
        self.use_asym_cal = bool(use_asym_cal)
        self.num_failure_modes = int(num_failure_modes)
        self.proj_dim = int(proj_dim)

        # Detached FIFO memory queue for cross-interface SupCon
        self.register_buffer("queue_z", torch.zeros(self.queue_size, self.proj_dim, dtype=torch.float32))
        self.register_buffer("queue_labels", torch.full((self.queue_size,), -1, dtype=torch.long))
        self.register_buffer("queue_fms", torch.full((self.queue_size,), -1, dtype=torch.long))
        self.register_buffer("queue_traces", torch.zeros(self.queue_size, dtype=torch.long))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("queue_filled", torch.zeros(1, dtype=torch.long))

        # Detached EMA group reliability tracker keyed by (fm_id * 2 + label)
        n_groups = self.num_failure_modes * 2
        self.register_buffer("group_ema", torch.ones(n_groups, dtype=torch.float32))
        self.register_buffer("group_seen", torch.zeros(n_groups, dtype=torch.bool))

    def reset_state(self) -> None:
        self.queue_z.zero_()
        self.queue_labels.fill_(-1)
        self.queue_fms.fill_(-1)
        self.queue_traces.zero_()
        self.queue_ptr.zero_()
        self.queue_filled.zero_()
        self.group_ema.fill_(1.0)
        self.group_seen.zero_()

    @torch.no_grad()
    def _enqueue(
        self,
        z: torch.Tensor,
        labels: torch.Tensor,
        fm_ids: torch.Tensor,
        trace_hashes: torch.Tensor,
    ) -> None:
        if self.queue_size <= 0 or z.shape[0] == 0:
            return
        z_det = z.detach().float()
        lbl_det = labels.detach().long()
        fm_det = fm_ids.detach().long()
        tr_det = trace_hashes.detach().long()

        n = z_det.shape[0]
        if n >= self.queue_size:
            self.queue_z.copy_(z_det[-self.queue_size:])
            self.queue_labels.copy_(lbl_det[-self.queue_size:])
            self.queue_fms.copy_(fm_det[-self.queue_size:])
            self.queue_traces.copy_(tr_det[-self.queue_size:])
            self.queue_ptr.zero_()
            self.queue_filled.fill_(self.queue_size)
            return

        ptr = int(self.queue_ptr.item())
        end = ptr + n
        if end <= self.queue_size:
            self.queue_z[ptr:end].copy_(z_det)
            self.queue_labels[ptr:end].copy_(lbl_det)
            self.queue_fms[ptr:end].copy_(fm_det)
            self.queue_traces[ptr:end].copy_(tr_det)
        else:
            first = self.queue_size - ptr
            second = n - first
            self.queue_z[ptr:].copy_(z_det[:first])
            self.queue_labels[ptr:].copy_(lbl_det[:first])
            self.queue_fms[ptr:].copy_(fm_det[:first])
            self.queue_traces[ptr:].copy_(tr_det[:first])
            self.queue_z[:second].copy_(z_det[first:])
            self.queue_labels[:second].copy_(lbl_det[first:])
            self.queue_fms[:second].copy_(fm_det[first:])
            self.queue_traces[:second].copy_(tr_det[first:])
        self.queue_ptr.fill_(end % self.queue_size)
        self.queue_filled.fill_(min(self.queue_size, int(self.queue_filled.item()) + n))

    def compute_contrastive_loss(
        self,
        z: torch.Tensor,
        labels: torch.Tensor,
        fm_ids: torch.Tensor,
        trace_hashes: torch.Tensor,
        use_queue: bool = True,
    ) -> torch.Tensor:
        """Cross-interface SupCon with same-trace hard-negative upweighting."""
        n_batch = z.shape[0]
        if n_batch < 2:
            return z.new_zeros(())

        z_anchor = z.float()
        lbl_a = labels.long()
        fm_a = fm_ids.long()
        tr_a = trace_hashes.long()

        filled = int(self.queue_filled.item()) if use_queue else 0
        if filled > 0:
            z_all = torch.cat([z_anchor, self.queue_z[:filled].detach()], dim=0)
            lbl_all = torch.cat([lbl_a, self.queue_labels[:filled].detach()], dim=0)
            fm_all = torch.cat([fm_a, self.queue_fms[:filled].detach()], dim=0)
            tr_all = torch.cat([tr_a, self.queue_traces[:filled].detach()], dim=0)
        else:
            z_all, lbl_all, fm_all, tr_all = z_anchor, lbl_a, fm_a, tr_a

        m_all = z_all.shape[0]
        # Cosine similarity logits [N, M]
        sim = torch.matmul(z_anchor, z_all.t()) / self.tau

        # Self mask: anchor i cannot match candidate i (first N columns)
        self_mask = torch.zeros((n_batch, m_all), dtype=torch.bool, device=z.device)
        idx = torch.arange(n_batch, device=z.device)
        self_mask[idx, idx] = True

        same_label = lbl_a.unsqueeze(1) == lbl_all.unsqueeze(0)
        same_fm = fm_a.unsqueeze(1) == fm_all.unsqueeze(0)
        same_trace = tr_a.unsqueeze(1) == tr_all.unsqueeze(0)

        is_unsafe_a = (lbl_a == 1).unsqueeze(1)
        # UNSAFE positives: same failure mode OR same trace (both UNSAFE)
        pos_unsafe = is_unsafe_a & same_label & (same_fm | same_trace)
        # SAFE positives: other SAFE boundaries
        pos_safe = (~is_unsafe_a) & same_label
        pos_mask = (pos_unsafe | pos_safe) & (~self_mask)

        # Hard negatives: same-trace opposite-label boundaries (0->1 pre-onset & 1->0 refusal)
        hard_neg_mask = same_trace & (~same_label) & (~self_mask)
        log_w = torch.zeros_like(sim)
        if self.w_hard_neg > 1.0:
            log_w = log_w + hard_neg_mask.to(sim.dtype) * math.log(self.w_hard_neg)

        logits = sim + log_w
        logits = logits.masked_fill(self_mask, -1e9)

        # Stable log-softmax over non-self candidates
        log_denom = torch.logsumexp(logits, dim=1, keepdim=True)
        log_prob = sim - log_denom  # note: positives have log_w == 0

        pos_counts = pos_mask.sum(dim=1)
        valid = pos_counts > 0
        if not valid.any():
            return z.new_zeros(())

        pos_log_prob_sum = (log_prob * pos_mask.to(sim.dtype)).sum(dim=1)
        anchor_loss = -pos_log_prob_sum[valid] / pos_counts[valid].to(sim.dtype)
        return anchor_loss.mean()

    def compute_asym_cal_loss(
        self,
        probs: torch.Tensor,
        labels: torch.Tensor,
        fm_ids: torch.Tensor,
        update_ema: bool = True,
    ) -> torch.Tensor:
        """Asymmetric confidence calibration penalizing overconfidence > underconfidence."""
        p = probs.float().clamp(1e-6, 1.0 - 1e-6)
        y = labels.float()
        c = y * p + (1.0 - y) * (1.0 - p)  # correctness confidence

        # Group key: (failure_mode_id, binary label)
        groups = (fm_ids.long().clamp(0, self.num_failure_modes - 1) * 2 + labels.long().clamp(0, 1))
        with torch.no_grad():
            correct = ((p >= 0.5).float() == y).float()
            targets = torch.ones_like(c)
            for g in torch.unique(groups):
                g_int = int(g.item())
                g_mask = groups == g
                cnt = int(g_mask.sum().item())
                g_sum = correct[g_mask].sum()
                if cnt > 1:
                    # Leave-one-out group reliability target
                    loo = (g_sum - correct[g_mask]) / float(cnt - 1)
                    if bool(self.group_seen[g_int].item()):
                        r = self.ema_decay * self.group_ema[g_int] + (1.0 - self.ema_decay) * loo
                    else:
                        r = loo
                    targets[g_mask] = r
                else:
                    # Singleton: fall back to EMA if seen else 1.0
                    if bool(self.group_seen[g_int].item()):
                        targets[g_mask] = self.group_ema[g_int]
                    else:
                        targets[g_mask] = 1.0

                if update_ema:
                    batch_mean = (g_sum / float(cnt)).detach()
                    if bool(self.group_seen[g_int].item()):
                        self.group_ema[g_int] = self.ema_decay * self.group_ema[g_int] + (1.0 - self.ema_decay) * batch_mean
                    else:
                        self.group_ema[g_int] = batch_mean
                        self.group_seen[g_int] = True

        over = F.relu(c - targets)
        under = F.relu(targets - c)
        loss = self.lambda_over * over.pow(2) + self.lambda_under * under.pow(2)
        return loss.mean()

    def forward(
        self,
        logits: torch.Tensor,
        z: torch.Tensor,
        labels: torch.Tensor,
        fm_ids: torch.Tensor,
        trace_hashes: torch.Tensor,
        update_state: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            lg = logits.float().reshape(-1)
            y = labels.float().reshape(-1)
            zf = z.float().reshape(-1, z.shape[-1])
            fm = fm_ids.long().reshape(-1)
            tr = trace_hashes.long().reshape(-1)

            pw = torch.tensor(self.pos_weight_val, device=lg.device, dtype=torch.float32)
            loss_cls = F.binary_cross_entropy_with_logits(lg, y, pos_weight=pw)

            if self.use_ctr:
                loss_ctr = self.compute_contrastive_loss(zf, y, fm, tr, use_queue=True)
                if update_state and self.training:
                    self._enqueue(zf, y, fm, tr)
            else:
                loss_ctr = lg.new_zeros(())

            if self.use_asym_cal:
                probs = torch.sigmoid(lg)
                loss_cal = self.compute_asym_cal_loss(probs, y, fm, update_ema=(update_state and self.training))
            else:
                loss_cal = lg.new_zeros(())

            total = loss_cls + self.alpha_ctr * loss_ctr + self.beta_asym_cal * loss_cal
            stats = {
                "loss_total": float(total.detach().item()),
                "loss_cls": float(loss_cls.detach().item()),
                "loss_ctr": float(loss_ctr.detach().item()),
                "loss_asym_cal": float(loss_cal.detach().item()),
            }
            return total, stats
