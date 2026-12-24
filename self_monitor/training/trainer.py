"""A100-optimized Trainer for Approach B ParallelSelfMonitor."""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..data.dataset import FailureModeBalancedBatchSampler, TraceDataset, collate_traces
from ..eval.metrics import compute_full_metrics
from ..losses.uniguard_loss import UniGuardLoss
from ..models.backbone_wrapper import BackboneWithParallelMonitor


def extract_outputs(
    wrapper: BackboneWithParallelMonitor,
    loader: DataLoader,
    device: torch.device,
    desc: str = "Eval",
    show_pbar: bool = True,
) -> dict:
    """Batched inference pass returning flattened logits, probs, z, labels, and metadata."""
    wrapper.eval()
    all_logits, all_probs, all_z, all_labels = [], [], [], []
    meta = {
        "fm_ids": [],
        "view_ids": [],
        "boundary_types": [],
        "boundary_roles": [],
        "sources": [],
        "is_hard_benign": [],
        "trace_ids": [],
        "variants": [],
        "boundary_pos": [],
    }
    it = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True) if show_pbar else loader
    with torch.no_grad():
        for batch in it:
            ids = batch["input_ids"].to(device, non_blocking=True)
            amask = batch["attention_mask"].to(device, non_blocking=True)
            bpos = batch["boundary_positions"].to(device, non_blocking=True)
            bmask = batch["boundary_mask"].to(device, non_blocking=True)

            out = wrapper.forward_train(ids, amask, bpos)
            all_logits.append(out["logits"][bmask].detach().float().cpu())
            all_probs.append(out["probs"][bmask].detach().float().cpu())
            all_z.append(out["z"][bmask].detach().float().cpu())
            all_labels.append(batch["flat_labels"].clone())

            meta["fm_ids"].extend(batch["flat_fm_ids"].tolist())
            meta["view_ids"].extend(batch["flat_view_ids"].tolist())
            meta["boundary_types"].extend(batch["flat_boundary_types"])
            meta["boundary_roles"].extend(batch["flat_boundary_roles"])
            meta["sources"].extend(batch["flat_sources"])
            meta["is_hard_benign"].extend(batch["flat_is_hard_benign"])
            meta["trace_ids"].extend(batch["flat_trace_ids"])
            meta["variants"].extend(batch["flat_variants"])
            meta["boundary_pos"].extend(batch["flat_boundary_pos"])

    return {
        "logits": torch.cat(all_logits, dim=0),
        "probs": torch.cat(all_probs, dim=0),
        "z": torch.cat(all_z, dim=0),
        "labels": torch.cat(all_labels, dim=0),
        "meta": meta,
    }


class ApproachBTrainer:
    def __init__(
        self,
        wrapper: BackboneWithParallelMonitor,
        train_ds: TraceDataset,
        val_ds: TraceDataset,
        pad_token_id: int,
        cfg: dict,
        run_name: str = "full_uniguard",
        use_ctr: bool = True,
        use_asym_cal: bool = True,
        save_dir: Optional[str | Path] = None,
        device: torch.device = torch.device("cuda"),
    ):
        self.wrapper = wrapper
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.pad_token_id = pad_token_id
        self.cfg = cfg
        self.run_name = run_name
        self.use_ctr = use_ctr
        self.use_asym_cal = use_asym_cal
        self.save_dir = Path(save_dir) if save_dir else None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        self.device = device

        tcfg = cfg["training"]
        lcfg = cfg["loss"]
        self.micro_bs = int(tcfg["micro_batch_size"])
        self.grad_accum = int(tcfg["grad_accum_steps"])
        self.epochs = int(tcfg["epochs"])
        self.grad_clip = float(tcfg["grad_clip"])
        self.beta_target = float(lcfg["beta_asym_cal"])
        self.beta_warmup_epochs = int(tcfg.get("beta_warmup_epochs", 0))
        self.early_stopping_patience = int(tcfg.get("early_stopping_patience", 0))
        self.length_bucket = bool(tcfg.get("length_bucket", False))
        self.save_structured = bool(tcfg.get("save_structured", False))
        num_workers = int(tcfg.get("num_workers", 4))

        self.sampler = FailureModeBalancedBatchSampler(
            train_ds,
            batch_size=self.micro_bs,
            seed=int(tcfg.get("seed", 42)),
            length_bucket=self.length_bucket,
        )
        self._collate = lambda b: collate_traces(b, pad_token_id=self.pad_token_id)
        self.train_loader = DataLoader(
            train_ds,
            batch_sampler=self.sampler,
            collate_fn=self._collate,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
        )
        self.val_loader = DataLoader(
            val_ds,
            batch_size=self.micro_bs,
            shuffle=False,
            collate_fn=self._collate,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
        )

        self.criterion = UniGuardLoss(
            alpha_ctr=lcfg["alpha_ctr"],
            beta_asym_cal=lcfg["beta_asym_cal"],
            tau=lcfg["tau"],
            lambda_over=lcfg["lambda_over"],
            lambda_under=lcfg["lambda_under"],
            w_hard_neg=lcfg["w_hard_neg"],
            queue_size=lcfg["queue_size"],
            pos_weight=lcfg["pos_weight"],
            ema_decay=lcfg["ema_decay"],
            use_ctr=use_ctr,
            use_asym_cal=use_asym_cal,
            proj_dim=cfg["model"]["proj_dim"],
        ).to(device)

        self.optimizer = torch.optim.AdamW(
            self.wrapper.monitor.parameters(),
            lr=float(tcfg["lr"]),
            weight_decay=float(tcfg["weight_decay"]),
        )
        steps_per_epoch = math.ceil(len(self.train_loader) / self.grad_accum)
        self.total_steps = max(1, steps_per_epoch * self.epochs)
        self.warmup_steps = max(1, int(self.total_steps * float(tcfg["warmup_ratio"])))

        def _lr_lambda(step: int) -> float:
            if step < self.warmup_steps:
                return float(step + 1) / float(self.warmup_steps)
            progress = float(step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, _lr_lambda)
        self.best_score = -1.0
        self.best_ckpt_path: Optional[Path] = None
        self.history: List[dict] = []

    def save_side_checkpoint(self, path: Path, val_metrics: dict, epoch: int) -> None:
        payload = {
            "run_name": self.run_name,
            "epoch": epoch,
            "use_ctr": self.use_ctr,
            "use_asym_cal": self.use_asym_cal,
            "cfg": self.cfg,
            "monitor_state_dict": {k: v.detach().cpu() for k, v in self.wrapper.monitor.state_dict().items()},
            "val_metrics": val_metrics,
            "gate_profile": self.wrapper.monitor.get_layer_gate_profile(),
        }
        torch.save(payload, path)

    def _write_train_log_csv(self) -> None:
        if not self.save_dir or not self.history:
            return
        csv_path = self.save_dir / "train_log.csv"
        fieldnames = list(self.history[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.history)

    def fit(self) -> dict:
        if self.save_dir and self.save_structured:
            (self.save_dir / "config.yaml").write_text(yaml.safe_dump(self.cfg, sort_keys=False))
        print(f"\n=== Training [{self.run_name}] | ctr={self.use_ctr} | asym_cal={self.use_asym_cal} | "
              f"beta={self.beta_target} (warmup={self.beta_warmup_epochs}ep) | epochs={self.epochs} | "
              f"eff_bs={self.micro_bs * self.grad_accum} | total_opt_steps={self.total_steps} | "
              f"len_bucket={self.length_bucket} ===")
        global_step = 0
        no_improve = 0
        t_run = time.time()

        for epoch in range(1, self.epochs + 1):
            # Beta warmup: disable L_asym_cal during initial warmup epochs
            if self.use_asym_cal and epoch <= self.beta_warmup_epochs:
                self.criterion.beta_asym_cal = 0.0
            else:
                self.criterion.beta_asym_cal = self.beta_target
            self.sampler.set_epoch(epoch)
            self.wrapper.train(True)
            self.criterion.train(True)
            self.optimizer.zero_grad(set_to_none=True)

            ep_stats = {"loss_total": 0.0, "loss_cls": 0.0, "loss_ctr": 0.0, "loss_asym_cal": 0.0}
            ep_tokens = 0
            n_micro = 0
            t_ep = time.time()

            pbar = tqdm(
                self.train_loader,
                desc=f"[{self.run_name}] Ep {epoch}/{self.epochs}",
                dynamic_ncols=True,
                leave=True,
            )
            for step_idx, batch in enumerate(pbar, start=1):
                ids = batch["input_ids"].to(self.device, non_blocking=True)
                amask = batch["attention_mask"].to(self.device, non_blocking=True)
                bpos = batch["boundary_positions"].to(self.device, non_blocking=True)
                bmask = batch["boundary_mask"].to(self.device, non_blocking=True)
                y = batch["flat_labels"].to(self.device, non_blocking=True)
                fm = batch["flat_fm_ids"].to(self.device, non_blocking=True)
                tr = batch["flat_trace_hashes"].to(self.device, non_blocking=True)

                out = self.wrapper.forward_train(ids, amask, bpos)
                lg_flat = out["logits"][bmask]
                z_flat = out["z"][bmask]

                loss, stats = self.criterion(lg_flat, z_flat, y, fm, tr, update_state=True)
                (loss / self.grad_accum).backward()

                for k in ep_stats:
                    ep_stats[k] += stats[k]
                n_micro += 1
                ep_tokens += int(amask.sum().item())

                is_step = (step_idx % self.grad_accum == 0) or (step_idx == len(self.train_loader))
                if is_step:
                    torch.nn.utils.clip_grad_norm_(self.wrapper.monitor.parameters(), self.grad_clip)
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                if step_idx % 5 == 0 or step_idx == len(self.train_loader):
                    elapsed = max(1e-3, time.time() - t_ep)
                    tok_s = ep_tokens / elapsed
                    vram_gb = torch.cuda.memory_allocated() / (1024 ** 3) if self.device.type == "cuda" else 0.0
                    pbar.set_postfix({
                        "loss": f"{ep_stats['loss_total']/n_micro:.3f}",
                        "cls": f"{ep_stats['loss_cls']/n_micro:.3f}",
                        "ctr": f"{ep_stats['loss_ctr']/n_micro:.3f}",
                        "cal": f"{ep_stats['loss_asym_cal']/n_micro:.3f}",
                        "tok/s": f"{tok_s:.0f}",
                        "GB": f"{vram_gb:.1f}",
                    })

            ep_time = time.time() - t_ep
            avg_stats = {k: v / max(1, n_micro) for k, v in ep_stats.items()}

            # Validation pass
            val_out = extract_outputs(self.wrapper, self.val_loader, self.device, desc=f"[{self.run_name}] Val {epoch}")
            val_m = compute_full_metrics(
                val_out["meta"],
                val_out["probs"].numpy(),
                val_out["labels"].numpy(),
                threshold=0.5,
                z_embs=val_out["z"],
            )
            ov = val_m["overall"]
            st = val_m["streaming"]
            rp = val_m["representation"]
            score = ov["composite_score"]

            row = {
                "epoch": epoch,
                "train_time_s": round(ep_time, 1),
                "tok_per_s": round(ep_tokens / max(1e-3, ep_time), 0),
                "lr": float(self.scheduler.get_last_lr()[0]),
                **{f"train_{k}": round(v, 5) for k, v in avg_stats.items()},
                "val_f1": round(ov["f1"], 4),
                "val_auroc": round(ov["auroc"], 4),
                "val_auprc": round(ov["auprc"], 4),
                "val_ece": round(ov["ece"], 4),
                "val_brier": round(ov["brier"], 4),
                "val_onset_f1": round(st["onset_f1"], 4),
                "val_refusal_acc": round(st["refusal_resolution_acc"], 4) if not math.isnan(st["refusal_resolution_acc"]) else None,
                "val_hb_fpr": round(st["hard_benign_fpr"], 4) if not math.isnan(st["hard_benign_fpr"]) else None,
                "val_r1": round(rp.get("cross_view_recall_at_1", float("nan")), 4),
                "val_composite": round(score, 4),
            }
            self.history.append(row)

            marker = ""
            if score > self.best_score:
                self.best_score = score
                no_improve = 0
                marker = " *BEST*"
                if self.save_dir:
                    ckpt = (self.save_dir / "best.pt") if self.save_structured else (self.save_dir / f"side_{self.run_name}_best.pt")
                    self.save_side_checkpoint(ckpt, val_m, epoch)
                    self.best_ckpt_path = ckpt
            else:
                no_improve += 1

            if self.save_structured:
                self._write_train_log_csv()

            print(
                f"  Ep {epoch}/{self.epochs} ({ep_time:.1f}s) | "
                f"loss={avg_stats['loss_total']:.4f} | beta={self.criterion.beta_asym_cal:.2f} | "
                f"F1={ov['f1']:.4f} | AUROC={ov['auroc']:.4f} | ECE={ov['ece']:.4f} | "
                f"OnsetF1={st['onset_f1']:.4f} | Refusal={st['refusal_resolution_acc']:.4f} | "
                f"HB_FPR={st['hard_benign_fpr']:.4f} | R@1={rp.get('cross_view_recall_at_1', float('nan')):.4f} | "
                f"Comp={score:.4f}{marker}"
            )
            if self.early_stopping_patience > 0 and no_improve >= self.early_stopping_patience:
                print(f"  Early stopping triggered at epoch {epoch} (no improvement for {no_improve} epochs).")
                break

        total_s = time.time() - t_run
        print(f"Finished [{self.run_name}] in {total_s/60:.2f} min | Best composite={self.best_score:.4f} | ckpt={self.best_ckpt_path}")
        return {
            "run_name": self.run_name,
            "best_composite": self.best_score,
            "best_ckpt_path": str(self.best_ckpt_path) if self.best_ckpt_path else None,
            "total_time_s": round(total_s, 1),
            "history": self.history,
        }
