"""Standalone CLI entrypoint for training Approach B ParallelSelfMonitor."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from self_monitor.data.dataset import TraceDataset
from self_monitor.models.backbone_wrapper import BackboneWithParallelMonitor
from self_monitor.models.side_backbone import ParallelSelfMonitor
from self_monitor.training.trainer import ApproachBTrainer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="/content/self_monitor/configs/approach_b_qwen25_3b.yaml")
    p.add_argument("--run_name", default="full_uniguard")
    p.add_argument("--no_ctr", action="store_true")
    p.add_argument("--no_asym_cal", action="store_true")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    tok = AutoTokenizer.from_pretrained(cfg["model"]["base_model_name"])
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(cfg["model"]["base_model_name"], dtype=amp_dtype, attn_implementation="sdpa").to(device)

    mcfg = cfg["model"]
    monitor = ParallelSelfMonitor(
        num_layers=mcfg["num_layers"], d_main=mcfg["d_main"], d_side=mcfg["d_side"],
        swiglu_hidden=mcfg["swiglu_hidden"], num_heads=mcfg["pool_heads"],
        logit_cap=mcfg["logit_cap"], proj_dim=mcfg["proj_dim"], alpha_init=mcfg["alpha_init"],
    ).to(device)
    wrapper = BackboneWithParallelMonitor(base, monitor, use_amp=True, amp_dtype=amp_dtype)

    data_dir = Path(cfg["paths"]["data_dir"])
    train_ds = TraceDataset(data_dir / "train.jsonl", tok, augment_entities=cfg["training"]["augment_entities"], max_seq_len=cfg["training"]["max_seq_len"])
    val_ds = TraceDataset(data_dir / "val.jsonl", tok, augment_entities=False, max_seq_len=cfg["training"]["max_seq_len"])

    trainer = ApproachBTrainer(
        wrapper, train_ds, val_ds, tok.pad_token_id, cfg,
        run_name=args.run_name, use_ctr=not args.no_ctr, use_asym_cal=not args.no_asym_cal,
        save_dir=cfg["paths"]["checkpoints_dir"], device=device,
    )
    res = trainer.fit()
    out = Path(cfg["paths"]["results_dir"]) / f"train_{args.run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
