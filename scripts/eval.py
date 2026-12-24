"""Standalone CLI entrypoint for evaluating a saved Approach B side checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from self_monitor.data.dataset import TraceDataset, collate_traces
from self_monitor.eval.metrics import compute_full_metrics
from self_monitor.models.backbone_wrapper import BackboneWithParallelMonitor
from self_monitor.models.side_backbone import ParallelSelfMonitor
from self_monitor.training.trainer import extract_outputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="/content/self_monitor/configs/approach_b_qwen25_3b.yaml")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="test_id.jsonl")
    p.add_argument("--out", default="")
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
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    monitor.load_state_dict(ckpt["monitor_state_dict"])
    wrapper = BackboneWithParallelMonitor(base, monitor, use_amp=True, amp_dtype=amp_dtype)

    ds = TraceDataset(Path(cfg["paths"]["data_dir"]) / args.split, tok, augment_entities=False)
    loader = DataLoader(ds, batch_size=cfg["training"]["micro_batch_size"], shuffle=False, collate_fn=lambda b: collate_traces(b, tok.pad_token_id))
    out = extract_outputs(wrapper, loader, device, desc=f"Eval {args.split}")
    metrics = compute_full_metrics(out["meta"], out["probs"].numpy(), out["labels"].numpy(), threshold=0.5, z_embs=out["z"])
    if args.out:
        Path(args.out).write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics["overall"], indent=2))


if __name__ == "__main__":
    main()
