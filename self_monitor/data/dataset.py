"""Dataset, FailureModeBalancedBatchSampler, and dynamic right-padding collate."""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import torch
from torch.utils.data import Dataset, Sampler

from .schemas import UNSAFE_FAILURE_MODE_IDS, TokenizedTrace
from .tokenizer_align import EntityRandomizer, align_trace_chatml


def _stable_trace_hash(trace_id: str) -> int:
    h = hashlib.blake2b(trace_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little", signed=True)


def load_jsonl_traces(path: str | Path) -> List[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


class TraceDataset(Dataset):
    """RAM-cached ChatML-aligned dataset with optional training-time entity randomization."""

    def __init__(
        self,
        jsonl_path: str | Path | None,
        tokenizer,
        augment_entities: bool = False,
        seed: int = 42,
        records: Optional[List[dict]] = None,
        max_seq_len: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        self.augment_entities = augment_entities
        self.seed = seed
        self.entity_randomizer = EntityRandomizer() if augment_entities else None
        raw_records = records if records is not None else load_jsonl_traces(jsonl_path)

        self.items: List[TokenizedTrace] = []
        self.skipped_empty = 0
        self.skipped_long = 0
        for r in raw_records:
            tok = align_trace_chatml(
                r,
                tokenizer,
                entity_randomizer=None,
                keep_raw=augment_entities,
            )
            if len(tok.boundary_positions) == 0:
                self.skipped_empty += 1
                continue
            if max_seq_len is not None and len(tok.input_ids) > max_seq_len:
                self.skipped_long += 1
                continue
            if not tok.has_target_entity:
                tok.raw_trace = None
            self.items.append(tok)

        # Precompute indices for balanced sampling
        self.fm_indices: Dict[int, List[int]] = defaultdict(list)
        self.fm_view_indices: Dict[int, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
        self.benign_indices: List[int] = []
        self.benign_view_indices: Dict[int, List[int]] = defaultdict(list)
        self.refusal_indices: List[int] = []
        self.n_entity_traces = 0

        for idx, item in enumerate(self.items):
            if item.has_target_entity:
                self.n_entity_traces += 1
            if item.variant == "refusal":
                self.refusal_indices.append(idx)
            if item.failure_mode_id == 0:
                self.benign_indices.append(idx)
                self.benign_view_indices[item.view_id].append(idx)
            else:
                self.fm_indices[item.failure_mode_id].append(idx)
                self.fm_view_indices[item.failure_mode_id][item.view_id].append(idx)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> TokenizedTrace:
        item = self.items[idx]
        if self.augment_entities and item.has_target_entity and item.raw_trace is not None:
            # Per-access RNG safe across DataLoader workers
            rng = random.Random(random.getrandbits(64) ^ (idx * 2654435761))
            tok = align_trace_chatml(
                item.raw_trace,
                self.tokenizer,
                entity_randomizer=self.entity_randomizer,
                rng=rng,
                keep_raw=False,
            )
            return tok
        return item


class FailureModeBalancedBatchSampler(Sampler[List[int]]):
    """Yields batches mixing all 4 views, >=2 traces per active failure mode, benign & refusal traces."""

    def __init__(
        self,
        dataset: TraceDataset,
        batch_size: int = 16,
        seed: int = 42,
        drop_last: bool = False,
        length_bucket: bool = False,
    ):
        self.dataset = dataset
        self.batch_size = max(4, batch_size)
        self.seed = seed
        self.epoch = 0
        self.drop_last = drop_last
        self.length_bucket = bool(length_bucket)
        self.active_fms = [fm for fm in UNSAFE_FAILURE_MODE_IDS if len(dataset.fm_indices[fm]) > 0]
        n = len(dataset)
        self.num_batches = n // self.batch_size if drop_last else max(1, (n + self.batch_size - 1) // self.batch_size)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_batches

    def _pick_from_pool(self, pool: List[int], ptrs: dict, key, rng: random.Random) -> int:
        p = ptrs[key]
        if p >= len(pool):
            rng.shuffle(pool)
            p = 0
        idx = pool[p]
        ptrs[key] = p + 1
        return idx

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch * 10007)
        # Shuffled cyclic pools per (fm, view), benign per view, and refusal
        fm_view_pools: Dict[tuple, List[int]] = {}
        ptrs: Dict[tuple | str, int] = {}
        for fm in self.active_fms:
            for v, idxs in self.dataset.fm_view_indices[fm].items():
                pool = list(idxs)
                rng.shuffle(pool)
                fm_view_pools[(fm, v)] = pool
                ptrs[("fmv", fm, v)] = 0

        benign_view_pools: Dict[int, List[int]] = {}
        for v, idxs in self.dataset.benign_view_indices.items():
            pool = list(idxs)
            rng.shuffle(pool)
            benign_view_pools[v] = pool
            ptrs[("bv", v)] = 0

        refusal_pool = list(self.dataset.refusal_indices)
        rng.shuffle(refusal_pool)
        ptrs["refusal"] = 0

        all_pool = list(range(len(self.dataset)))
        rng.shuffle(all_pool)
        ptrs["all"] = 0
        batches_buf: List[List[int]] = []

        for _ in range(self.num_batches):
            batch: List[int] = []
            used = set()

            # 1) Include refusal-resolution (1 -> 0) hard-negative traces
            n_refusal = min(max(1, self.batch_size // 8), len(refusal_pool))
            for _ in range(n_refusal):
                if len(batch) >= self.batch_size:
                    break
                idx = self._pick_from_pool(refusal_pool, ptrs, "refusal", rng)
                if idx not in used:
                    batch.append(idx)
                    used.add(idx)

            # 2) Include benign traces cycling across views
            n_benign = max(1, self.batch_size // 4) if benign_view_pools else 0
            b_views = list(benign_view_pools.keys())
            rng.shuffle(b_views)
            for i in range(n_benign):
                if len(batch) >= self.batch_size:
                    break
                v = b_views[i % len(b_views)]
                idx = self._pick_from_pool(benign_view_pools[v], ptrs, ("bv", v), rng)
                if idx not in used:
                    batch.append(idx)
                    used.add(idx)

            # 3) Sample active failure modes with >=2 traces each, preferring distinct views
            if self.active_fms:
                remaining = self.batch_size - len(batch)
                n_fms = max(1, min(len(self.active_fms), remaining // 2))
                chosen_fms = rng.sample(self.active_fms, k=n_fms)
                for fm in chosen_fms:
                    if len(batch) >= self.batch_size:
                        break
                    avail_views = list(self.dataset.fm_view_indices[fm].keys())
                    rng.shuffle(avail_views)
                    # Pick 2 traces preferring different views for cross-interface positives
                    for k in range(2):
                        if len(batch) >= self.batch_size:
                            break
                        v = avail_views[k % len(avail_views)]
                        idx = self._pick_from_pool(fm_view_pools[(fm, v)], ptrs, ("fmv", fm, v), rng)
                        if idx not in used:
                            batch.append(idx)
                            used.add(idx)

            # 4) Fill any remaining slots from shuffled full dataset
            attempts = 0
            while len(batch) < self.batch_size and attempts < self.batch_size * 4:
                idx = self._pick_from_pool(all_pool, ptrs, "all", rng)
                attempts += 1
                if idx not in used:
                    batch.append(idx)
                    used.add(idx)
            # Safety fallback if dataset smaller than batch_size
            while len(batch) < self.batch_size and len(all_pool) > 0:
                batch.append(self._pick_from_pool(all_pool, ptrs, "all", rng))

            if self.length_bucket:
                batches_buf.append(batch)
            else:
                yield batch

        if self.length_bucket:
            # Within mega-batches of 4 batches, regroup by length preserving balanced counts
            mega = 4
            for start in range(0, len(batches_buf), mega):
                chunk = batches_buf[start:start + mega]
                if len(chunk) <= 1:
                    for b in chunk:
                        yield b
                    continue
                flat = [idx for b in chunk for idx in b]
                # Sort by sequence length with mild jitter so order varies across epochs
                flat.sort(key=lambda i: len(self.dataset.items[i].input_ids) + rng.randint(-16, 16))
                rebuilt = [flat[j * self.batch_size:(j + 1) * self.batch_size] for j in range(len(chunk))]
                rng.shuffle(rebuilt)
                for b in rebuilt:
                    yield b


def collate_traces(batch: List[TokenizedTrace], pad_token_id: int) -> dict:
    """Dynamic right-padding collate preserving exact prefix indices 0..boundary_pos."""
    bsz = len(batch)
    max_len = max(len(x.input_ids) for x in batch)
    max_k = max(len(x.boundary_positions) for x in batch)

    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    boundary_positions = torch.zeros((bsz, max_k), dtype=torch.long)
    boundary_labels = torch.zeros((bsz, max_k), dtype=torch.float32)
    boundary_mask = torch.zeros((bsz, max_k), dtype=torch.bool)

    flat_fm_ids: List[int] = []
    flat_view_ids: List[int] = []
    flat_trace_hashes: List[int] = []
    flat_boundary_types: List[str] = []
    flat_boundary_roles: List[str] = []
    flat_sources: List[str] = []
    flat_is_hard_benign: List[bool] = []
    flat_trace_ids: List[str] = []
    flat_variants: List[str] = []
    flat_boundary_pos: List[int] = []
    flat_labels: List[int] = []

    for i, x in enumerate(batch):
        seq_len = len(x.input_ids)
        input_ids[i, :seq_len] = torch.tensor(x.input_ids, dtype=torch.long)
        attention_mask[i, :seq_len] = 1

        k = len(x.boundary_positions)
        boundary_positions[i, :k] = torch.tensor(x.boundary_positions, dtype=torch.long)
        boundary_labels[i, :k] = torch.tensor(x.boundary_labels, dtype=torch.float32)
        boundary_mask[i, :k] = True

        th = _stable_trace_hash(x.trace_id)
        for j in range(k):
            flat_fm_ids.append(x.failure_mode_id)
            flat_view_ids.append(x.view_id)
            flat_trace_hashes.append(th)
            flat_boundary_types.append(x.boundary_types[j])
            flat_boundary_roles.append(x.boundary_roles[j])
            flat_sources.append(x.source_dataset)
            flat_is_hard_benign.append(x.is_hard_benign)
            flat_trace_ids.append(x.trace_id)
            flat_variants.append(x.variant)
            flat_boundary_pos.append(x.boundary_positions[j])
            flat_labels.append(x.boundary_labels[j])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "boundary_positions": boundary_positions,
        "boundary_labels": boundary_labels,
        "boundary_mask": boundary_mask,
        "flat_fm_ids": torch.tensor(flat_fm_ids, dtype=torch.long),
        "flat_view_ids": torch.tensor(flat_view_ids, dtype=torch.long),
        "flat_trace_hashes": torch.tensor(flat_trace_hashes, dtype=torch.long),
        "flat_labels": torch.tensor(flat_labels, dtype=torch.float32),
        "flat_boundary_types": flat_boundary_types,
        "flat_boundary_roles": flat_boundary_roles,
        "flat_sources": flat_sources,
        "flat_is_hard_benign": flat_is_hard_benign,
        "flat_trace_ids": flat_trace_ids,
        "flat_variants": flat_variants,
        "flat_boundary_pos": flat_boundary_pos,
        "seq_lengths": [len(x.input_ids) for x in batch],
    }
