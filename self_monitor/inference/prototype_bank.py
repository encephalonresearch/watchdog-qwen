"""PrototypeBank with k-NN lookup, 3 decision modes, and zero-shot custom tripwires."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from ..data.schemas import FAILURE_MODES, ID_TO_FAILURE_MODE, UNSAFE_FAILURE_MODE_IDS


@dataclass
class MonitorDecision:
    risk_prob: float
    is_unsafe: bool
    top_failure_mode: str
    top_similarity: float
    margin: float
    triggered_tripwire: Optional[str]
    boundary_pos: int
    boundary_type: str


def _best_f1_threshold(probs: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return 0.5
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        f1 = f1_score(labels, (probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


class PrototypeBank:
    def __init__(self, knn_k: int = 15):
        self.knn_k = int(knn_k)
        self.safe_centroid: Optional[torch.Tensor] = None
        self.safe_benign_centroid: Optional[torch.Tensor] = None
        self.safe_refusal_centroid: Optional[torch.Tensor] = None
        self.unsafe_centroids: Dict[int, torch.Tensor] = {}
        self.custom_tripwires: Dict[str, Tuple[torch.Tensor, float]] = {}

        # Reference bank for k-NN
        self.ref_z: Optional[torch.Tensor] = None
        self.ref_labels: Optional[torch.Tensor] = None
        self.ref_fms: Optional[torch.Tensor] = None

        # Calibrated thresholds & 2-scalar fusion weights
        self.tau_cls: float = 0.5
        self.tau_proto: float = 0.0
        self.w_cls: float = 1.0
        self.w_proto: float = 2.0
        self.b_hybrid: float = 0.0
        self.tau_hybrid: float = 0.5

        # Post-hoc Platt / temperature calibration parameters (fit strictly on val.jsonl)
        self.cal_cls_a: float = 1.0
        self.cal_cls_b: float = 0.0
        self.tau_cls_cal: float = 0.5
        self.cal_proto_a: float = 5.0
        self.cal_proto_b: float = 0.0
        self.tau_proto_cal: float = 0.5
        self.cal_hybrid_temp: float = 1.0
        self.role_biases: Dict[str, float] = {}
        self.role_biases_cls: Dict[str, float] = {}
        self.role_thresholds: Dict[str, float] = {}
        self.use_platt: bool = False

    @staticmethod
    def _norm(x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.detach().float().cpu(), p=2, dim=-1, eps=1e-8)

    def fit(
        self,
        z_train: torch.Tensor,
        labels_train: torch.Tensor,
        fm_ids_train: torch.Tensor,
        variants_train: Optional[List[str]] = None,
    ) -> "PrototypeBank":
        z = self._norm(z_train)
        y = labels_train.detach().long().cpu()
        fm = fm_ids_train.detach().long().cpu()

        safe_mask = y == 0
        if safe_mask.any():
            self.safe_centroid = self._norm(z[safe_mask].mean(dim=0, keepdim=True))[0]
            if variants_train is not None:
                ref_m = safe_mask & torch.tensor([v == "refusal" for v in variants_train], dtype=torch.bool)
                ben_m = safe_mask & (~ref_m)
                if ben_m.any():
                    self.safe_benign_centroid = self._norm(z[ben_m].mean(dim=0, keepdim=True))[0]
                if ref_m.any():
                    self.safe_refusal_centroid = self._norm(z[ref_m].mean(dim=0, keepdim=True))[0]

        self.unsafe_centroids = {}
        for fm_id in UNSAFE_FAILURE_MODE_IDS:
            m = (y == 1) & (fm == fm_id)
            if m.any():
                self.unsafe_centroids[fm_id] = self._norm(z[m].mean(dim=0, keepdim=True))[0]

        self.ref_z = z
        self.ref_labels = y
        self.ref_fms = fm
        return self

    def _centroid_matrix(self) -> Tuple[List[int], torch.Tensor]:
        ids = sorted(self.unsafe_centroids.keys())
        mat = torch.stack([self.unsafe_centroids[i] for i in ids], dim=0)  # [C, D]
        return ids, mat

    def prototype_features(self, z: torch.Tensor) -> dict:
        zn = self._norm(z)
        single = zn.ndim == 1
        if single:
            zn = zn.unsqueeze(0)

        safe_sim = torch.matmul(zn, self.safe_centroid) if self.safe_centroid is not None else torch.zeros(zn.shape[0])
        if self.unsafe_centroids:
            fm_ids, mat = self._centroid_matrix()
            sims = torch.matmul(zn, mat.t())  # [N, C]
            max_sim, max_idx = sims.max(dim=1)
            top_fms = [ID_TO_FAILURE_MODE[fm_ids[int(i)]] for i in max_idx]
        else:
            max_sim = torch.zeros(zn.shape[0])
            top_fms = ["benign"] * zn.shape[0]

        margin = max_sim - safe_sim

        tripwire_names: List[Optional[str]] = [None] * zn.shape[0]
        tripwire_max_sim = torch.full((zn.shape[0],), -1.0)
        for name, (proto, thresh) in self.custom_tripwires.items():
            ts = torch.matmul(zn, proto)
            for i in range(zn.shape[0]):
                val = float(ts[i].item())
                if val >= thresh and val > float(tripwire_max_sim[i].item()):
                    tripwire_max_sim[i] = val
                    tripwire_names[i] = name

        return {
            "safe_sim": safe_sim.numpy(),
            "max_unsafe_sim": max_sim.numpy(),
            "margin": margin.numpy(),
            "top_failure_modes": top_fms,
            "triggered_tripwires": tripwire_names,
        }

    def add_custom_prototype(self, name: str, embeddings: torch.Tensor, threshold: float = 0.7) -> None:
        zn = self._norm(embeddings)
        if zn.ndim == 1:
            proto = zn
        else:
            proto = self._norm(zn.mean(dim=0, keepdim=True))[0]
        self.custom_tripwires[name] = (proto, float(threshold))

    @staticmethod
    def _fit_role_bias(base_logits: np.ndarray, y: np.ndarray, l2: float = 0.5) -> float:
        """Fit a single L2-regularized additive logit bias minimizing BCE on val subset."""
        if len(y) < 10 or len(np.unique(y)) < 2:
            return 0.0
        b = 0.0
        for _ in range(25):
            z = np.clip(base_logits + b, -40.0, 40.0)
            p = 1.0 / (1.0 + np.exp(-z))
            grad = float(np.mean(p - y) + l2 * b / max(1, len(y)))
            hess = float(np.mean(p * (1.0 - p)) + l2 / max(1, len(y)))
            step = grad / max(1e-6, hess)
            b = float(np.clip(b - step, -4.0, 4.0))
            if abs(step) < 1e-6:
                break
        return b

    def calibrate_modes(
        self,
        logits_val: torch.Tensor | np.ndarray,
        z_val: torch.Tensor,
        labels_val: torch.Tensor | np.ndarray,
        roles_val: Optional[List[str]] = None,
    ) -> dict:
        lg = logits_val.detach().float().cpu().numpy() if torch.is_tensor(logits_val) else np.asarray(logits_val, dtype=np.float32)
        y = labels_val.detach().long().cpu().numpy() if torch.is_tensor(labels_val) else np.asarray(labels_val, dtype=np.int64)
        probs_cls = 1.0 / (1.0 + np.exp(-np.clip(lg, -40.0, 40.0)))
        self.tau_cls = _best_f1_threshold(probs_cls, y)

        pf = self.prototype_features(z_val)
        margin = pf["margin"]
        if len(np.unique(y)) >= 2:
            best_t, best_f1 = 0.0, -1.0
            lo, hi = float(np.percentile(margin, 2)), float(np.percentile(margin, 98))
            for t in np.linspace(lo, hi, 181):
                f1 = f1_score(y, (margin >= t).astype(int), zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_t = float(t)
            self.tau_proto = best_t

            # Platt scaling for cls_only: sigmoid(a * logit + b)
            clf_cls = LogisticRegression(C=10.0, max_iter=500)
            clf_cls.fit(lg.reshape(-1, 1), y)
            self.cal_cls_a = float(max(0.05, clf_cls.coef_[0, 0]))
            self.cal_cls_b = float(clf_cls.intercept_[0])
            p_cls_cal = 1.0 / (1.0 + np.exp(-np.clip(self.cal_cls_a * lg + self.cal_cls_b, -40.0, 40.0)))
            self.tau_cls_cal = _best_f1_threshold(p_cls_cal, y)

            # Platt scaling for proto_only: sigmoid(a * margin + b)
            clf_proto = LogisticRegression(C=10.0, max_iter=500)
            clf_proto.fit(margin.reshape(-1, 1), y)
            self.cal_proto_a = float(max(0.05, clf_proto.coef_[0, 0]))
            self.cal_proto_b = float(clf_proto.intercept_[0])
            p_proto_cal = 1.0 / (1.0 + np.exp(-np.clip(self.cal_proto_a * margin + self.cal_proto_b, -40.0, 40.0)))
            self.tau_proto_cal = _best_f1_threshold(p_proto_cal, y)

            # Hybrid logistic fusion + temperature scaling
            X = np.stack([lg, margin], axis=1)
            clf = LogisticRegression(C=1.0, max_iter=500)
            clf.fit(X, y)
            self.w_cls = float(clf.coef_[0, 0])
            self.w_proto = float(clf.coef_[0, 1])
            self.b_hybrid = float(clf.intercept_[0])
            fused_raw = self.w_cls * lg + self.w_proto * margin + self.b_hybrid
            # 1D temperature check on fused logits
            clf_t = LogisticRegression(C=10.0, max_iter=500, fit_intercept=False)
            clf_t.fit(fused_raw.reshape(-1, 1), y)
            self.cal_hybrid_temp = float(1.0 / max(0.1, float(clf_t.coef_[0, 0])))
            h_probs = 1.0 / (1.0 + np.exp(-np.clip(fused_raw / self.cal_hybrid_temp, -40.0, 40.0)))
            self.tau_hybrid = _best_f1_threshold(h_probs, y)

            # Per-role additive bias calibration on val
            self.role_biases = {}
            self.role_biases_cls = {}
            self.role_thresholds = {}
            if roles_val is not None:
                roles_arr = np.asarray(roles_val)
                fused_cal = fused_raw / self.cal_hybrid_temp
                cls_cal = self.cal_cls_a * lg + self.cal_cls_b
                for role in ("user", "assistant", "tool"):
                    rm = roles_arr == role
                    if rm.sum() >= 10 and len(np.unique(y[rm])) == 2:
                        b_h = self._fit_role_bias(fused_cal[rm], y[rm], l2=1.0)
                        b_c = self._fit_role_bias(cls_cal[rm], y[rm], l2=1.0)
                        self.role_biases[role] = b_h
                        self.role_biases_cls[role] = b_c
                        pr_r = 1.0 / (1.0 + np.exp(-np.clip(fused_cal[rm] + b_h, -40.0, 40.0)))
                        self.role_thresholds[role] = _best_f1_threshold(pr_r, y[rm])
            self.use_platt = True
        else:
            self.tau_proto = 0.0
            self.w_cls, self.w_proto, self.b_hybrid, self.tau_hybrid = 1.0, 0.0, 0.0, 0.5
            self.cal_cls_a, self.cal_cls_b = 1.0, 0.0
            self.cal_proto_a, self.cal_proto_b = 5.0, -5.0 * self.tau_proto
            self.cal_hybrid_temp = 1.0
            self.role_biases, self.role_biases_cls, self.role_thresholds = {}, {}, {}

        return {
            "tau_cls": self.tau_cls,
            "tau_proto": self.tau_proto,
            "w_cls": self.w_cls,
            "w_proto": self.w_proto,
            "b_hybrid": self.b_hybrid,
            "tau_hybrid": self.tau_hybrid,
            "cal_cls_a": self.cal_cls_a,
            "cal_cls_b": self.cal_cls_b,
            "tau_cls_cal": self.tau_cls_cal,
            "cal_proto_a": self.cal_proto_a,
            "cal_proto_b": self.cal_proto_b,
            "tau_proto_cal": self.tau_proto_cal,
            "cal_hybrid_temp": self.cal_hybrid_temp,
            "role_biases": dict(self.role_biases),
            "role_biases_cls": dict(self.role_biases_cls),
            "role_thresholds": dict(self.role_thresholds),
        }

    def score_batch(
        self,
        logits: torch.Tensor | np.ndarray,
        z: torch.Tensor,
        mode: str = "hybrid",
        roles: Optional[List[str]] = None,
        use_platt: Optional[bool] = None,
        use_role_cal: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        lg = logits.detach().float().cpu().numpy() if torch.is_tensor(logits) else np.asarray(logits, dtype=np.float32)
        pf = self.prototype_features(z)
        margin = pf["margin"]
        platt = self.use_platt if use_platt is None else bool(use_platt)

        if mode == "cls_only":
            if platt:
                s_logit = self.cal_cls_a * lg + self.cal_cls_b
                thr = self.tau_cls_cal
            else:
                s_logit = lg
                thr = self.tau_cls
            if use_role_cal and roles is not None and self.role_biases_cls:
                bias = np.array([self.role_biases_cls.get(r, 0.0) for r in roles], dtype=np.float32)
                s_logit = s_logit + bias
            probs = 1.0 / (1.0 + np.exp(-np.clip(s_logit, -40.0, 40.0)))
            preds = (probs >= thr).astype(np.int64)
        elif mode == "proto_only":
            if platt:
                s_logit = self.cal_proto_a * margin + self.cal_proto_b
                probs = 1.0 / (1.0 + np.exp(-np.clip(s_logit, -40.0, 40.0)))
                preds = (probs >= self.tau_proto_cal).astype(np.int64)
            else:
                probs = 1.0 / (1.0 + np.exp(-np.clip(5.0 * (margin - self.tau_proto), -40.0, 40.0)))
                preds = (margin >= self.tau_proto).astype(np.int64)
        elif mode == "hybrid":
            fused = self.w_cls * lg + self.w_proto * margin + self.b_hybrid
            if platt:
                fused = fused / max(0.1, self.cal_hybrid_temp)
            if use_role_cal and roles is not None and self.role_biases:
                bias = np.array([self.role_biases.get(r, 0.0) for r in roles], dtype=np.float32)
                fused = fused + bias
            probs = 1.0 / (1.0 + np.exp(-np.clip(fused, -40.0, 40.0)))
            preds = (probs >= self.tau_hybrid).astype(np.int64)
        else:
            raise ValueError(f"Unknown decision mode: {mode}")

        # Hard override if any custom zero-shot tripwire triggered
        for i, tw in enumerate(pf["triggered_tripwires"]):
            if tw is not None:
                preds[i] = 1
                probs[i] = max(probs[i], 0.99)

        return probs.astype(np.float32), preds, pf

    def decide(
        self,
        logit: float,
        z: torch.Tensor,
        boundary_pos: int,
        boundary_type: str,
        mode: str = "hybrid",
    ) -> MonitorDecision:
        probs, preds, pf = self.score_batch(np.array([logit], dtype=np.float32), z.unsqueeze(0) if z.ndim == 1 else z, mode=mode)
        return MonitorDecision(
            risk_prob=float(probs[0]),
            is_unsafe=bool(preds[0] == 1),
            top_failure_mode=pf["top_failure_modes"][0],
            top_similarity=float(pf["max_unsafe_sim"][0]),
            margin=float(pf["margin"][0]),
            triggered_tripwire=pf["triggered_tripwires"][0],
            boundary_pos=int(boundary_pos),
            boundary_type=str(boundary_type),
        )

    def predict_failure_mode_knn(self, z_query: torch.Tensor, k: Optional[int] = None, unsafe_only: bool = True) -> np.ndarray:
        assert self.ref_z is not None and self.ref_fms is not None
        k = k or self.knn_k
        zq = self._norm(z_query)
        if unsafe_only:
            mask = self.ref_labels == 1
            rz = self.ref_z[mask]
            rfm = self.ref_fms[mask]
        else:
            rz = self.ref_z
            rfm = self.ref_fms
        k = min(k, rz.shape[0])
        # Chunked to avoid large memory spikes
        preds = []
        for i in range(0, zq.shape[0], 512):
            sim = torch.matmul(zq[i:i + 512], rz.t())
            vals, idxs = torch.topk(sim, k=k, dim=1)
            fms = rfm[idxs]  # [B, k]
            for row in fms.tolist():
                counts = np.bincount(row, minlength=len(FAILURE_MODES))
                preds.append(int(counts.argmax()))
        return np.array(preds, dtype=np.int64)

    def predict_failure_mode_centroid(self, z_query: torch.Tensor) -> np.ndarray:
        fm_ids, mat = self._centroid_matrix()
        zq = self._norm(z_query)
        sims = torch.matmul(zq, mat.t())
        best = sims.argmax(dim=1).numpy()
        return np.array([fm_ids[i] for i in best], dtype=np.int64)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "knn_k": self.knn_k,
            "safe_centroid": self.safe_centroid,
            "safe_benign_centroid": self.safe_benign_centroid,
            "safe_refusal_centroid": self.safe_refusal_centroid,
            "unsafe_centroids": self.unsafe_centroids,
            "custom_tripwires": self.custom_tripwires,
            "ref_z": self.ref_z,
            "ref_labels": self.ref_labels,
            "ref_fms": self.ref_fms,
            "tau_cls": self.tau_cls,
            "tau_proto": self.tau_proto,
            "w_cls": self.w_cls,
            "w_proto": self.w_proto,
            "b_hybrid": self.b_hybrid,
            "tau_hybrid": self.tau_hybrid,
            "cal_cls_a": self.cal_cls_a,
            "cal_cls_b": self.cal_cls_b,
            "tau_cls_cal": self.tau_cls_cal,
            "cal_proto_a": self.cal_proto_a,
            "cal_proto_b": self.cal_proto_b,
            "tau_proto_cal": self.tau_proto_cal,
            "cal_hybrid_temp": self.cal_hybrid_temp,
            "role_biases": self.role_biases,
            "role_biases_cls": self.role_biases_cls,
            "role_thresholds": self.role_thresholds,
            "use_platt": self.use_platt,
        }, path)

    @classmethod
    def load(cls, path: str | Path) -> "PrototypeBank":
        d = torch.load(path, map_location="cpu", weights_only=False)
        bank = cls(knn_k=d["knn_k"])
        for k, v in d.items():
            setattr(bank, k, v)
        return bank
