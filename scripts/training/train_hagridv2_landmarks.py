#!/usr/bin/env python3
"""Train a compact 4-layer ResMLP on official HaGRIDv2 21-point MediaPipe hand landmarks (33 classes + no_gesture)
and export a lightweight CPU-optimized ONNX model (~300 KB, < 0.3 ms/hand).

Usage (zero pollution of project .venv via uv):
    uv run --with torch --with onnx python scripts/training/train_hagridv2_landmarks.py \
        --annotations-zip "<path-to-annotations.zip>" \
        --output models/hagridv2_landmarks.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from meme_filter.hand_gesture_ml import (  # noqa: E402
    FEATURE_DIM,
    HAGRID_CLASS_TO_IDX,
    HAGRID_CLASSES,
    NUM_CLASSES,
    extract_landmark_features_batch,
)


def load_split_from_zip(
    zip_path: Path,
    split: str,
    max_per_class: int | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Load raw (N, 21, 2) normalized landmarks & integer class labels for one HaGRIDv2 split."""
    rng = np.random.default_rng(seed)
    per_cls_coords: dict[int, list[list[list[float]]]] = {i: [] for i in range(NUM_CLASSES)}

    prefix = f"annotations/{split}/"
    with zipfile.ZipFile(zip_path, "r") as zf:
        files = sorted(
            n for n in zf.namelist()
            if n.startswith(prefix) and n.endswith(".json") and ".ipynb_checkpoints" not in n
        )
        for fn in files:
            data = json.loads(zf.read(fn))
            for item in data.values():
                labels = item.get("labels") or []
                lms_list = item.get("hand_landmarks") or []
                for lb, lms in zip(labels, lms_list):
                    cid = HAGRID_CLASS_TO_IDX.get(lb)
                    if cid is None or not lms or len(lms) != 21:
                        continue
                    per_cls_coords[cid].append(lms)

    all_xy: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    for cid in range(NUM_CLASSES):
        rows = per_cls_coords[cid]
        if not rows:
            continue
        arr = np.asarray(rows, dtype=np.float32)
        if max_per_class is not None and len(arr) > max_per_class:
            # Allow slightly more no_gesture samples (1.6x) to suppress background false positives
            cap = int(max_per_class * 1.6) if HAGRID_CLASSES[cid] == "no_gesture" else max_per_class
            if len(arr) > cap:
                idx = rng.choice(len(arr), size=cap, replace=False)
                arr = arr[idx]
        all_xy.append(arr)
        all_y.append(np.full(len(arr), cid, dtype=np.int64))

    xy = np.concatenate(all_xy, axis=0)
    y = np.concatenate(all_y, axis=0)
    perm = rng.permutation(len(y))
    return xy[perm], y[perm]


def augment_coords_batch(xy: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Apply realistic webcam/phone landmark augmentations on raw (B, 21, 2) coords:
    - Random horizontal mirror (50% left <-> right invariance)
    - Random in-plane rotation (±18 deg around wrist)
    - Random aspect ratio scaling (covers portrait 9:16, 3:4, square 1:1, landscape 4:3 & 16:9!)
    - Mild landmark jitter (MediaPipe tracking noise)
    """
    b = xy.shape[0]
    out = xy.copy()

    # 1. Convert typical HaGRIDv2 portrait-skewed normalized coords (~1.25 median w/h) toward isotropic ~1.0,
    #    then sample broad aspect-ratio stretch so live isotropic (W/H * x) AND any camera ratio match!
    #    Base 0.82 brings median 3:4 portrait (knuckle_dx/mid_dy ~0.88) -> ~0.72 isotropic; stretch [0.55, 1.70] covers 9:16..16:9.
    aspect = np.exp(rng.uniform(np.log(0.55), np.log(1.70), size=b)).astype(np.float32) * np.float32(0.82)

    # Translate to wrist for clean rotation/mirror
    rel = out - out[:, 0:1, :]
    rel[:, :, 0] *= aspect.reshape(b, 1)

    # 2. 50% horizontal mirror (left <-> right hand invariance)
    flip = rng.random(b) < 0.5
    rel[flip, :, 0] *= -1.0

    # 3. In-plane rotation ±18 deg
    angles = rng.uniform(-0.314, 0.314, size=b).astype(np.float32)
    ca = np.cos(angles).reshape(b, 1)
    sa = np.sin(angles).reshape(b, 1)
    rx = rel[:, :, 0] * ca - rel[:, :, 1] * sa
    ry = rel[:, :, 0] * sa + rel[:, :, 1] * ca
    rel[:, :, 0] = rx
    rel[:, :, 1] = ry

    # 4. Mild landmark jitter proportional to palm size
    palm_s = np.maximum(np.linalg.norm(rel[:, 9, :], axis=-1), 1e-4).reshape(b, 1, 1)
    rel += rng.normal(0.0, 0.015, size=rel.shape).astype(np.float32) * palm_s

    # Pass aspect_ratios=1.0 because aspect was already applied above
    return rel, np.ones(b, dtype=np.float32)


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.12):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln1(self.fc1(x)))
        h = self.drop(h)
        h = self.ln2(self.fc2(h))
        return F.gelu(x + h)


class HaGridResMLP(nn.Module):
    """Compact 4-layer ResMLP (~84K params, ~335 KB FP32 ONNX) with embedded Softmax output."""

    def __init__(self, in_dim: int = FEATURE_DIM, hidden_dim: int = 128, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.in_ln = nn.LayerNorm(hidden_dim)
        self.block1 = ResBlock(hidden_dim, dropout=0.12)
        self.block2 = ResBlock(hidden_dim, dropout=0.12)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.in_ln(self.in_proj(x)))
        h = self.block1(h)
        h = self.block2(h)
        return self.head(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward_logits(x), dim=-1)


@torch.no_grad()
def evaluate(model: HaGridResMLP, feats: np.ndarray, labels: np.ndarray, batch_size: int = 4096) -> tuple[float, float, dict[str, float]]:
    model.eval()
    preds_all: list[np.ndarray] = []
    for i in range(0, len(labels), batch_size):
        xb = torch.from_numpy(feats[i : i + batch_size])
        pb = model.forward_logits(xb).argmax(dim=-1).numpy()
        preds_all.append(pb)
    preds = np.concatenate(preds_all, axis=0)
    acc = float((preds == labels).mean())

    f1s: list[float] = []
    per_cls_f1: dict[str, float] = {}
    for c in range(NUM_CLASSES):
        tp = int(((preds == c) & (labels == c)).sum())
        fp = int(((preds == c) & (labels != c)).sum())
        fn = int(((preds != c) & (labels == c)).sum())
        f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
        f1s.append(f1)
        per_cls_f1[HAGRID_CLASSES[c]] = f1
    return acc, float(np.mean(f1s)), per_cls_f1


def main() -> int:
    ap = argparse.ArgumentParser(description="Train HaGRIDv2 34-class Landmark ResMLP and export to ONNX")
    ap.add_argument("--annotations-zip", type=Path, required=True, help="Path to HaGRIDv2 annotations.zip")
    ap.add_argument("--output", type=Path, default=BASE_DIR / "models" / "hagridv2_landmarks.onnx")
    ap.add_argument("--hidden-dim", type=int, default=128, help="ResMLP hidden width (default: 128 -> ~335 KB ONNX)")
    ap.add_argument("--max-per-class", type=int, default=16000, help="Max training hands per class (default: 16000 -> ~560K total)")
    ap.add_argument("--epochs", type=int, default=20, help="Training epochs (default: 20)")
    ap.add_argument("--batch-size", type=int, default=1024, help="Batch size (default: 1024)")
    ap.add_argument("--lr", type=float, default=2.5e-3, help="Peak learning rate")
    ap.add_argument("--threads", type=int, default=16, help="CPU threads for PyTorch")
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    t0 = time.perf_counter()
    print(f"[1/4] Loading HaGRIDv2 train/val/test 21-point landmarks from {args.annotations_zip} ...")
    train_xy, train_y = load_split_from_zip(args.annotations_zip, "train", max_per_class=args.max_per_class, seed=42)
    val_xy, val_y = load_split_from_zip(args.annotations_zip, "val", max_per_class=None, seed=43)
    test_xy, test_y = load_split_from_zip(args.annotations_zip, "test", max_per_class=None, seed=44)
    print(f"      Loaded in {time.perf_counter() - t0:.1f}s | train={len(train_y):,} | val={len(val_y):,} | test={len(test_y):,}")

    # Precompute validation & test features (base portrait correction 0.80 -> near isotropic 1.0)
    val_feats = extract_landmark_features_batch(val_xy, aspect_ratios=0.80)
    test_feats = extract_landmark_features_batch(test_xy, aspect_ratios=0.80)
    # Also test robustness under simulated 16:9 desktop webcam aspect distortion (1.0 & 1.35)
    val_feats_iso = extract_landmark_features_batch(val_xy, aspect_ratios=1.0)

    # Mild inverse-sqrt class weighting so no_gesture (1.6x) stays crisp without suppressing gestures
    counts = np.bincount(train_y, minlength=NUM_CLASSES).astype(np.float32)
    cls_weights = np.sqrt(counts.mean() / np.maximum(counts, 1.0))
    cls_weights = torch.from_numpy(cls_weights)

    model = HaGridResMLP(in_dim=FEATURE_DIM, hidden_dim=args.hidden_dim, num_classes=NUM_CLASSES)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[2/4] Model: HaGridResMLP(in={FEATURE_DIM}, hidden={args.hidden_dim}, out={NUM_CLASSES}) | params={n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-4)
    criterion = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.04)

    best_f1 = -1.0
    best_state = None
    n_train = len(train_y)

    for epoch in range(1, args.epochs + 1):
        te = time.perf_counter()
        model.train()
        perm = rng.permutation(n_train)
        running_loss = 0.0
        steps = 0

        for i in range(0, n_train, args.batch_size):
            idx = perm[i : i + args.batch_size]
            aug_rel, ones_ar = augment_coords_batch(train_xy[idx], rng)
            xb = torch.from_numpy(extract_landmark_features_batch(aug_rel, aspect_ratios=ones_ar))
            yb = torch.from_numpy(train_y[idx])

            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_logits(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        val_acc, val_f1, _ = evaluate(model, val_feats, val_y)
        iso_acc, iso_f1, _ = evaluate(model, val_feats_iso, val_y)
        dt = time.perf_counter() - te
        print(
            f"      Epoch {epoch:02d}/{args.epochs} ({dt:4.1f}s) | "
            f"loss={running_loss / max(steps, 1):.4f} | "
            f"val_acc={val_acc:.4f} val_F1={val_f1:.4f} | raw_ar_F1={iso_f1:.4f}",
            flush=True,
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    print("\n[3/4] Final Evaluation on Official HaGRIDv2 Test Set:")
    test_acc, test_f1, per_cls = evaluate(model, test_feats, test_y)
    print(f"      TEST Accuracy = {test_acc:.4f} | TEST Macro-F1 = {test_f1:.4f}")
    key_classes = [
        "middle_finger", "ok", "point", "one", "mute", "like", "dislike",
        "peace", "peace_inverted", "two_up", "fist", "palm", "stop", "holy", "rock", "no_gesture",
    ]
    print("      Key Meme Classes Test F1:")
    for cname in key_classes:
        print(f"        {cname:16s}: {per_cls[cname]:.4f}")

    # Export clean single-file ONNX (opset 17, embedded weights, dynamic batch axis)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, FEATURE_DIM), dtype=torch.float32)
    print(f"\n[4/4] Exporting ONNX -> {args.output} ...")
    torch.onnx.export(
        model,
        dummy,
        str(args.output),
        input_names=["features"],
        output_names=["probs"],
        dynamic_axes={"features": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    size_kb = args.output.stat().st_size / 1024.0
    print(f"      Exported {args.output} ({size_kb:.1f} KB)")

    # Quick ONNXRuntime parity + latency verification
    import onnxruntime as ort

    sess = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    sample_x = test_feats[:8]
    with torch.no_grad():
        pt_out = model(torch.from_numpy(sample_x)).numpy()
    ort_out = sess.run(["probs"], {"features": sample_x})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    single_x = test_feats[:1]
    for _ in range(50):
        sess.run(["probs"], {"features": single_x})
    t_b = time.perf_counter()
    iters = 2000
    for _ in range(iters):
        sess.run(["probs"], {"features": single_x})
    ms_per_hand = (time.perf_counter() - t_b) * 1000.0 / iters
    print(f"      ONNX parity max_diff={max_diff:.2e} | CPU latency={ms_per_hand:.3f} ms/hand (target < 1.0 ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
