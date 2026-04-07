"""Ablation/benchmark runner for MIKT variants.

This file is intentionally standalone and does NOT modify existing training code.

Goal
----
Help you answer: “Does the HGNN + contrastive-learning modification improve training
outcome (AUC) faster, even if per-epoch compute is heavier?”

What it does
------------
- Runs controlled experiments with the same dataset/splits/hyperparams.
- Measures wall-clock time per epoch and best AUC so far.
- Supports comparing:
  1) Current model.py (HGNN + contrast)  -> import from model
  2) Original model file (model-original.py) -> import dynamically

Notes
-----
- This script assumes both model files expose a class named `MIKT` with the same
  constructor signature: (skill_max, pro_max, d, p).
- It uses the existing run_epoch() function.
- It uses BCEWithLogitsLoss and sigmoid metrics (run.py already does that).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import time
import sys
from dataclasses import dataclass
from typing import Dict, Tuple, Type, Any

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import glo
from run import run_epoch


@dataclass
class Paths:
    ques_skill_path: str
    train_path: str
    test_path: str
    train_skill_path: str
    test_skill_path: str


def _load_mikt_class_from_file(file_path: str) -> Type[torch.nn.Module]:
    """Load a python module from a file path and return its MIKT class."""
    module_name = os.path.splitext(os.path.basename(file_path))[0].replace('-', '_')
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create import spec for: {file_path}")
    mod = importlib.util.module_from_spec(spec)
    # Important when the module defines @dataclass types: dataclasses looks up
    # sys.modules[cls.__module__] during decoration.
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)

    if not hasattr(mod, "MIKT"):
        raise AttributeError(f"{file_path} does not define class `MIKT`")
    return getattr(mod, "MIKT")


def _build_pro2skill(ques_skill_path: str, device: torch.device) -> Tuple[int, int, torch.Tensor]:
    df = pd.read_csv(ques_skill_path)
    pro_ids = df.values[:, 0]
    skill_ids = df.values[:, 1]

    pro_max = 1 + int(pro_ids.max())
    skill_max = 1 + int(skill_ids.max())

    pro2skill = torch.zeros((pro_max, skill_max), device=device)
    # vectorized assignment
    pro2skill[torch.as_tensor(pro_ids, device=device, dtype=torch.long),
             torch.as_tensor(skill_ids, device=device, dtype=torch.long)] = 1

    return pro_max, skill_max, pro2skill


def _seed_everything(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _ensure_qq_graph(dataset: str, train_question_path: str, qq_graph_path: str | None = None) -> str | None:
    """Ensure Q-Q TopK graph exists; build it if missing (best-effort).

    Returns the path that should be used (may be None if build failed and no file exists).

    Behavior:
      - If qq_graph_path is provided, we use it and build into that location if missing.
      - Otherwise default path is data/<dataset>/pro_qq_topk.pt.
      - Supports all datasets in this repo (assist09/assist12/assist15/ednet).
    """

    out_path = qq_graph_path or os.path.join('data', dataset, 'pro_qq_topk.pt')
    if os.path.exists(out_path):
        return out_path

    try:
        from build_qq_graph import build_qq_topk

        print(f"[prep] QQ graph not found, building: {out_path} (from {train_question_path}) ...")
        topk_idx, topk_w = build_qq_topk(train_question_path, window_size=3, topk=32, min_count=2)
        payload = {
            'topk_idx': topk_idx,
            'topk_w': topk_w,
            'window_size': 3,
            'topk': 32,
            'min_count': 2,
        }
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        torch.save(payload, out_path)
        print(f"[prep] saved {out_path}")
        return out_path
    except Exception as e:
        print(f"[prep] WARNING: failed to build Q-Q graph automatically: {e}")
        return out_path if os.path.exists(out_path) else None


def run_benchmark(
    model_name: str,
    MIKTClass: Type[torch.nn.Module],
    paths: Paths,
    device: torch.device,
    d: int = 64,
    state_d: int = 64,
    p: float = 0.4,
    lr: float = 0.002,
    weight_decay: float = 1e-5,
    epochs: int = 15,
    batch_size: int = 200,
    min_seq: int = 3,
    max_seq: int = 200,
    grad_clip: float = 15.0,
    seed: int = 0,
    warmup_epochs: int = 5,
    # Optional: configure contrastive hyperparams via glo for models that read them.
    contrast_weight: float | None = None,
    contrast_sample_cap: int | None = None,
    contrast_temp: float | None = None,
    # NEW: KGCL/CL4KT augmentations
    edge_drop_prob: float | None = None,
    seq_mask_prob: float | None = None,
    embed_noise_std: float | None = None,
    contrast_mode: str | None = None,
    # Optional QQ injection
    qq_gamma: float | None = None,
    qq_graph_path: str | None = None,
    # NEW: QQ injection mode
    qq_inject_mode: str = 'attn_only',
    # Early stopping
    early_stop_patience: int | None = None,
    early_stop_min_delta: float = 0.0,
    early_stop_burn_in: int = 0,
) -> Dict[str, float]:
    """Run a single training loop and return summary stats."""

    _seed_everything(seed)

    glo._init()
    glo.set_value('state_d', state_d)
    glo.set_value('max_seq', max_seq)

    # Configure optional hyperparameters before model construction.
    if contrast_weight is not None:
        glo.set_value('contrast_weight', float(contrast_weight))
    if contrast_sample_cap is not None:
        glo.set_value('contrast_sample_cap', int(contrast_sample_cap))
    if contrast_temp is not None:
        glo.set_value('contrast_temp', float(contrast_temp))

    if edge_drop_prob is not None:
        glo.set_value('edge_drop_prob', float(edge_drop_prob))
    if seq_mask_prob is not None:
        glo.set_value('seq_mask_prob', float(seq_mask_prob))
    if contrast_mode is not None:
        glo.set_value('contrast_mode', str(contrast_mode))

    if qq_gamma is not None:
        glo.set_value('qq_gamma', float(qq_gamma))
    if qq_graph_path is not None:
        glo.set_value('qq_graph_path', str(qq_graph_path))
    # NEW
    if qq_inject_mode is not None:
        glo.set_value('qq_inject_mode', str(qq_inject_mode))

    if embed_noise_std is not None:
        glo.set_value('embed_noise_std', float(embed_noise_std))

    pro_max, skill_max, pro2skill = _build_pro2skill(paths.ques_skill_path, device)
    glo.set_value('pro2skill', pro2skill)

    criterion = nn.BCEWithLogitsLoss()
    classify = nn.CrossEntropyLoss()  # kept for API compatibility

    model = MIKTClass(skill_max, pro_max, d, p).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_auc = 0.0
    best_acc = 0.0
    best_epoch = -1

    start_epoch = 0

    auc_at_20 = None

    t0 = time.perf_counter()
    epochs_ran = 0
    for epoch in range(start_epoch, epochs):
        epoch_t0 = time.perf_counter()

        train_loss, train_acc, train_auc = run_epoch(
            classify, paths.train_skill_path, model, optimizer,
            pro_max, paths.train_path, batch_size,
            True, min_seq, max_seq, criterion, device, grad_clip,
            epoch=epoch, warmup_epochs=warmup_epochs,
        )

        test_loss, test_acc, test_auc = run_epoch(
            classify, paths.test_skill_path, model, optimizer,
            pro_max, paths.test_path, batch_size,
            False, min_seq, max_seq, criterion, device, grad_clip,
            epoch=epoch, warmup_epochs=warmup_epochs,
        )

        epoch_dt = time.perf_counter() - epoch_t0
        epochs_ran += 1

        if epoch == 19:
            auc_at_20 = float(test_auc)

        improved = False
        if test_auc >= best_auc + float(early_stop_min_delta):
            best_auc = float(test_auc)
            best_acc = float(test_acc)
            best_epoch = epoch
            improved = True

        print(
            f"[{model_name}] epoch={epoch:03d} "
            f"train_auc={train_auc:.4f} test_auc={test_auc:.4f} "
            f"best_auc={best_auc:.4f}@{best_epoch} "
            f"epoch_time={epoch_dt:.2f}s"
        )

        # Early stop: after burn-in, stop if no improvement for `patience` epochs.
        if early_stop_patience is not None and epoch >= early_stop_burn_in:
            if (epoch - best_epoch) >= int(early_stop_patience):
                print(
                    f"[{model_name}] EARLY STOP at epoch={epoch} (best_auc={best_auc:.4f}@{best_epoch}, "
                    f"patience={early_stop_patience}, min_delta={early_stop_min_delta}, burn_in={early_stop_burn_in})"
                )
                break

    total_dt = time.perf_counter() - t0

    # Use actual number of epochs run (accounts for resume/early-stop).
    avg_epoch_time_s = total_dt / max(1, epochs_ran)

    return {
        'model': str(model_name),
        'best_auc': float(best_auc),
        'best_acc': float(best_acc),
        'best_epoch': float(best_epoch),
        'auc_at_20': float(auc_at_20) if auc_at_20 is not None else float('nan'),
        'epochs_ran': float(epochs_ran),
        'total_train_time_s': float(total_dt),
        'avg_epoch_time_s': float(avg_epoch_time_s),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='ednet', choices=['assist12', 'assist12Test', 'assist09', 'ednet'])
    p.add_argument(
        '--assist12_variant',
        default='full',
        choices=['full'],
        help=(
            "assist12 dataset folder in this workspace is data/assist12 with assist12_* filenames; "
            "this switch is kept for backward compatibility."
        ),
    )
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--lr', type=float, default=0.002)
    p.add_argument('--weight_decay', type=float, default=1e-5)
    p.add_argument('--batch_size', type=int, default=200)
    p.add_argument('--warmup_epochs', type=int, default=5)
    p.add_argument('--contrast_weight', type=float, default=0.001)
    p.add_argument('--contrast_sample_cap', type=int, default=512)
    p.add_argument('--contrast_temp', type=float, default=0.1)
    p.add_argument('--qq_gamma', type=float, default=0.5)
    p.add_argument('--qq_graph_path', type=str, default=None)

    # NEW: choose which model(s) to run
    p.add_argument('--model', default='current', choices=['original', 'current', 'both'],
                   help="Which model to run: original(model-original.py), current(model.py), or both.")

    # Keep backwards-compat switch; default to True so you can run original easily.
    p.add_argument('--compare_original', action='store_true',
                   help='(deprecated) Also run model-original.py for comparison. Prefer --model both/original.')

    p.add_argument('--early_stop_patience', type=int, default=15,
                   help='Stop if best AUC has not improved for this many epochs (after burn-in).')
    p.add_argument('--early_stop_min_delta', type=float, default=0.0003,
                   help='Minimum AUC improvement to be considered progress.')
    p.add_argument('--early_stop_burn_in', type=int, default=10,
                   help='Do not early-stop before this epoch index.')
    p.add_argument('--qq_inject_mode', type=str, default='attn+seq',
                   choices=['attn_only', 'attn+seq', 'seq'],
                   help="How to inject QQ context: 'attn_only' (query only) or 'attn+seq' (query + sequence input).")
    # NEW: KGCL/CL4KT augmentations
    p.add_argument('--edge_drop_prob', type=float, default=0.2,
                   help='Edge dropout probability on the skill-pro incidence matrix H (KGCL-style).')
    p.add_argument('--seq_mask_prob', type=float, default=0.15,
                   help='Sequence masking probability on next_problem during contrast view construction (CL4KT-style).')
    p.add_argument('--contrast_mode', type=str, default='seq', choices=['seq', 'node'],
                   help="Contrastive mode: 'seq' (sequence-level InfoNCE with edge-drop + seq-mask) or 'node' (node-level SimGCL-style).")
    p.add_argument('--embed_noise_std', type=float, default=None,
                   help='Std of Gaussian noise added for embedding augmentation (passed via glo).')
    p.add_argument('--dropout', type=float, default=None,
                   help='Override model dropout p (constructor argument).')
    return p.parse_args()


def main() -> None:
    mp2path = {
        'assist09': Paths(
            ques_skill_path='data/assist09/assistment2009_ques_skill.csv',
            train_path='data/assist09/assistment2009_train_question.txt',
            test_path='data/assist09/assistment2009_test_question.txt',
            train_skill_path='data/assist09/assistment2009_train_skill.txt',
            test_skill_path='data/assist09/assistment2009_test_skill.txt',
        ),
        'assist12': Paths(
            ques_skill_path='data/assist12/ques_skill.csv',
            train_path='data/assist12/assist12_train_question.txt',
            test_path='data/assist12/assist12_test_question.txt',
            train_skill_path='data/assist12/assist12_train_skill.txt',
            test_skill_path='data/assist12/assist12_test_skill.txt',
        ),
        'assist12Test': Paths(
            ques_skill_path='data/assist12Test/ques_skill.csv',
            train_path='data/assist12Test/assist2012_train_question.txt',
            test_path='data/assist12Test/assist2012_test_question.txt',
            train_skill_path='data/assist12Test/assist2012_train_skill.txt',
            test_skill_path='data/assist12Test/assist2012_test_skill.txt',
        ),
        'ednet': Paths(
            ques_skill_path='data/ednet/ques_skill.csv',
            train_path='data/ednet/ednet_train_question.txt',
            test_path='data/ednet/ednet_test_question.txt',
            train_skill_path='data/ednet/ednet_train_skill.txt',
            test_skill_path='data/ednet/ednet_test_skill.txt',
        ),
    }

    args = _parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    dataset = args.dataset

    paths = mp2path[dataset]

    # Basic existence check for clearer errors
    for k, v in paths.__dict__.items():
        if not os.path.exists(v):
            raise FileNotFoundError(f"Missing {k}: {v}")

    # If user didn't override --qq_graph_path, default to <dataset_folder>/pro_qq_topk.pt
    if dataset in ('assist12', 'assist12Test') and args.qq_graph_path is None:
        qq_graph_path_arg = os.path.join('data', dataset, 'pro_qq_topk.pt')
    else:
        qq_graph_path_arg = args.qq_graph_path

    qq_graph_path = _ensure_qq_graph(dataset=dataset, train_question_path=paths.train_path, qq_graph_path=qq_graph_path_arg)

    summaries = []

    # Run original first (when comparing both) to match user expectation and avoid any
    # side-effects from importing current model first.
    if args.model in ('original', 'both') or args.compare_original:
        orig_path = os.path.join(os.path.dirname(__file__), 'model-original.py')
        MIKT_orig = _load_mikt_class_from_file(orig_path)
        dropout_p = float(args.dropout) if args.dropout is not None else 0.4
        summaries.append(run_benchmark(
            model_name=f"original(seed={args.seed})",
            MIKTClass=MIKT_orig,
            paths=paths,
            device=device,
            epochs=args.epochs,
            seed=args.seed,
            lr=args.lr,
            warmup_epochs=args.warmup_epochs,
            batch_size=args.batch_size,
            qq_inject_mode=args.qq_inject_mode,
            early_stop_patience=args.early_stop_patience,
            early_stop_min_delta=args.early_stop_min_delta,
            early_stop_burn_in=args.early_stop_burn_in,
            p=dropout_p,
            embed_noise_std=args.embed_noise_std,
        ))

    if args.model in ('current', 'both'):
        # Variant B: current model.py
        from model import MIKT as MIKT_current

        # allow overriding dropout passed to the model ctor
        dropout_p = float(args.dropout) if args.dropout is not None else 0.4

        summaries.append(run_benchmark(
            model_name=f"current(cw={args.contrast_weight},qq={args.qq_gamma},mode={args.qq_inject_mode},seed={args.seed})",
            MIKTClass=MIKT_current,
            paths=paths,
            device=device,
            epochs=args.epochs,
            seed=args.seed,
            lr=args.lr,
            warmup_epochs=args.warmup_epochs,
            batch_size=args.batch_size,
            contrast_weight=args.contrast_weight,
            contrast_sample_cap=args.contrast_sample_cap,
            contrast_temp=args.contrast_temp,
            edge_drop_prob=args.edge_drop_prob,
            seq_mask_prob=args.seq_mask_prob,
            embed_noise_std=args.embed_noise_std,
            contrast_mode=args.contrast_mode,
            qq_gamma=args.qq_gamma,
            qq_graph_path=qq_graph_path,
            qq_inject_mode=args.qq_inject_mode,
            early_stop_patience=args.early_stop_patience,
            early_stop_min_delta=args.early_stop_min_delta,
            early_stop_burn_in=args.early_stop_burn_in,
            d=64,
            state_d=64,
            p=dropout_p,
        ))

    print("\n===== SUMMARY =====")
    for s in summaries:
        print(
            f"{s['model']}: auc@20={s.get('auc_at_20', float('nan')):.4f} "
            f"best_auc={s['best_auc']:.4f} best_epoch={int(s['best_epoch'])} "
            f"total_time={s['total_train_time_s']:.1f}s avg_epoch={s['avg_epoch_time_s']:.2f}s "
            f"auc_per_min={s['best_auc'] / (s['total_train_time_s'] / 60.0 + 1e-12):.2f}"
        )


if __name__ == '__main__':
    main()
