"""Train/evaluate AKT on ASSIST15 with the same metric pipeline as `run.py`.

This runner is aligned with `ablation_experiment.py` defaults so results are comparable.

Key alignment points
--------------------
- Uses the repo's `load_data.getLoader` and `run.run_epoch` metric computation.
- Uses BCEWithLogitsLoss and computes AUC via sklearn on masked valid positions.
- Default hyperparams match ablation: epochs=30, lr=0.002, weight_decay=1e-5,
  batch_size=200, min_seq=3, max_seq=200, grad_clip=15.0, seed=1.

Dataset
-------
ASSIST15 paths (same as ablation):
- data/assist15/assist15_train_question.txt
- data/assist15/assist15_test_question.txt
- data/assist15/assist15_train_skill.txt
- data/assist15/assist15_test_skill.txt
- data/assist15/ques_skill.csv

Model
-----
Uses `akt.AKT` (new AKT implementation in this repo).

Notes
-----
AKT expects question ids and responses; the repo's loader yields:
(last_problem, last_ans, next_problem, next_ans, mask)
We build AKT inputs:
- q_data  = last_problem
- qa_data = q_data + next_ans * n_question  (or 1/0 depending on separate_qa)
- target  = next_ans

We train on predicting next_ans for next_problem positions (same as run.py).
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from run import run_epoch


@dataclass
class Paths:
    ques_skill_path: str
    train_path: str
    test_path: str
    train_skill_path: str
    test_skill_path: str


def _seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _infer_n_question(ques_skill_csv: str) -> int:
    """Infer max problem id from ques_skill.csv (same approach as other scripts)."""
    df = pd.read_csv(ques_skill_csv)
    # first column: problem id
    return 1 + int(df.values[:, 0].max())


class AKTWrapper(nn.Module):
    """Wrap `akt.AKT` into the (predict, contrast_loss) signature expected by run_epoch."""

    def __init__(
        self,
        n_question: int,
        n_pid: int,
        d_model: int,
        n_blocks: int,
        kq_same: bool,
        dropout: float,
        model_type: str,
        l2: float,
        separate_qa: bool,
    ) -> None:
        super().__init__()
        from akt import AKT  # local file akt.py

        self.n_question = int(n_question)
        self.separate_qa = bool(separate_qa)

        # akt.AKT forward returns (loss_sum, probs_flat, mask_sum)
        self.akt = AKT(
            n_question=n_question,
            n_pid=n_pid,
            d_model=d_model,
            n_blocks=n_blocks,
            kq_same=1 if kq_same else 0,
            dropout=dropout,
            model_type=model_type,
            l2=l2,
            separate_qa=separate_qa,
        )

        # run.py will compute BCEWithLogitsLoss, so we must output logits.
        # But akt.AKT currently computes its own loss and returns probabilities.
        # To align with run.py, we bypass akt.AKT's internal loss by reusing its
        # embedding+architecture+out head and returning logits.

    def forward(self, last_problem, last_ans, next_problem, next_ans):
        """Return logits with shape [B,S] for next-step prediction.

        IMPORTANT alignment with AKT design:
        - AKT decoder uses query=x as *current questions*.
        - values=y is based on *past interactions*.

        Our loader provides (last_*, next_*). To avoid time-step mismatch:
        - Query (q_data) uses next_problem (current step's question).
        - Interaction stream (qa_data) uses last_problem + last_ans.

        This mirrors standard KT: predict a_t given (q_1..q_t) and (a_1..a_{t-1}).
        """
        # Query stream: current questions
        q_data = next_problem

        # Interaction stream: past interactions encoded as question + response
        if self.separate_qa:
            qa_data = last_problem + (last_ans.long() * self.n_question)
        else:
            qa_data = last_problem + (last_ans.long() * self.n_question)

        q_embed_data = self.akt.q_embed(q_data)
        if self.akt.separate_qa:
            qa_embed_data = self.akt.qa_embed(qa_data)
        else:
            rt = (qa_data - last_problem) // self.n_question
            qa_embed_data = self.akt.qa_embed(rt) + self.akt.q_embed(last_problem)

        if self.akt.n_pid > 0:
            raise NotImplementedError("n_pid>0 is not supported in this runner; set --n_pid 0.")

        d_output = self.akt.model(q_embed_data, qa_embed_data)
        concat_q = torch.cat([d_output, q_embed_data], dim=-1)
        logits = self.akt.out(concat_q).squeeze(-1)  # [B, S]

        contrast_loss = logits.new_zeros(())
        return logits, contrast_loss


def _save_checkpoint(
    ckpt_path: str,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    best_auc: float,
    best_acc: float,
    best_epoch: int,
    config: Dict[str, Any],
) -> None:
    os.makedirs(os.path.dirname(ckpt_path) or '.', exist_ok=True)
    torch.save(
        {
            'epoch': int(epoch),
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'best_auc': float(best_auc),
            'best_acc': float(best_acc),
            'best_epoch': int(best_epoch),
            'config': dict(config),
        },
        ckpt_path,
    )


def _load_checkpoint(
    ckpt_path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[int, float, float, int, Dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(payload['model_state'])
    optimizer.load_state_dict(payload['optimizer_state'])
    start_epoch = int(payload.get('epoch', -1)) + 1
    best_auc = float(payload.get('best_auc', 0.0))
    best_acc = float(payload.get('best_acc', 0.0))
    best_epoch = int(payload.get('best_epoch', -1))
    config = payload.get('config', {})
    return start_epoch, best_auc, best_acc, best_epoch, config


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    # Dataset / ablation-aligned defaults
    p.add_argument('--dataset', default='assist15', choices=['assist15'])
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--lr', type=float, default=0.002)
    p.add_argument('--weight_decay', type=float, default=1e-5)
    p.add_argument('--batch_size', type=int, default=200)
    p.add_argument('--min_seq', type=int, default=3)
    p.add_argument('--max_seq', type=int, default=200)
    p.add_argument('--grad_clip', type=float, default=15.0)

    # AKT hyperparams (kept close to typical defaults; can be overridden)
    p.add_argument('--d_model', type=int, default=64)
    p.add_argument('--n_blocks', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--n_heads', type=int, default=8)  # currently unused by akt.py wrapper ctor
    p.add_argument('--d_ff', type=int, default=2048)  # currently unused by akt.py wrapper ctor
    p.add_argument('--kq_same', action='store_true')
    p.add_argument('--l2', type=float, default=1e-5)
    p.add_argument('--separate_qa', action='store_true')
    p.add_argument('--n_pid', type=int, default=0)
    p.add_argument('--model_type', type=str, default='akt')

    # Checkpointing
    p.add_argument('--ckpt_dir', type=str, default='checkpoints')
    p.add_argument('--save_best', action='store_true')
    p.add_argument('--resume', action='store_true')

    # Warmup (recommended for transformer-like models)
    p.add_argument('--warmup_epochs', type=int, default=3)

    return p.parse_args()


def _linear_warmup_lr(optimizer: torch.optim.Optimizer, base_lr: float, epoch: int, warmup_epochs: int) -> None:
    """Linearly warm up lr from base_lr/warmup_epochs to base_lr."""
    if warmup_epochs <= 0:
        return
    if epoch >= warmup_epochs:
        lr = base_lr
    else:
        # epoch=0 -> base_lr/warmup_epochs, epoch=warmup_epochs-1 -> base_lr
        lr = base_lr * float(epoch + 1) / float(warmup_epochs)
    for pg in optimizer.param_groups:
        pg['lr'] = lr


def main() -> None:
    args = _parse_args()

    paths = Paths(
        ques_skill_path='data/assist15/ques_skill.csv',
        train_path='data/assist15/assist15_train_question.txt',
        test_path='data/assist15/assist15_test_question.txt',
        train_skill_path='data/assist15/assist15_train_skill.txt',
        test_skill_path='data/assist15/assist15_test_skill.txt',
    )

    for fp in [paths.ques_skill_path, paths.train_path, paths.test_path, paths.train_skill_path, paths.test_skill_path]:
        if not os.path.exists(fp):
            raise FileNotFoundError(fp)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    _seed_everything(args.seed)

    n_question = _infer_n_question(paths.ques_skill_path)

    model = AKTWrapper(
        n_question=n_question,
        n_pid=args.n_pid,
        d_model=args.d_model,
        n_blocks=args.n_blocks,
        kq_same=args.kq_same,
        dropout=args.dropout,
        model_type=args.model_type,
        l2=args.l2,
        separate_qa=args.separate_qa,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    criterion = nn.BCEWithLogitsLoss()
    classify = nn.CrossEntropyLoss()  # unused but required by run_epoch signature

    ckpt_path = os.path.join(
        args.ckpt_dir,
        f"assist15_AKT_seed{args.seed}_lr{args.lr}_bs{args.batch_size}_ms{args.min_seq}_mx{args.max_seq}.pt",
    )

    best_auc = 0.0
    best_acc = 0.0
    best_epoch = -1
    start_epoch = 0

    config = {
        'model': 'AKT',
        'dataset': 'assist15',
        'seed': args.seed,
        'epochs': args.epochs,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'batch_size': args.batch_size,
        'min_seq': args.min_seq,
        'max_seq': args.max_seq,
        'grad_clip': args.grad_clip,
        'd_model': args.d_model,
        'n_blocks': args.n_blocks,
        'dropout': args.dropout,
        'kq_same': args.kq_same,
        'l2': args.l2,
        'separate_qa': args.separate_qa,
        'n_pid': args.n_pid,
        'model_type': args.model_type,
        'warmup_epochs': args.warmup_epochs,
    }

    if args.resume and os.path.exists(ckpt_path):
        start_epoch, best_auc, best_acc, best_epoch, prev_cfg = _load_checkpoint(ckpt_path, model, optimizer, device)
        print(f"[AKT] resumed from {ckpt_path} at epoch={start_epoch} best_auc={best_auc:.4f}@{best_epoch}")
        if prev_cfg and any(prev_cfg.get(k) != config.get(k) for k in ['seed', 'lr', 'batch_size', 'max_seq']):
            print(f"[AKT] WARNING: resume config differs; prev={prev_cfg} now={config}")

    t0 = time.perf_counter()

    for epoch in range(start_epoch, args.epochs):
        # LR warmup (independent from run_epoch's contrast warmup)
        _linear_warmup_lr(optimizer, base_lr=args.lr, epoch=epoch, warmup_epochs=args.warmup_epochs)

        epoch_t0 = time.perf_counter()

        train_loss, train_acc, train_auc = run_epoch(
            classify,
            paths.train_skill_path,
            model,
            optimizer,
            n_question,  # run_epoch expects max_problem; for AKT we pass n_question as the max problem id space
            paths.train_path,
            args.batch_size,
            True,
            args.min_seq,
            args.max_seq,
            criterion,
            device,
            args.grad_clip,
            epoch=epoch,
            warmup_epochs=0,
            use_amp=True,
        )

        test_loss, test_acc, test_auc = run_epoch(
            classify,
            paths.test_skill_path,
            model,
            optimizer,
            n_question,
            paths.test_path,
            args.batch_size,
            False,
            args.min_seq,
            args.max_seq,
            criterion,
            device,
            args.grad_clip,
            epoch=None,
            warmup_epochs=0,
            use_amp=True,
        )

        improved = False
        if test_auc > best_auc:
            best_auc = float(test_auc)
            best_acc = float(test_acc)
            best_epoch = int(epoch)
            improved = True

        epoch_dt = time.perf_counter() - epoch_t0
        tag = '*' if improved else ''
        print(
            f"[AKT] epoch={epoch:03d} "
            f"train_auc={train_auc:.4f} test_auc={test_auc:.4f} "
            f"best_auc={best_auc:.4f}@{best_epoch} "
            f"epoch_time={epoch_dt:.2f}s {tag}"
        )

        # Save checkpoint each epoch (for resume), and optionally also save best separately.
        _save_checkpoint(
            ckpt_path=ckpt_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            best_auc=best_auc,
            best_acc=best_acc,
            best_epoch=best_epoch,
            config=config,
        )

        if args.save_best and improved:
            best_path = os.path.join(args.ckpt_dir, 'assist15_AKT_best.pt')
            _save_checkpoint(
                ckpt_path=best_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                best_auc=best_auc,
                best_acc=best_acc,
                best_epoch=best_epoch,
                config=config,
            )

    total_dt = time.perf_counter() - t0
    print(f"[AKT] DONE best_auc={best_auc:.4f} best_acc={best_acc:.4f} best_epoch={best_epoch} total_time={total_dt:.1f}s")


if __name__ == '__main__':
    main()
