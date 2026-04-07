import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
from sklearn import metrics

from tqdm import tqdm
import sys
from load_data import getLoader

def run_epoch(classify, skill_path, model, optimizer, max_problem, path, batch_size, is_train, min_problem_num,
              max_problem_num,
              criterion, device, grad_clip, epoch: int | None = None, warmup_epochs: int = 5,
              use_amp: bool = True):
    total_correct = 0
    total_num = 0
    total_loss = []

    dis_loss = []
    gen_loss = []

    labels = []
    outputs = []

    if is_train:
        model.train()
    else:
        model.eval()

    data_loader = getLoader(max_problem, skill_path, path, batch_size, is_train, min_problem_num, max_problem_num)

    desc = 'train' if is_train else 'test'
    pbar = tqdm(
        enumerate(data_loader),
        total=len(data_loader),
        desc=f'{desc}',
        dynamic_ncols=True,
        mininterval=0.2,
        file=sys.stderr,
        leave=False,
    )

    amp_enabled = bool(use_amp) and (device.type == 'cuda')
    # torch>=2.0 prefers torch.amp; keep compatibility with older versions
    try:
        from torch.amp import autocast, GradScaler  # type: ignore
        scaler = GradScaler(enabled=amp_enabled)
        autocast_ctx = lambda: autocast(device_type='cuda', dtype=torch.float16, enabled=amp_enabled)
    except Exception:
        from torch.cuda.amp import autocast, GradScaler  # type: ignore
        scaler = GradScaler(enabled=amp_enabled)
        autocast_ctx = lambda: autocast(enabled=amp_enabled)

    debug_eval_once = (not is_train) and (epoch is not None)
    debug_printed = False

    for i, batch in pbar:

        last_problem, last_ans, next_problem, next_ans, mask = batch

        # Move batch to the target device (dataset yields CPU tensors)
        last_problem = last_problem.to(device)
        last_ans = last_ans.to(device)
        next_problem = next_problem.to(device)
        next_ans = next_ans.to(device)
        mask = mask.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

            with autocast_ctx():
                predict, contrast_loss = model(last_problem, last_ans, next_problem, next_ans.long())

                # loss: treat model output as logits (BCEWithLogitsLoss expects logits)
                next_predict_logits = torch.masked_select(predict, mask)
                next_true = torch.masked_select(next_ans, mask)

                kt_loss = criterion(next_predict_logits, next_true)

                # Warm-up: early epochs optimize only the KT objective (baseline-compatible).
                # Only add contrastive loss after warmup_epochs, and only if it is non-zero.
                if (epoch is not None) and (epoch < warmup_epochs):
                    total_loss_val = kt_loss
                else:
                    total_loss_val = kt_loss + contrast_loss

            if amp_enabled:
                scaler.scale(total_loss_val).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss_val.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            # metrics: convert logits -> probabilities
            next_predict_prob = torch.sigmoid(next_predict_logits)

            labels.extend(next_true.view(-1).data.cpu().numpy())
            outputs.extend(next_predict_prob.view(-1).data.cpu().numpy())
            total_loss.append(total_loss_val.item())
            total_num += len(next_true)
            to_pred = (next_predict_prob >= 0.5).long()
            total_correct += (next_true.long() == to_pred).sum()
        else:
            with torch.no_grad():
                with autocast_ctx():
                    predict, _ = model(last_problem, last_ans, next_problem, next_ans.long())

                    next_predict_logits = torch.masked_select(predict, mask)
                    next_true = torch.masked_select(next_ans, mask)

                    kt_loss = criterion(next_predict_logits, next_true)

                    next_predict_prob = torch.sigmoid(next_predict_logits)

                if debug_eval_once and (not debug_printed):
                    debug_printed = True
                    try:
                        lp = next_predict_logits.detach().float().cpu()
                        pp = next_predict_prob.detach().float().cpu()
                        yt = next_true.detach().float().cpu()
                        # basic distribution sanity
                        print(
                            f"[debug][eval][epoch={epoch}] "
                            f"logits: mean={lp.mean():.4f} std={lp.std(unbiased=False):.4f} min={lp.min():.4f} max={lp.max():.4f}; "
                            f"prob: mean={pp.mean():.4f} std={pp.std(unbiased=False):.4f} min={pp.min():.4f} max={pp.max():.4f}; "
                            f"label_pos_rate={float(yt.mean()):.4f} n={yt.numel()}"
                        )
                    except Exception as e:
                        print(f"[debug][eval][epoch={epoch}] failed to print eval stats: {e}")

                labels.extend(next_true.view(-1).data.cpu().numpy())
                outputs.extend(next_predict_prob.view(-1).data.cpu().numpy())
                total_loss.append(kt_loss.item())
                total_num += len(next_true)
                to_pred = (next_predict_prob >= 0.5).long()
                total_correct += (next_true.long() == to_pred).sum()

    avg_loss = np.average(total_loss)
    acc = total_correct * 1.0 / total_num
    try:
        auc = metrics.roc_auc_score(labels, outputs)
    except Exception as e:
        # Happens when outputs are constant or only one class present.
        print(f"[warn] roc_auc_score failed ({e}); returning auc=0.5")
        auc = 0.5
    return avg_loss, acc, auc
