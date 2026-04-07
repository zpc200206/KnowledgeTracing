import pandas as pd
import torch
import torch.nn as nn

import glo
from model import MIKT
from run import run_epoch

# --- added: metrics logging helpers ---
from datetime import datetime
from pathlib import Path


def _make_metrics_logger(dataset: str, now_step: int) -> tuple[Path, callable]:
    """Create a txt logger for the current run.

    Returns:
        (log_path, log_fn)
    """
    log_dir = Path("./logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = log_dir / f"train_metrics_{dataset}_step{now_step}_{ts}.txt"

    def log(line: str) -> None:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line.rstrip("\n") + "\n")

    # header
    log(f"timestamp: {ts}")
    log(f"dataset: {dataset}")
    log("columns: epoch\ttrain_loss\ttrain_acc\ttrain_auc\ttest_loss\ttest_acc\ttest_auc")
    return log_path, log


if __name__ == '__main__':

    mp2path = {
        'assist09': {
            'ques_skill_path': 'data/assist09/assistment2009_ques_skill.csv',
            'train_path': 'data/assist09/assistment2009_train_question.txt',
            'test_path': 'data/assist09/assistment2009_test_question.txt',
            'train_skill_path': 'data/assist09/assistment2009_train_skill.txt',
            'test_skill_path': 'data/assist09/assistment2009_test_skill.txt',
            'skill_max': 167
        },
        'assist12': {
            'ques_skill_path': 'data/assist12/ques_skill.csv',
            'train_path': 'data/assist12/assist12_train_question.txt',
            'test_path': 'data/assist12/assist12_test_question.txt',
            'train_skill_path': 'data/assist12/assist12_train_skill.txt',
            'test_skill_path': 'data/assist12/assist12_test_skill.txt',
            # kept for backward-compatibility; actual max is re-computed from ques_skill_path below
            'skill_max': 0
        }
    }

    glo._init()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    dataset = 'assist12'
    d = 64
    state_d = 64
    p = 0.4
    learning_rate = 5e-4
    epochs = 45
    batch_size = 128
    min_seq = 3
    max_seq = 200
    grad_clip = 15.0
    patience = 30

    ques_skill_path = mp2path[dataset]['ques_skill_path']
    train_path = mp2path[dataset]['train_path']
    test_path = mp2path[dataset]['test_path']
    train_skill_path = mp2path[dataset]['train_skill_path']
    test_skill_path = mp2path[dataset]['test_skill_path']
    skill_max = mp2path[dataset]['skill_max']

    pro_max = 1 + max(pd.read_csv(ques_skill_path).values[:, 0])
    skill_max = 1 + max(pd.read_csv(ques_skill_path).values[:, 1])

    pro2skill = torch.zeros((pro_max, skill_max)).to(device)

    for (x, y) in zip(pd.read_csv(ques_skill_path).values[:, 0], pd.read_csv(ques_skill_path).values[:, 1]):
        pro2skill[x][y] = 1

    glo.set_value('state_d', state_d)
    glo.set_value('max_seq', max_seq)
    glo.set_value('pro2skill', pro2skill)

    ############################ model training ##################################3

    avg_auc = 0
    avg_acc = 0

    for now_step in range(5):

        best_acc = 0
        best_auc = 0
        state = {'auc': 0, 'acc': 0, 'loss': 0}

        #criterion = nn.BCELoss()
        # 使用 BCEWithLogitsLoss，因为它专门接收 logits 输入
        criterion = nn.BCEWithLogitsLoss()
        classify = nn.CrossEntropyLoss()

        model = MIKT(skill_max, pro_max, d, p).to(device)

        ccc = 0
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)

        one_p = 0

        # --- added: per-run metrics txt ---
        log_path, log = _make_metrics_logger(dataset, now_step)
        log(f"device: {device}")
        log(f"hyperparams: d={d}, state_d={state_d}, p={p}, lr={learning_rate}, epochs={epochs}, batch_size={batch_size}, min_seq={min_seq}, max_seq={max_seq}, grad_clip={grad_clip}")

        for epoch in range(epochs):

            one_p += 1

            train_loss, train_acc, train_auc = run_epoch(classify, train_skill_path, model, optimizer,
                                                         pro_max, train_path, batch_size,
                                                         True, min_seq, max_seq, criterion, device,
                                                         grad_clip, epoch=epoch, warmup_epochs=5)
            print(
                f'epoch: {epoch}, train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, train_auc: {train_auc:.4f}')

            test_loss, test_acc, test_auc = run_epoch(classify, test_skill_path, model, optimizer, pro_max,
                                                      test_path, batch_size, False,
                                                      min_seq, max_seq, criterion, device, grad_clip)

            print(
                f'epoch: {epoch}, test_loss: {test_loss:.4f}, test_acc: {test_acc:.4f}, test_auc: {test_auc:.4f}')

            # --- added: write one line per epoch ---
            log(f"{epoch}\t{train_loss:.6f}\t{train_acc:.6f}\t{train_auc:.6f}\t{test_loss:.6f}\t{test_acc:.6f}\t{test_auc:.6f}")

            if test_auc >= best_auc:
                one_p = 0
                best_auc = test_auc
                best_acc = test_acc
                torch.save(model.state_dict(), f"./MIKT_{dataset}_{now_step}_model.pkl")
                state['auc'] = test_auc
                state['acc'] = test_acc
                state['loss'] = test_loss
                torch.save(state, f'./MIKT_{dataset}_{now_step}_state.ckpt')

                # --- added: log best ---
                log(f"best_update@epoch={epoch}\tbest_acc={best_acc:.6f}\tbest_auc={best_auc:.6f}\tlog_path={log_path.as_posix()}")

        log(f"final_best\tbest_acc={best_acc:.6f}\tbest_auc={best_auc:.6f}")

        print(f'*******************************************************************************')
        print(f'best_acc: {best_acc:.4f}, best_auc: {best_auc:.4f}')
        print(f'*******************************************************************************')

        avg_auc += best_auc
        avg_acc += best_acc

    avg_auc = avg_auc / 5
    avg_acc = avg_acc / 5
    print(f'*******************************************************************************')
    print(f'*******************************************************************************')
    print(f'*******************************************************************************')
    print(f'*******************************************************************************')
    print(f'*******************************************************************************')
    print(f'final_avg_acc: {avg_acc:.4f}, final_avg_auc: {avg_auc:.4f}')
    print(f'*******************************************************************************')
    print(f'*******************************************************************************')
    print(f'*******************************************************************************')
    print(f'*******************************************************************************')
    print(f'*******************************************************************************')
