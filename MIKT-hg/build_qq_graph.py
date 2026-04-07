import os
from typing import Tuple

import torch
from tqdm import tqdm


def _infer_dataset_dir_from_path(train_question_path: str) -> str:
    # expects like data/assist12/assist12_train_question.txt
    return os.path.dirname(train_question_path)


def _count_pro_max(train_question_path: str) -> int:
    """Infer pro_max as 1 + max(problem_id) from train_question.txt."""
    pro_max = 0
    with open(train_question_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if idx % 3 == 1:
                line = line.strip()
                if not line:
                    continue
                try:
                    probs = [int(x) for x in line.split(',') if x != '']
                except ValueError:
                    continue
                if probs:
                    m = max(probs)
                    if m + 1 > pro_max:
                        pro_max = m + 1
    return pro_max


def build_qq_topk(
    train_question_path: str,
    window_size: int = 3,
    topk: int = 32,
    min_count: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build a memory-light Question-Question co-occurrence graph.

    Output:
      - topk_idx: [pro_max, topk] (long)
      - topk_w:   [pro_max, topk] (float, row-normalized)

    Notes:
      - Co-occurrence is counted within a +/- window_size sliding window.
      - We keep only topk neighbors per node.
      - We drop edges with count < min_count to reduce noise.

    Important:
      - This codebase uses 0-based question ids. So id=0 is valid and must NOT be filtered out.
        (Only negative ids and ids >= pro_max are invalid.)
    """

    pro_max = _count_pro_max(train_question_path)
    if pro_max <= 0:
        raise RuntimeError(f"Failed to infer pro_max from {train_question_path}")

    # adjacency as dict-of-dicts: adj[u][v] = count
    adj = [dict() for _ in range(pro_max)]

    with open(train_question_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 3-line format: len / problems / answers
    for i in tqdm(range(0, len(lines), 3), desc='scan sequences'):
        if i + 1 >= len(lines):
            break
        q_line = lines[i + 1].strip()
        if not q_line:
            continue
        try:
            q_seq = [int(x) for x in q_line.split(',') if x != '']
        except ValueError:
            continue
        n = len(q_seq)
        for j in range(n):
            u = q_seq[j]
            if u < 0 or u >= pro_max:
                continue
            s = max(0, j - window_size)
            e = min(n, j + window_size + 1)
            for k in range(s, e):
                if k == j:
                    continue
                v = q_seq[k]
                if v < 0 or v >= pro_max:
                    continue
                if v == u:
                    continue
                adj_u = adj[u]
                adj_u[v] = adj_u.get(v, 0) + 1

    # convert to topk tensors
    topk_idx = torch.zeros((pro_max, topk), dtype=torch.long)
    topk_w = torch.zeros((pro_max, topk), dtype=torch.float32)

    for u in tqdm(range(pro_max), desc='topk'):
        items = [(v, c) for v, c in adj[u].items() if c >= min_count and v != u]
        if not items:
            continue
        # sort by count desc
        items.sort(key=lambda x: x[1], reverse=True)
        items = items[:topk]
        vs = torch.tensor([v for v, _ in items], dtype=torch.long)
        cs = torch.tensor([float(c) for _, c in items], dtype=torch.float32)
        # row-normalize weights
        w = cs / cs.sum().clamp_min(1e-8)

        topk_idx[u, : len(items)] = vs
        topk_w[u, : len(items)] = w

    return topk_idx, topk_w


def main() -> None:
    # default: assist12
    train_question_path = os.path.join('data', 'assist12', 'assist12_train_question.txt')
    dataset_dir = _infer_dataset_dir_from_path(train_question_path)

    out_path = os.path.join(dataset_dir, 'pro_qq_topk.pt')

    print(f"Building Q-Q TopK graph from: {train_question_path}")
    topk_idx, topk_w = build_qq_topk(train_question_path, window_size=3, topk=32, min_count=2)

    payload = {
        'topk_idx': topk_idx,
        'topk_w': topk_w,
        'window_size': 3,
        'topk': 32,
        'min_count': 2,
    }

    os.makedirs(dataset_dir, exist_ok=True)
    torch.save(payload, out_path)
    print(f"Saved: {out_path}")
    print(f"pro_max={topk_idx.shape[0]}, topk={topk_idx.shape[1]}")


if __name__ == '__main__':
    main()
