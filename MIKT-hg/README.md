# MIKT (WWW'24)

This is the code for the paper "Interpretable Knowledge Tracing with Multiscale State Representation". (https://dl.acm.org/doi/10.1145/3589334.3645373)

## Running experiments (recommended: server)

This project is compute-heavy. It is recommended **not** to train on a local Windows machine.

### Server checklist

1. Sync code + data to the server (model.py, ablation_experiment.py, preprocess scripts, and `data/assist15/*`).
2. Ensure `data/<dataset>/pro_qq_topk.pt` exists. If missing, the ablation script will try to generate it from
   `data/<dataset>/*_train_question.txt`.
3. Run experiments on the server, e.g.:

- ASSIST15 (QQ injection enabled, no contrastive loss):
  - `python ablation_experiment.py --dataset assist15 --epochs 30 --qq_inject_mode attn+seq --qq_gamma 0.2 --contrast_weight 0.0 --compare_original`

Notes:
- If you ever see an out-of-bounds error for QQ indices, it usually means the wrong `pro_qq_topk.pt` was loaded
  (e.g. assist12 graph used for assist15). Use a dataset-specific graph file under `data/<dataset>/pro_qq_topk.pt`.
