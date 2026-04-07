import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import glo
import os
#特殊 token 与词表（PAD/MASK）两类 embedding（Problem/Skill）状态变量（skill_state / all_state / time_state）
class MIKT(nn.Module):
    def __init__(self, skill_max, pro_max, embed, p):
        super(MIKT, self).__init__()

        self.skill_max = skill_max
        self.pro_max = pro_max
        d = embed
        state_d = glo.get_value('state_d')
        max_seq = glo.get_value('max_seq')

        # Special token handling
        # - Real problems: [0..pro_max-1]
        # - PAD in data loader: -1 -> remap to pad_id
        # - MASK used for CL4KT augmentation
        self.pad_token = -1
        self.mask_id = int(pro_max)      # [MASK]
        self.pad_id = int(pro_max) + 1   # [PAD]
        self.pro_vocab = int(pro_max) + 2

        # Embeddings
        self.pro_embed = nn.Parameter(torch.rand(self.pro_vocab, d))
        self.skill_embed = nn.Parameter(torch.rand(skill_max, d))

        # State params
        self.skill_state_init = nn.Parameter(torch.rand(skill_max, state_d))
        self.time_state = nn.Parameter(torch.rand(max_seq, state_d))
        self.all_state_init = nn.Parameter(torch.rand(1, state_d))

        # Core components
        self.all_forget = nn.Sequential(
            nn.Linear(2 * state_d, state_d), nn.ReLU(),
            nn.Linear(state_d, state_d), nn.Sigmoid()
        )
        self.ans_embed = nn.Embedding(2, d)
        self.now_obtain = nn.Sequential(
            nn.Linear(d, state_d), nn.Tanh(),
            nn.Linear(state_d, state_d), nn.Tanh()
        )
        self.pro_diff = nn.Embedding(self.pro_vocab, 1)
        self.pro_linear = nn.Linear(d, d)
        self.skill_linear = nn.Linear(d, d)
        self.pro_change = nn.Linear(d, d)
        self.pro_ability = nn.Sequential(
            nn.Linear(3 * d, d), nn.ReLU(), nn.Linear(d, 1)
        )
        self.skill_forget = nn.Sequential(
            nn.Linear(3 * d, d), nn.ReLU(), nn.Dropout(p), nn.Linear(d, d)
        )
        self.predict_attn = nn.Linear(3 * d, d)
        self.all_obtain = nn.Linear(d, d)

        # Allow overriding dropout from glo (in addition to ctor p)
        p_override = glo.get_value('dropout_p', None)
        if p_override is not None:
            try:
                p = float(p_override)
            except Exception:
                pass

        self.dropout = nn.Dropout(p=p)
        self.logit_scale = 5.0

        # Contrast / augmentation (CL4KT + KGCL without hypergraph)
        self.contrast_weight = float(glo.get_value('contrast_weight', 0.001))
        self.contrast_temp = float(glo.get_value('contrast_temp', 0.1))
        # Default: disable seq masking on sparse EdNet; can be overridden via glo.
        self.seq_mask_prob = float(glo.get_value('seq_mask_prob', 0.0))
        # Gaussian noise magnitude for embedding augmentation (KGCL surrogate)
        self.embed_noise_std = float(glo.get_value('embed_noise_std', 0.05))
        self.contrast_mode = str(glo.get_value('contrast_mode', 'seq'))

        # Projection head for contrastive learning (SimCLR/CL4KT style)
        self.proj_head = nn.Sequential(
            nn.Linear(state_d, state_d),
            nn.ReLU(),
            nn.Linear(state_d, state_d),
        )

        self.eps = 1e-8

        # --- Q-Q Graph (optional) ---
        # Enable by providing a valid qq_graph_path via glo.
        self.qq_gamma = float(glo.get_value('qq_gamma', 0.0))  # 0 disables
        self.qq_gate = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.Sigmoid(),
        )
        self.register_buffer('qq_idx', torch.empty(0, 0, dtype=torch.long))
        self.register_buffer('qq_w', torch.empty(0, 0, dtype=torch.float))
        self.qq_enabled = False
        self.qq_disable_reason = ''
        self._load_qq_graph()
        if self.qq_enabled:
            try:
                print(f"[MIKT][QQ] enabled gamma={self.qq_gamma} path={glo.get_value('qq_graph_path','')} idx_shape={tuple(self.qq_idx.shape)}")
            except Exception:
                print("[MIKT][QQ] enabled")
        else:
            if self.qq_gamma > 0:
                # only warn when user intended to use QQ
                r = self.qq_disable_reason or 'unknown'
                print(f"[MIKT][QQ] disabled reason={r}")

        # Replace gated QQ fusion with decoupled context fusion (residual + LayerNorm)
        self.fusion_norm = nn.LayerNorm(d)

        # Alignment between ID-stream and Context-stream sequence states (stable alternative to InfoNCE)
        self.align_weight = float(glo.get_value('align_weight', 0.0))

        # init
        nn.init.xavier_uniform_(self.pro_embed)
        nn.init.xavier_uniform_(self.skill_embed)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)) and hasattr(m, 'weight'):
                nn.init.xavier_uniform_(m.weight)

    def _remap_special_ids(self, problems: torch.Tensor) -> torch.Tensor:
        if problems.dtype != torch.long:
            problems = problems.long()
        return torch.where(problems == self.pad_token, torch.full_like(problems, self.pad_id), problems)

    def _seq_mask(self, seq_tensor: torch.Tensor, prob: float) -> torch.Tensor:
        """CL4KT: mask problem ids by replacing with mask_id (NOT multiplication).

        - Never masks PAD.
        """
        if (not self.training) or prob <= 0:
            return seq_tensor
        can_mask = (seq_tensor != self.pad_id)
        rnd = torch.rand_like(seq_tensor.float())
        to_mask = (rnd < prob) & can_mask
        return torch.where(to_mask, torch.full_like(seq_tensor, self.mask_id), seq_tensor)

    def info_nce_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        # Project then normalize (decouple contrast space from predictor space)
        z1 = F.normalize(self.proj_head(z1), dim=-1)
        z2 = F.normalize(self.proj_head(z2), dim=-1)
        logits = torch.matmul(z1, z2.t()) / max(float(self.contrast_temp), self.eps)
        labels = torch.arange(z1.size(0), device=z1.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))

    def _cos_align_loss(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a = F.normalize(self.proj_head(a), dim=-1)
        b = F.normalize(self.proj_head(b), dim=-1)
        # 1 - cosine similarity
        return (1.0 - (a * b).sum(dim=-1)).mean()

    def _neg_large(self, dtype: torch.dtype, kind: str = 'global') -> float:
        """Return a dtype-safe large negative value for attention masking.

        For fp16 under AMP, -1e9 overflows. Use a finite minimum that is safe.
        """
        finfo = torch.finfo(dtype)
        # fp16 min is about -65504
        if dtype == torch.float16:
            return -1e4 if kind == 'step' else -6e4
        # bfloat16 has much larger range; finfo.min is safe
        return float(finfo.min)

    def _load_qq_graph(self) -> None:
        """Load precomputed top-k Q-Q graph if available.

        To avoid using a graph built with a different id mapping, we validate:
        - idx must be within [0, pro_max-1] (we ignore special tokens)
        - weights must be finite and non-negative
        - should not degenerate to mostly self-loops (often indicates bad mapping)

        If validation fails, QQ is disabled (safe fallback).
        """
        path = str(glo.get_value('qq_graph_path', ''))
        if (not path) or (not os.path.exists(path)):
            self.qq_enabled = False
            self.qq_disable_reason = 'file_missing'
            return
        try:
            graph_data = torch.load(path, map_location='cpu')
            loaded_idx = graph_data.get('topk_idx', None)
            loaded_w = graph_data.get('topk_w', None)
            if loaded_idx is None or loaded_w is None:
                self.qq_enabled = False
                self.qq_disable_reason = 'missing_keys'
                return

            loaded_idx = loaded_idx.long()
            loaded_w = loaded_w.float()

            # Validate basic shapes
            if loaded_idx.ndim != 2 or loaded_w.ndim != 2 or loaded_idx.shape != loaded_w.shape:
                self.qq_enabled = False
                self.qq_disable_reason = 'bad_shape'
                return

            # Validate id range for real problems ONLY (0..pro_max-1)
            pro_max = int(self.pro_max)
            idx_real = loaded_idx[: min(pro_max, loaded_idx.shape[0])]
            if idx_real.numel() == 0:
                self.qq_enabled = False
                self.qq_disable_reason = 'empty'
                return

            # If idx contains out-of-range ids, it likely uses a different mapping.
            if (idx_real < 0).any() or (idx_real >= pro_max).any():
                self.qq_enabled = False
                self.qq_disable_reason = 'out_of_range_idx'
                return

            # Validate weights
            w_real = loaded_w[: idx_real.shape[0]]
            if torch.isnan(w_real).any() or torch.isinf(w_real).any():
                self.qq_enabled = False
                self.qq_disable_reason = 'non_finite_weights'
                return
            if (w_real < 0).any():
                self.qq_enabled = False
                self.qq_disable_reason = 'negative_weights'
                return

            # Degeneracy check: too many self-loops indicates bad graph.
            rows = torch.arange(idx_real.shape[0]).unsqueeze(1)
            self_loop_ratio = float((idx_real == rows).float().mean())
            if self_loop_ratio > 0.3:
                self.qq_enabled = False
                self.qq_disable_reason = f'self_loop_ratio_{self_loop_ratio:.3f}'
                return

            K = int(loaded_idx.shape[1])
            full_idx = torch.zeros((self.pro_vocab, K), dtype=torch.long)
            full_w = torch.zeros((self.pro_vocab, K), dtype=torch.float)

            valid_len = min(int(loaded_idx.shape[0]), int(self.pro_max))
            full_idx[:valid_len] = loaded_idx[:valid_len]
            full_w[:valid_len] = loaded_w[:valid_len]

            # Special tokens: point to self with weight 0 (no-op)
            full_idx[self.mask_id].fill_(self.mask_id)
            full_w[self.mask_id].zero_()
            full_idx[self.pad_id].fill_(self.pad_id)
            full_w[self.pad_id].zero_()

            self.qq_idx = full_idx
            self.qq_w = full_w
            self.qq_enabled = True
            self.qq_disable_reason = ''
        except Exception as e:
            self.qq_enabled = False
            self.qq_disable_reason = f'exception_{type(e).__name__}'

    def _get_qq_enhanced_embed(self, pro_embed_all: torch.Tensor) -> torch.Tensor:
        """Q-Q context fusion for *context* only (residual + LayerNorm).

        This embedding is intended for semantic/context (attention query), not for identity/difficulty.
        """
        if (not self.qq_enabled) or (self.qq_gamma <= 0):
            return pro_embed_all

        idx = self.qq_idx.to(device=pro_embed_all.device, dtype=torch.long)
        w = self.qq_w.to(device=pro_embed_all.device, dtype=pro_embed_all.dtype)

        neighbor_embeds = F.embedding(idx, pro_embed_all)  # [V,K,D]
        weights = w.unsqueeze(-1)  # [V,K,1]
        qq_context = (neighbor_embeds * weights).sum(dim=1)  # [V,D]

        context = pro_embed_all + self.qq_gamma * qq_context
        return self.fusion_norm(context)

    def _mikt_core(self, next_problem, next_ans, id_embed_matrix, context_embed_matrix, pro_diff_val, pro2skill):
        """Core sequential modeling loop with decoupled identity/context embeddings.

        - id_embed_matrix: only used for Rasch-like identity input & prediction features
        - context_embed_matrix: only used for attention queries (skill localization)
        """
        batch, seq = next_problem.shape[0], next_problem.shape[1]
        device = next_problem.device

        # Identity stream for interaction input (apply dropout to reduce ID memorization)
        next_pro_id = self.dropout(F.embedding(next_problem, id_embed_matrix))
        next_X = next_pro_id + self.ans_embed(next_ans.long().clamp_min(0).clamp_max(1))

        # Context stream for attention query
        next_pro_ctx = F.embedding(next_problem, context_embed_matrix)

        skill_state = self.skill_state_init.unsqueeze(0).repeat(batch, 1, 1)
        all_state = self.all_state_init.repeat(batch, 1)

        last_skill_time = torch.zeros((batch, self.skill_max), device=device, dtype=torch.long)
        time_embed = self.time_state
        all_gap_embed = F.embedding(torch.ones(batch, device=device, dtype=torch.long), time_embed)

        res_p = []
        for t in range(seq):
            curr_id = next_problem[:, t]
            now_pro_emb_ctx = next_pro_ctx[:, t]
            now_pro_emb_id = next_pro_id[:, t]

            now_pro2skill = F.embedding(curr_id, pro2skill)

            # Allow MASK to update states; skip only PAD.
            is_pad = (curr_id == self.pad_id)
            is_real = (curr_id != self.pad_id) & (curr_id != self.mask_id)
            step_update_mask_f = (~is_pad).float().unsqueeze(1)

            forget_now_all = all_state * self.all_forget(self.dropout(torch.cat([all_state, all_gap_embed], dim=-1)))
            effect_all_state = forget_now_all.unsqueeze(1).repeat(1, self.skill_max, 1)

            # Skill forgetting only for real problems' relevant skills
            skill_time_gap = t - (now_pro2skill * last_skill_time)
            skill_time_gap = skill_time_gap.clamp(0, time_embed.shape[0] - 1)
            skill_time_gap_embed = F.embedding(skill_time_gap.long(), time_embed)

            skill_forget_in = torch.cat([skill_state, skill_time_gap_embed, effect_all_state], dim=-1)
            skill_forget_gate = torch.sigmoid(self.skill_forget(self.dropout(skill_forget_in)))

            relevant_skill = (now_pro2skill == 1)
            apply_forget = relevant_skill & is_real.unsqueeze(1)
            skill_forget_gate = torch.where(apply_forget.unsqueeze(-1), skill_forget_gate, torch.ones_like(skill_forget_gate))
            skill_state = skill_state * skill_forget_gate

            # Attention uses context embedding
            attn_step = torch.matmul(now_pro_emb_ctx.unsqueeze(1), skill_state.transpose(-1, -2)) / math.sqrt(now_pro_emb_ctx.shape[-1])
            min_val_step = self._neg_large(attn_step.dtype, kind='step')
            attn_step = torch.masked_fill(attn_step, (now_pro2skill == 0).unsqueeze(1), min_val_step)
            attn_step = torch.softmax(attn_step, dim=-1)

            now_need = torch.matmul(attn_step, skill_state).squeeze(1)
            gate = torch.sigmoid(self.predict_attn(self.dropout(torch.cat([now_need, forget_now_all, now_pro_emb_id], dim=-1))))
            final_state = torch.cat([(1 - gate) * now_need, gate * forget_now_all], dim=-1)

            ability = torch.sigmoid(self.pro_ability(torch.cat([final_state, now_pro_emb_id], dim=-1)))
            diff = F.embedding(curr_id, pro_diff_val)
            res_p.append(self.logit_scale * (ability - diff).squeeze(-1))

            now_X = self.dropout(next_X[:, t])
            delta_all = torch.tanh(self.all_obtain(self.dropout(now_X))).squeeze(1)
            to_get = torch.tanh(self.now_obtain(self.dropout(now_X))).unsqueeze(1)
            delta_skill = torch.matmul(attn_step.transpose(-1, -2), to_get)

            next_all_state = forget_now_all + delta_all
            next_skill_state = skill_state + delta_skill

            all_state = step_update_mask_f * next_all_state + (1.0 - step_update_mask_f) * all_state
            skill_state = step_update_mask_f.unsqueeze(1) * next_skill_state + (1.0 - step_update_mask_f.unsqueeze(1)) * skill_state

            if apply_forget.any():
                last_skill_time = torch.where(apply_forget, torch.full_like(last_skill_time, t), last_skill_time)

        return torch.vstack(res_p).T, all_state

    def forward(self, last_problem, last_ans, next_problem, next_ans):
        device = last_problem.device

        # ids
        next_problem = self._remap_special_ids(next_problem)
        last_problem = self._remap_special_ids(last_problem)

        pro2skill = glo.get_value('pro2skill')
        # pro2skill only covers real problems; pad two rows for MASK/PAD.
        if pro2skill.shape[0] != self.pro_vocab:
            pad = self.pro_vocab - pro2skill.shape[0]
            if pad > 0:
                # IMPORTANT: use ones (neutral full-skill connectivity) for special tokens.
                # This avoids all-masked rows that can lead to NaNs in softmax.
                padding_rows = torch.ones((pad, pro2skill.shape[1]), device=pro2skill.device, dtype=pro2skill.dtype)
                pro2skill = torch.cat([pro2skill, padding_rows], dim=0)
            else:
                pro2skill = pro2skill[:self.pro_vocab]

        # 1) Identity stream: keep raw embeddings pure
        id_embed_matrix = self.pro_embed

        # 2) Context stream: Q-Q smoothing for semantic-only usage
        ctx_pro_embed_matrix = self._get_qq_enhanced_embed(self.pro_embed)

        # 3) Skill aggregation using context query (graph-enhanced)
        denom = torch.sum(pro2skill, dim=-1, keepdims=True).clamp_min(1.0)
        skill_mean = torch.matmul(pro2skill, self.skill_embed) / denom

        q_pro = self.pro_linear(ctx_pro_embed_matrix)
        q_skill = self.skill_linear(self.skill_embed)

        attn_logits = torch.matmul(q_pro, q_skill.t()) / math.sqrt(q_pro.shape[-1])
        min_val = self._neg_large(attn_logits.dtype, kind='global')
        attn_logits = torch.masked_fill(attn_logits, pro2skill == 0, min_val)
        attn = torch.softmax(attn_logits, dim=-1)

        row_mask = torch.ones((attn.shape[0], 1), device=attn.device, dtype=attn.dtype)
        if 0 <= self.pad_id < row_mask.shape[0]:
            row_mask[self.pad_id, 0] = 0.0
        attn = attn * row_mask

        pro_diff_val = torch.sigmoid(self.pro_diff.weight)
        # Now-embed matrix is the context embedding used by the sequential core for attention queries.
        context_embed_matrix = torch.matmul(attn, self.skill_embed) + pro_diff_val * self.pro_change(skill_mean)

        # View1 (context-attention)
        logits, seq_state_ctx = self._mikt_core(
            next_problem, next_ans,
            id_embed_matrix=id_embed_matrix,
            context_embed_matrix=self.dropout(context_embed_matrix),
            pro_diff_val=pro_diff_val,
            pro2skill=pro2skill,
        )

        contrast_loss = torch.tensor(0.0, device=device)

        # Dual-stream alignment: build an ID-only attention context (no QQ in query)
        if self.training and self.align_weight > 0:
            q_pro_id = self.pro_linear(id_embed_matrix)
            attn_logits_id = torch.matmul(q_pro_id, q_skill.t()) / math.sqrt(q_pro_id.shape[-1])
            min_val_id = self._neg_large(attn_logits_id.dtype, kind='global')
            attn_logits_id = torch.masked_fill(attn_logits_id, pro2skill == 0, min_val_id)
            attn_id = torch.softmax(attn_logits_id, dim=-1)

            row_mask_id = torch.ones((attn_id.shape[0], 1), device=attn_id.device, dtype=attn_id.dtype)
            if 0 <= self.pad_id < row_mask_id.shape[0]:
                row_mask_id[self.pad_id, 0] = 0.0
            attn_id = attn_id * row_mask_id

            context_embed_id = torch.matmul(attn_id, self.skill_embed) + pro_diff_val * self.pro_change(skill_mean)

            _, seq_state_id = self._mikt_core(
                next_problem, next_ans,
                id_embed_matrix=id_embed_matrix,
                context_embed_matrix=self.dropout(context_embed_id),
                pro_diff_val=pro_diff_val,
                pro2skill=pro2skill,
            )

            contrast_loss = contrast_loss + self._cos_align_loss(seq_state_ctx, seq_state_id) * self.align_weight

        if self.training and self.contrast_weight > 0 and self.contrast_mode == 'seq':
            next_problem_aug = self._seq_mask(next_problem, self.seq_mask_prob)

            if self.embed_noise_std > 1e-12:
                id_aug = id_embed_matrix + torch.randn_like(id_embed_matrix) * self.embed_noise_std
                ctx_aug = context_embed_matrix + torch.randn_like(context_embed_matrix) * self.embed_noise_std
            else:
                id_aug = id_embed_matrix
                ctx_aug = context_embed_matrix

            _, seq_state2 = self._mikt_core(
                next_problem_aug, next_ans,
                id_embed_matrix=id_aug,
                context_embed_matrix=self.dropout(ctx_aug),
                pro_diff_val=pro_diff_val,
                pro2skill=pro2skill,
            )
            contrast_loss = contrast_loss + self.info_nce_loss(seq_state_ctx, seq_state2) * self.contrast_weight

        if torch.isnan(logits).any() or torch.isnan(contrast_loss).any():
            logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)
            contrast_loss = torch.nan_to_num(contrast_loss, nan=0.0, posinf=0.0, neginf=0.0)

        return logits, contrast_loss