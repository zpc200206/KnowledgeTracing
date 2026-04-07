import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import glo


class MIKT(nn.Module):
    def __init__(self, skill_max, pro_max, embed, p):
        super(MIKT, self).__init__()

        self.skill_max = skill_max
        self.pro_max = pro_max

        d = embed
        state_d = glo.get_value('state_d')
        max_seq = glo.get_value('max_seq')

        # --- Special Token Handling (match run.py/load_data) ---
        self.pad_token = -1
        self.mask_id = int(pro_max)      # [MASK]
        self.pad_id = int(pro_max) + 1   # [PAD]
        self.pro_vocab = int(pro_max) + 2

        # ================= Embedding =================
        # Use pro_vocab to avoid out-of-range when dataset uses PAD=-1 remapped to pad_id
        self.pro_embed = nn.Parameter(torch.rand(self.pro_vocab, d))
        self.skill_embed = nn.Parameter(torch.rand(skill_max, d))

        nn.init.xavier_uniform_(self.pro_embed)
        nn.init.xavier_uniform_(self.skill_embed)

        self.pro_diff = nn.Embedding(self.pro_vocab, 1)
        self.pro_linear = nn.Linear(d, d)
        self.skill_linear = nn.Linear(d, d)
        self.pro_change = nn.Linear(d, d)

        self.ans_embed = nn.Embedding(2, d)

        # ================= States =================
        self.skill_state = nn.Parameter(torch.rand(skill_max, state_d))
        self.time_state = nn.Parameter(torch.rand(max_seq, state_d))
        self.all_state = nn.Parameter(torch.rand(1, state_d))

        self.all_forget = nn.Sequential(
            nn.Linear(2 * state_d, state_d),
            nn.ReLU(),
            nn.Linear(state_d, state_d),
            nn.Sigmoid()
        )

        self.skill_forget = nn.Sequential(
            nn.Linear(3 * state_d, state_d),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(state_d, state_d)
        )

        self.now_obtain = nn.Sequential(
            nn.Linear(d, state_d),
            nn.Tanh(),
            nn.Linear(state_d, state_d),
            nn.Tanh()
        )

        self.all_obtain = nn.Linear(d, state_d)

        self.predict_attn = nn.Linear(3 * state_d, state_d)

        self.pro_ability = nn.Sequential(
            nn.Linear(3 * state_d, state_d),
            nn.ReLU(),
            nn.Linear(state_d, 1)
        )

        self.dropout = nn.Dropout(p)

        # ================= ACSD 跨尺度自蒸馏 =================
        self.micro_predictor = nn.Sequential(
            nn.Linear(state_d, state_d),
            nn.ReLU(),
            nn.Linear(state_d, state_d)
        )

        self.register_buffer(
            "skill_freq_tensor",
            glo.get_value('skill_freq_tensor')
        )

        self.lambda_csd = glo.get_value('lambda_csd')
        self.alpha = glo.get_value('alpha')
        self.tau = glo.get_value('tau')

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def _remap_special_ids(self, problems: torch.Tensor) -> torch.Tensor:
        if problems.dtype != torch.long:
            problems = problems.long()
        return torch.where(problems == self.pad_token, torch.full_like(problems, self.pad_id), problems)

    # =====================================================
    # ======================= Forward =====================
    # =====================================================
    def forward(self, last_problem, last_ans, next_problem, next_ans):

        device = last_problem.device

        # ids
        next_problem = self._remap_special_ids(next_problem)
        last_problem = self._remap_special_ids(last_problem)

        pro2skill = glo.get_value('pro2skill').to(device)
        # pro2skill only covers real problems; pad two rows for MASK/PAD.
        if pro2skill.shape[0] != self.pro_vocab:
            pad = self.pro_vocab - pro2skill.shape[0]
            if pad > 0:
                padding_rows = torch.ones((pad, pro2skill.shape[1]), device=pro2skill.device, dtype=pro2skill.dtype)
                pro2skill = torch.cat([pro2skill, padding_rows], dim=0)
            else:
                pro2skill = pro2skill[:self.pro_vocab]

        skill_freq_tensor = self.skill_freq_tensor.to(device)

        batch = next_problem.size(0)
        seq = next_problem.size(1)

        pro_embed = self.pro_embed
        next_pro_embed = F.embedding(next_problem, pro_embed)
        next_X = next_pro_embed + self.ans_embed(next_ans.long().clamp(0, 1))

        skill_state = self.skill_state.unsqueeze(0).repeat(batch, 1, 1)
        all_state = self.all_state.repeat(batch, 1)
        last_skill_time = torch.zeros(batch, self.skill_max, device=device)

        res_p = []
        csd_loss = 0.0

        for t in range(seq):

            now_pro = next_problem[:, t]
            now_pro2skill = F.embedding(now_pro, pro2skill).unsqueeze(1)
            skill_mask = now_pro2skill.squeeze(1)

            # ================= 宏观遗忘 =================
            safe_t = min(t, self.time_state.size(0) - 1)
            forget_now_all_state = all_state * self.all_forget(
                torch.cat([
                    all_state,
                    self.time_state[safe_t].unsqueeze(0).repeat(batch, 1)
                ], dim=-1)
            )

            # ================= 微观遗忘 =================
            skill_time_gap = t - skill_mask * last_skill_time
            skill_time_gap = torch.clamp(skill_time_gap.long(), max=self.time_state.size(0) - 1)
            skill_time_gap_embed = F.embedding(skill_time_gap, self.time_state)

            effect_all_state = forget_now_all_state.unsqueeze(1).repeat(1, self.skill_max, 1)

            skill_forget = torch.sigmoid(self.skill_forget(
                torch.cat([
                    skill_state,
                    skill_time_gap_embed,
                    effect_all_state
                ], dim=-1)
            ))

            skill_forget = torch.masked_fill(
                skill_forget,
                now_pro2skill.transpose(-1, -2) == 0,
                1
            )

            skill_state = skill_state * skill_forget

            # ================= 微观注意力 =================
            now_pro_embed = next_pro_embed[:, t].unsqueeze(1)
            attn_skill = torch.matmul(now_pro_embed, skill_state.transpose(-1, -2)) / max(now_pro_embed.size(-1), 1)

            # dtype-safe mask
            neg_inf = -1e4 if attn_skill.dtype == torch.float16 else torch.finfo(attn_skill.dtype).min
            attn_skill = torch.masked_fill(attn_skill, now_pro2skill == 0, neg_inf)
            attn_skill = torch.softmax(attn_skill, dim=-1)

            now_need_state_micro = torch.matmul(attn_skill, skill_state).squeeze(1)

            # ================= ACSD 跨尺度自蒸馏 =================
            target_macro = forget_now_all_state.detach()
            pred_micro = self.micro_predictor(now_need_state_micro)
            mse = F.mse_loss(pred_micro, target_macro, reduction='none').mean(-1)

            freq_sum = torch.matmul(skill_mask, skill_freq_tensor)
            skill_count = skill_mask.sum(-1) + 1e-8
            freq = freq_sum / skill_count
            freq = torch.clamp(freq, max=float(self.tau))

            weight = (freq + 1.0) ** (-float(self.alpha))
            csd_loss += (weight * mse).mean()

            # ================= 融合 =================
            fusion = torch.sigmoid(self.predict_attn(
                torch.cat([
                    now_need_state_micro,
                    forget_now_all_state,
                    next_pro_embed[:, t]
                ], dim=-1)
            ))

            now_need_state = torch.cat([
                (1 - fusion) * now_need_state_micro,
                fusion * forget_now_all_state
            ], dim=-1)

            # ================= 预测 =================
            ability = torch.sigmoid(self.pro_ability(torch.cat([now_need_state, next_pro_embed[:, t]], dim=-1)))
            diff = torch.sigmoid(self.pro_diff(now_pro))
            logit = 5 * (ability - diff)
            res_p.append(logit.squeeze(-1))

            # ================= 宏观状态更新 =================
            now_X = next_X[:, t]
            all_state = forget_now_all_state + torch.tanh(self.all_obtain(self.dropout(now_X)))

            # ================= 微观状态更新 =================
            last_skill_time = torch.masked_fill(last_skill_time, skill_mask == 1, t)

            to_get = torch.tanh(self.now_obtain(self.dropout(now_X))).unsqueeze(1)
            attn_update = torch.matmul(to_get, skill_state.transpose(-1, -2)) / max(to_get.size(-1), 1)

            neg_inf_u = -1e4 if attn_update.dtype == torch.float16 else torch.finfo(attn_update.dtype).min
            attn_update = torch.masked_fill(attn_update, now_pro2skill == 0, neg_inf_u)
            attn_update = torch.softmax(attn_update, dim=-1)

            now_get = torch.matmul(attn_update.transpose(-1, -2), to_get)
            skill_state = skill_state + now_get

        P = torch.stack(res_p, dim=1)
        csd_loss = float(self.lambda_csd) * (csd_loss / max(seq, 1))
        return P, csd_loss