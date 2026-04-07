import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import glo

# ==========================================
# 新增模块：超图神经网络层 (HGNN Layer)
# ==========================================
class HGNNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.5, use_layernorm=True):
        super(HGNNLayer, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.theta = nn.Linear(in_dim, out_dim)
        self.use_layernorm = use_layernorm
        self.ln = nn.LayerNorm(out_dim) if use_layernorm else None

    def forward(self, x, H):
        """Hypergraph propagation.

        x: node features (skills) [N_skill, in_dim]
        H: incidence matrix [N_skill, N_problem] (float/bool/0-1)

        Returns:
            node_feature: updated skill features [N_skill, out_dim]
            hyperedge_feature: updated problem/hyperedge features [N_problem, out_dim]
        """
        # Ensure dtype/device consistency (important when H comes from a cached global tensor)
        H = H.to(device=x.device, dtype=x.dtype)

        # Feature transform + dropout
        x = self.theta(self.dropout(x))

        # Degrees
        d_v = torch.sum(H, dim=1).clamp_min(1e-8)  # [N_skill]
        d_e = torch.sum(H, dim=0).clamp_min(1e-8)  # [N_problem]

        d_v_inv_sqrt = torch.pow(d_v, -0.5).view(-1, 1)  # [N_skill, 1]
        d_e_inv = torch.pow(d_e, -1.0).view(-1, 1)       # [N_problem, 1]

        # Node -> Hyperedge
        x_norm = x * d_v_inv_sqrt
        y = torch.matmul(H.t(), x_norm)  # [N_problem, out_dim]
        hyperedge_feature = y * d_e_inv

        # Hyperedge -> Node
        z = torch.matmul(H, hyperedge_feature)  # [N_skill, out_dim]
        node_feature = z * d_v_inv_sqrt

        if self.use_layernorm:
            node_feature = self.ln(node_feature)

        return node_feature, hyperedge_feature


class HypergraphEncoder(nn.Module):
    """Stacked HGNN with residual connections to avoid oversmoothing."""

    def __init__(self, dim, num_layers=2, dropout=0.4):
        super().__init__()
        self.layers = nn.ModuleList([
            HGNNLayer(dim, dim, dropout=dropout, use_layernorm=True)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, H):
        hyperedge_feature = None
        for layer in self.layers:
            x_new, hyperedge_feature = layer(x, H)
            # residual + dropout (stabilizes deep/staked propagation)
            x = x + self.dropout(x_new)
        return x, hyperedge_feature


# ==========================================
# 修改后的 MIKT 主模型
# ==========================================
class MIKT(nn.Module):
    def __init__(self, skill_max, pro_max, embed, p):
        super(MIKT, self).__init__()

        self.skill_max = skill_max
        self.pro_max = pro_max

        self.pro_embed = nn.Parameter(torch.rand(pro_max, embed))
        nn.init.xavier_uniform_(self.pro_embed)

        self.skill_embed = nn.Parameter(torch.rand(skill_max, embed))
        nn.init.xavier_uniform_(self.skill_embed)

        # NOTE: kept for compatibility with original code, even if unused downstream
        self.var = nn.Parameter(torch.rand(pro_max, embed))
        self.change = nn.Parameter(torch.rand(pro_max, 1))

        d = embed
        state_d = glo.get_value('state_d')
        max_seq = glo.get_value('max_seq')

        self.pos_embed = nn.Parameter(torch.rand(max_seq, embed))
        nn.init.xavier_uniform_(self.pos_embed)

        state_embed = state_d

        self.skill_state = nn.Parameter(torch.rand(skill_max, state_embed))
        self.time_state = nn.Parameter(torch.rand(max_seq, state_embed))
        self.all_state = nn.Parameter(torch.rand(1, state_embed))

        self.all_forget = nn.Sequential(
            nn.Linear(2 * state_embed, state_embed),
            nn.ReLU(),
            nn.Linear(state_embed, state_embed),
            nn.Sigmoid()
        )

        self.ans_embed = nn.Embedding(2, d)
        # NOTE: lstm kept (not used in forward) to avoid breaking checkpoints; can be removed if desired
        self.lstm = nn.LSTM(2 * d, d, batch_first=True)

        self.now_obtain = nn.Sequential(
            nn.Linear(d, state_embed),
            nn.Tanh(),
            nn.Linear(state_embed, state_embed),
            nn.Tanh()
        )

        self.pro_diff_embed = nn.Parameter(torch.rand(pro_max, d))
        self.pro_diff = nn.Embedding(pro_max, 1)

        self.pro_linear = nn.Linear(d, d)
        self.skill_linear = nn.Linear(d, d)
        self.pro_change = nn.Linear(d, d)

        self.pro_guess = nn.Embedding(pro_max, 1)
        self.pro_divide = nn.Embedding(pro_max, 1)

        self.pro_ability = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.ReLU(),
            nn.Linear(d, 1)
        )

        self.obtain1_linear = nn.Linear(d, d)
        self.obtain2_linear = nn.Linear(d, d)

        self.pro_diff_judge = nn.Linear(d, 1)

        self.all_obtain = nn.Linear(d, d)

        self.skill_forget = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(d, d)
        )

        self.do_attn = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(d, 1)
        )

        self.predict_attn = nn.Linear(3 * d, d)

        self.dropout = nn.Dropout(p=p)

        # 【改进】更强的超图编码：多层 + 残差
        self.hgnn = HypergraphEncoder(embed, num_layers=2, dropout=p)

        # 【改进】用超图增强的静态 skill 表示去初始化动态 skill_state（可学习门控）
        self.skill_init_proj = nn.Linear(embed, state_embed)
        self.skill_init_gate = nn.Sequential(
            nn.Linear(embed + state_embed, state_embed),
            nn.Sigmoid()
        )

        # 【新增】超图-题目表征一致性约束（InfoNCE）
        # 训练时间敏感：默认使用更小的权重、更稳定的固定温度、更小的采样上限
        self.register_buffer('contrast_temp', torch.tensor(0.07))
        self.contrast_weight = 0.01
        self.contrast_sample_cap = 128
        # 只每隔 N 次 forward 计算一次对比损失（其余时间返回 0），减少开销且不需频繁调参
        self.contrast_every_n = 4
        self.register_buffer('_contrast_step', torch.tensor(0, dtype=torch.long))

        for m in self.modules():
            if isinstance(m, nn.Linear) or isinstance(m, nn.Embedding):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, last_problem, last_ans, next_problem, next_ans):

        device = last_problem.device

        seq = last_problem.shape[1]
        batch = last_problem.shape[0]

        pro2skill = glo.get_value('pro2skill')  # [pro_max, skill_max]

        pro_embed = self.pro_embed
        skill_embed = self.skill_embed

        # ==========================================
        # 使用 HGNN 做超图传播（题目-知识点二部超图）
        # ==========================================
        H = pro2skill.t()  # [skill_max, pro_max]
        current_skill_embed, hyper_problem_embed = self.hgnn(skill_embed, H)

        # hyper_problem_embed: [pro_max, embed]
        # 作为题目侧的结构增强表示（替换原先的均值 skill_mean）
        skill_mean = hyper_problem_embed

        # ==========================================
        # 【新增】超图-题目表征一致性：对齐 hyper_problem_embed 与 pro_embed
        # 只对 batch 中出现的题目计算，降低开销
        # 进一步：只每隔 N 次 forward 计算一次
        # ==========================================
        do_contrast = True
        n = int(getattr(self, 'contrast_every_n', 1))
        if n > 1:
            # buffer exists on the same device as model
            self._contrast_step += 1
            do_contrast = (int(self._contrast_step.item()) % n) == 0

        contrast_loss = pro_embed.new_tensor(0.0)
        if do_contrast:
            with torch.no_grad():
                probs_in_batch = torch.unique(torch.cat([last_problem.reshape(-1), next_problem.reshape(-1)], dim=0))
                probs_in_batch = probs_in_batch[probs_in_batch > 0]

            if probs_in_batch.numel() >= 2:
                cap = int(getattr(self, 'contrast_sample_cap', 256))
                if probs_in_batch.numel() > cap:
                    idx = torch.randperm(probs_in_batch.numel(), device=device)[:cap]
                    probs_in_batch = probs_in_batch[idx]

                z_p = F.embedding(probs_in_batch, pro_embed)
                z_h = F.embedding(probs_in_batch, hyper_problem_embed)

                z_p = F.normalize(z_p, dim=-1)
                z_h = F.normalize(z_h, dim=-1)

                tau = float(self.contrast_temp.item())
                tau = max(1e-3, tau)

                logits = torch.matmul(z_p, z_h.transpose(-1, -2)) / tau
                targets = torch.arange(logits.shape[0], device=device)

                loss_ph = F.cross_entropy(logits, targets)
                loss_hp = F.cross_entropy(logits.transpose(-1, -2), targets)
                w = float(getattr(self, 'contrast_weight', 0.0))
                contrast_loss = 0.5 * (loss_ph + loss_hp) * w

        # ==========================================
        # 原始的题目-知识点注意力（使用增强后的 skill embed）
        # ==========================================
        pro_idx = torch.arange(self.pro_max, device=device)
        _ = F.embedding(pro_idx, self.pro_diff_embed)  # kept (unused) for compatibility

        pro_diff = torch.sigmoid(self.pro_diff(pro_idx))  # [pro_max, 1]

        q_pro = self.pro_linear(pro_embed)
        #q_skill = self.skill_linear(current_skill_embed)
        q_skill = self.skill_linear(self.skill_embed)  # 使用原始静态特征计算 Key，保证寻址清晰

        attn = torch.matmul(q_pro, q_skill.transpose(-1, -2)) / math.sqrt(q_pro.shape[-1])
        neg_inf = torch.finfo(attn.dtype).min
        attn = torch.masked_fill(attn, pro2skill == 0, neg_inf)
        attn = torch.softmax(attn, dim=-1)
        skill_attn = torch.matmul(attn, current_skill_embed)  # [pro_max, d]

        now_embed = skill_attn + pro_diff * self.pro_change(skill_mean)
        pro_embed = self.dropout(now_embed)

        last_pro_rasch = F.embedding(last_problem, pro_embed)
        next_pro_rasch = F.embedding(next_problem, pro_embed)
        next_pro_guess = torch.sigmoid(self.pro_guess(next_problem))
        next_pro_divide = self.pro_divide(next_problem)

        next_X = next_pro_rasch + self.ans_embed(next_ans)

        last_all_time = torch.ones((batch), device=device).long()

        time_embed = self.time_state  # seq d
        all_gap_embed = F.embedding(last_all_time, time_embed)  # batch d

        res_p = []

        last_skill_time = torch.zeros((batch, self.skill_max), device=device).long()  # batch skill

        # 【改进】动态 skill_state 初始化：融合(原始参数)与(超图增强)两路信息
        base_skill_state = self.skill_state.unsqueeze(0).repeat(batch, 1, 1)  # [batch, skill, state_d]
        h_skill_state = self.skill_init_proj(current_skill_embed).unsqueeze(0).repeat(batch, 1, 1)
        gate = self.skill_init_gate(torch.cat([current_skill_embed.unsqueeze(0).repeat(batch, 1, 1), base_skill_state], dim=-1))
        skill_state = gate * h_skill_state + (1 - gate) * base_skill_state

        all_state = self.all_state.repeat(batch, 1)

        for now_step in range(seq):
            now_pro = next_problem[:, now_step]  # batch
            now_pro2skill = F.embedding(now_pro, pro2skill).unsqueeze(1)  # batch 1 skill

            now_pro_embed = next_pro_rasch[:, now_step]  # batch d

            f1 = now_pro_embed.unsqueeze(1)  # batch 1 d

            skill_time_gap = now_step - now_pro2skill.squeeze(1) * last_skill_time  # batch skill
            skill_time_gap_embed = F.embedding(skill_time_gap.long(), time_embed)  # batch skill d

            now_all_state = all_state  # batch d

            forget_now_all_state = now_all_state * self.all_forget(
                self.dropout(torch.cat([now_all_state, all_gap_embed], dim=-1)))

            effect_all_state = forget_now_all_state.unsqueeze(1).repeat(1, skill_state.shape[1], 1)

            skill_forget = torch.sigmoid(self.skill_forget(
                self.dropout(torch.cat([skill_state, skill_time_gap_embed, effect_all_state], dim=-1))))
            skill_forget = torch.masked_fill(skill_forget, now_pro2skill.transpose(-1, -2) == 0, 1)
            skill_state = skill_state * skill_forget

            now_pro_skill_attn = torch.matmul(f1, skill_state.transpose(-1, -2)) / f1.shape[-1]  # batch 1 skill
            neg_inf_step = torch.finfo(now_pro_skill_attn.dtype).min
            now_pro_skill_attn = torch.masked_fill(now_pro_skill_attn, now_pro2skill == 0, neg_inf_step)
            now_pro_skill_attn = torch.softmax(now_pro_skill_attn, dim=-1)

            now_need_state = torch.matmul(now_pro_skill_attn, skill_state).squeeze(1)  # batch d

            all_attn = torch.sigmoid(self.predict_attn(
                self.dropout(torch.cat([now_need_state, forget_now_all_state, now_pro_embed], dim=-1))))

            now_need_state = torch.cat([(1 - all_attn) * now_need_state, all_attn * forget_now_all_state], dim=-1)

            last_skill_time = torch.masked_fill(last_skill_time, now_pro2skill.squeeze(1) == 1, now_step)

            now_ability = torch.sigmoid(self.pro_ability(torch.cat([now_need_state, now_pro_embed], dim=-1)))
            now_diff = F.embedding(now_pro, pro_diff)

            # Emit logits for BCEWithLogitsLoss (metrics can apply sigmoid outside)
            now_output = 5 * (now_ability - now_diff)
            res_p.append(now_output.squeeze(-1))

            now_X = next_X[:, now_step]

            all_state = forget_now_all_state + torch.tanh(self.all_obtain(self.dropout(now_X))).squeeze(1)

            to_get = torch.tanh(self.now_obtain(self.dropout(now_X))).unsqueeze(1)

            f1 = to_get
            f2 = skill_state

            now_pro_skill_attn = torch.matmul(f1, f2.transpose(-1, -2)) / f1.shape[-1]
            neg_inf_step2 = torch.finfo(now_pro_skill_attn.dtype).min
            now_pro_skill_attn = torch.masked_fill(now_pro_skill_attn, now_pro2skill == 0, neg_inf_step2)
            now_pro_skill_attn = torch.softmax(now_pro_skill_attn, dim=-1)

            now_get = torch.matmul(now_pro_skill_attn.transpose(-1, -2), to_get)
            skill_state = skill_state + now_get

        P = torch.vstack(res_p).T
        return P, contrast_loss