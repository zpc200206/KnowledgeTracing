import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import glo
import os

# ==========================================
# 模块 1: 超图神经网络层 (保持不变，但建议 Dropout 设大点)
# ==========================================
class HGNNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.5, use_layernorm=True, simcl_dropout: float = 0.1):
        super(HGNNLayer, self).__init__()
        self.dropout = nn.Dropout(dropout)
        # SimGCL-specific output dropout (kept small to avoid destroying semantics)
        self.simcl_dropout = nn.Dropout(simcl_dropout)
        self.theta = nn.Linear(in_dim, out_dim)
        self.use_layernorm = use_layernorm
        self.ln = nn.LayerNorm(out_dim) if use_layernorm else None

    def forward(self, x, H):
        # 1. 特征变换
        x = self.theta(self.dropout(x))

        # 2. 计算度矩阵
        d_v = torch.sum(H, dim=1).clamp_min(1e-8)
        d_e = torch.sum(H, dim=0).clamp_min(1e-8)

        d_v_inv_sqrt = torch.pow(d_v, -0.5).view(-1, 1)
        d_e_inv = torch.pow(d_e, -1.0).view(-1, 1)

        # 3. Node -> Hyperedge
        x_norm = x * d_v_inv_sqrt
        y = torch.matmul(H.t(), x_norm)
        hyperedge_feature = y * d_e_inv
        # add stochasticity on hyperedge features for SimGCL drop-view
        hyperedge_feature = self.simcl_dropout(hyperedge_feature)

        # 4. Hyperedge -> Node
        z = torch.matmul(H, hyperedge_feature)
        node_feature = z * d_v_inv_sqrt

        if self.use_layernorm:
            node_feature = self.ln(node_feature)

        # add stochasticity on node features for SimGCL drop-view
        node_feature = self.simcl_dropout(node_feature)

        return node_feature, hyperedge_feature

class HypergraphEncoder(nn.Module):
    def __init__(self, dim, num_layers=1, dropout=0.4, simcl_dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            HGNNLayer(dim, dim, dropout=dropout, use_layernorm=True, simcl_dropout=simcl_dropout)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, H):
        hyperedge_feature = None
        for layer in self.layers:
            x_new, hyperedge_feature = layer(x, H)
            x = x + self.dropout(x_new) # 残差连接
        return x, hyperedge_feature

# ==========================================
# 模块 2: MIKT 主模型 (修复版 v2)
# ==========================================
class MIKT(nn.Module):
    def __init__(self, skill_max, pro_max, embed, p):
        super(MIKT, self).__init__()

        self.skill_max = skill_max
        self.pro_max = pro_max

        # 基础 Embeddings
        self.pro_embed = nn.Parameter(torch.rand(pro_max, embed))
        self.skill_embed = nn.Parameter(torch.rand(skill_max, embed))
        nn.init.xavier_uniform_(self.pro_embed)
        nn.init.xavier_uniform_(self.skill_embed)

        # 兼容性保留
        self.var = nn.Parameter(torch.rand(pro_max, embed))
        self.change = nn.Parameter(torch.rand(pro_max, 1))

        d = embed
        state_d = glo.get_value('state_d')
        max_seq = glo.get_value('max_seq')

        self.pos_embed = nn.Parameter(torch.rand(max_seq, embed))
        nn.init.xavier_uniform_(self.pos_embed)

        self.skill_state = nn.Parameter(torch.rand(skill_max, state_d))
        self.time_state = nn.Parameter(torch.rand(max_seq, state_d))
        self.all_state = nn.Parameter(torch.rand(1, state_d))

        self.all_forget = nn.Sequential(
            nn.Linear(2 * state_d, state_d), nn.ReLU(),
            nn.Linear(state_d, state_d), nn.Sigmoid()
        )
        self.skill_forget = nn.Sequential(
            nn.Linear(3 * d, d), nn.ReLU(),
            nn.Dropout(p), nn.Linear(d, d)
        )
        self.ans_embed = nn.Embedding(2, d)
        self.lstm = nn.LSTM(2 * d, d, batch_first=True)

        self.now_obtain = nn.Sequential(
            nn.Linear(d, state_d), nn.Tanh(),
            nn.Linear(state_d, state_d), nn.Tanh()
        )
        self.all_obtain = nn.Linear(d, d)

        self.pro_diff_embed = nn.Parameter(torch.rand(pro_max, d))
        self.pro_diff = nn.Embedding(pro_max, 1)
        self.pro_guess = nn.Embedding(pro_max, 1)
        self.pro_divide = nn.Embedding(pro_max, 1)
        
        self.pro_linear = nn.Linear(d, d)
        self.skill_linear = nn.Linear(d, d)
        self.pro_change = nn.Linear(d, d)
        self.pro_ability = nn.Sequential(
            nn.Linear(3 * d, d), nn.ReLU(), nn.Linear(d, 1)
        )
        self.predict_attn = nn.Linear(3 * d, d)
        self.do_attn = nn.Sequential(
            nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(p), nn.Linear(d, 1)
        )

        self.dropout = nn.Dropout(p=p)

        # Fixed logit scale (IRT-like discrimination). Keeping this constant avoids
        # weight_decay pulling it toward 0 and stabilizes early training.
        self.logit_scale = 5.0

        # --- 修改 1: 保持 1 层 HGNN，但注意 main.py 里的 p 不要太小 ---
        # Upgrade HGNN depth to capture higher-order co-occurrence
        self.hgnn = HypergraphEncoder(embed, num_layers=2, dropout=p)

        # --- 修改 2: 轻量开启对比学习 ---
        # Contrastive learning (SimGCL): self-contrast between two stochastic HGNN views
        # Allow overriding from glo for quick sweeps (e.g., 0.002/0.005/0.01)
        self.contrast_weight = float(glo.get_value('contrast_weight')) if glo.get_value('contrast_weight') is not None else 0.005
        self.contrast_sample_cap = int(glo.get_value('contrast_sample_cap')) if glo.get_value('contrast_sample_cap') is not None else 512
        self.register_buffer('contrast_temp', torch.tensor(float(glo.get_value('contrast_temp')) if glo.get_value('contrast_temp') is not None else 0.1))
        
        # Learnable fusion gate for adaptive blending of baseline and hypergraph features
        self.fusion_gate = nn.Linear(embed * 2, 1)

        # Gate regularization to avoid collapsing to alpha≈1 (i.e., ignoring HGNN).
        # Mean-target constraint is more directional than entropy regularization.
        # Can be overridden via glo:
        #   glo.set_value('gate_reg_weight', 1e-2)
        #   glo.set_value('gate_reg_target', 0.7)
        self.gate_reg_weight = float(glo.get_value('gate_reg_weight', 1e-2))
        self.gate_reg_target = float(glo.get_value('gate_reg_target', 0.7))

        # ------------------------------
        # Q-Q co-occurrence TopK graph (context proxy)
        # ------------------------------
        # This is a lightweight way to inject sequence (student) context into a static graph.
        # If the graph file is missing, it gracefully degrades.
        self.qq_gamma = float(glo.get_value('qq_gamma', 0.2))
        # Injection mode:
        #  - 'attn_only': only affects q_pro (attention query)
        #  - 'attn+seq' : affects q_pro and also the sequence input (now_embed)
        self.qq_inject_mode = str(glo.get_value('qq_inject_mode', 'attn_only'))

        qq_default_path = os.path.join('data', 'assist12', 'pro_qq_topk.pt')
        qq_path = str(glo.get_value('qq_graph_path', qq_default_path))

        self.register_buffer('qq_topk_idx', None)
        self.register_buffer('qq_topk_w', None)
        self.qq_enabled = False

        try:
            if os.path.exists(qq_path):
                payload = torch.load(qq_path, map_location='cpu')
                if isinstance(payload, dict) and 'topk_idx' in payload and 'topk_w' in payload:
                    idx = payload['topk_idx']
                    w = payload['topk_w']
                    if idx.dim() == 2 and w.dim() == 2 and idx.shape == w.shape:
                        # Ensure shapes match current pro_max (crop/pad). This avoids crashing if pro_max differs.
                        K = idx.shape[1]
                        if idx.shape[0] >= pro_max:
                            idx = idx[:pro_max]
                            w = w[:pro_max]
                        else:
                            pad_n = pro_max - idx.shape[0]
                            idx = torch.cat([idx, torch.zeros((pad_n, K), dtype=idx.dtype)], dim=0)
                            w = torch.cat([w, torch.zeros((pad_n, K), dtype=w.dtype)], dim=0)

                        self.qq_topk_idx = idx.long()
                        self.qq_topk_w = w.float()
                        self.qq_enabled = True
        except Exception:
            self.qq_enabled = False

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)) and hasattr(m, 'weight'):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, last_problem, last_ans, next_problem, next_ans):
        device = last_problem.device
        seq = last_problem.shape[1]
        batch = last_problem.shape[0]

        # DataLoader pads problem ids with -1. torch.nn.functional.embedding does not accept -1,
        # so we clamp to 0 for safe lookup and rely on the provided mask in run.py to ignore pads.
        last_problem_safe = last_problem.clamp_min(0)
        next_problem_safe = next_problem.clamp_min(0)

        pro2skill = glo.get_value('pro2skill')
        H = pro2skill.t()

        # 1) HGNN forward (view1)
        current_skill_embed, hyper_problem_embed = self.hgnn(self.skill_embed, H)

        # Stable baseline skill mean (pro2skill-weighted mean)
        dv = torch.sum(pro2skill, dim=-1, keepdims=True).clamp_min(1e-8)
        skill_mean_base = torch.matmul(pro2skill, self.skill_embed) / dv  # [pro, d]

        # 2) Learnable gated fusion: alpha in (0,1)
        fusion_input = torch.cat([skill_mean_base, hyper_problem_embed], dim=-1)
        alpha = torch.sigmoid(self.fusion_gate(fusion_input))
        skill_mean = alpha * skill_mean_base + (1 - alpha) * hyper_problem_embed

        # Gate regularization (mean-target): keep average alpha near target
        # to prevent the model from trivially collapsing to alpha≈1.
        alpha_mean = alpha.mean()
        gate_loss = self.gate_reg_weight * F.relu(alpha_mean - self.gate_reg_target).pow(2)

        # 3) SimGCL contrastive learning: second stochastic HGNN pass (view2)
        contrast_loss = torch.tensor(0.0, device=device)
        if self.training and self.contrast_weight > 1e-9:
            # second view (dropout gives another augmentation)
            _, hyper_problem_embed_2 = self.hgnn(self.skill_embed, H)

            flat_probs = torch.cat([last_problem.view(-1), next_problem.view(-1)])
            unique_probs = torch.unique(flat_probs)
            unique_probs = unique_probs[unique_probs > 0]

            if len(unique_probs) > self.contrast_sample_cap:
                perm = torch.randperm(len(unique_probs), device=device)[:self.contrast_sample_cap]
                unique_probs = unique_probs[perm]

            if len(unique_probs) > 1:
                v1 = F.embedding(unique_probs, hyper_problem_embed)
                v2 = F.embedding(unique_probs, hyper_problem_embed_2)

                v1 = F.normalize(v1, dim=1)
                v2 = F.normalize(v2, dim=1)

                sim_matrix = torch.matmul(v1, v2.t()) / self.contrast_temp
                labels = torch.arange(len(unique_probs), device=device)

                # symmetric SimGCL objective (like SimCLR): v1->v2 and v2->v1
                loss_12 = F.cross_entropy(sim_matrix, labels)
                loss_21 = F.cross_entropy(sim_matrix.t(), labels)
                contrast_loss = 0.5 * (loss_12 + loss_21) * self.contrast_weight

        # Add gate regularization into auxiliary loss channel (keeps run.py unchanged)
        contrast_loss = contrast_loss + gate_loss

        # 3. MIKT 主流程
        pro_idx = torch.arange(self.pro_max, device=device)
        pro_diff = torch.sigmoid(self.pro_diff(pro_idx))

        # ------------------------------
        # Inject Q-Q context into problem queries (lightweight residual)
        # q_pro = W * (pro_embed + gamma * qq_context)
        # ------------------------------
        qq_residual = None  # [pro, d]
        if self.qq_enabled and self.qq_topk_idx is not None and self.qq_topk_w is not None and self.qq_gamma > 1e-12:
            neigh_idx = self.qq_topk_idx.to(device)
            neigh_w = self.qq_topk_w.to(device)
            neigh_emb = self.pro_embed[neigh_idx]  # [pro, K, d]
            qq_ctx = (neigh_emb * neigh_w.unsqueeze(-1)).sum(dim=1)  # [pro, d]
            qq_residual = self.qq_gamma * qq_ctx
            q_pro = self.pro_linear(self.pro_embed + qq_residual)
        else:
            q_pro = self.pro_linear(self.pro_embed)

        # Key: 保持使用静态 skill_embed，保证寻址稳定
        q_skill_static = self.skill_linear(self.skill_embed) 
        
        attn = torch.matmul(q_pro, q_skill_static.transpose(-1, -2)) / math.sqrt(q_pro.shape[-1])
        neg_inf = torch.finfo(attn.dtype).min
        attn = torch.masked_fill(attn, pro2skill == 0, neg_inf)
        attn = torch.softmax(attn, dim=-1)
        
        # Value: mix static skill embeddings with a small dynamic HGNN component
        mixed_skill_embed = self.skill_embed + 0.1 * current_skill_embed
        skill_attn = torch.matmul(attn, mixed_skill_embed)

        now_embed = skill_attn + pro_diff * self.pro_change(skill_mean)

        # [NEW] optional sequence injection: ensure QQ context flows into the state-update input
        # This is the key fix suggested by the expert (GKT/AKT-style): context must enter x_t.
        if self.qq_inject_mode in ('attn+seq', 'seq') and qq_residual is not None:
            now_embed = now_embed + qq_residual

        pro_embed = self.dropout(now_embed)

        last_pro_rasch = F.embedding(last_problem_safe, pro_embed)
        next_pro_rasch = F.embedding(next_problem_safe, pro_embed)
        next_pro_diff = F.embedding(next_problem_safe, pro_diff)

        next_X = next_pro_rasch + self.ans_embed(next_ans)

        time_embed = self.time_state
        last_all_time = torch.ones((batch), device=device).long()
        all_gap_embed = F.embedding(last_all_time, time_embed)
        
        last_skill_time = torch.zeros((batch, self.skill_max), device=device).long()
        
        skill_state = self.skill_state.unsqueeze(0).repeat(batch, 1, 1)
        all_state = self.all_state.repeat(batch, 1)

        res_p = []

        for now_step in range(seq):
            now_pro = next_problem_safe[:, now_step]
            now_pro2skill = F.embedding(now_pro, pro2skill).unsqueeze(1)
            now_pro_embed = next_pro_rasch[:, now_step]

            # Skill State Forget
            skill_time_gap = now_step - now_pro2skill.squeeze(1) * last_skill_time
            skill_time_gap_embed = F.embedding(skill_time_gap.long(), time_embed)

            last_skill_time = torch.masked_fill(last_skill_time, now_pro2skill.squeeze(1) == 1, now_step)

            now_all_state = all_state
            forget_now_all_state = now_all_state * self.all_forget(
                self.dropout(torch.cat([now_all_state, all_gap_embed], dim=-1)))
            
            effect_all_state = forget_now_all_state.unsqueeze(1).repeat(1, skill_state.shape[1], 1)
            
            skill_forget_gate = torch.sigmoid(self.skill_forget(
                self.dropout(torch.cat([skill_state, skill_time_gap_embed, effect_all_state], dim=-1))))
            
            skill_forget_gate = torch.masked_fill(skill_forget_gate, now_pro2skill.transpose(-1, -2) == 0, 1)
            skill_state = skill_state * skill_forget_gate

            # Prediction
            f1 = now_pro_embed.unsqueeze(1)
            now_pro_skill_attn = torch.matmul(f1, skill_state.transpose(-1, -2)) / f1.shape[-1]
            neg_inf_step = torch.finfo(now_pro_skill_attn.dtype).min
            now_pro_skill_attn = torch.masked_fill(now_pro_skill_attn, now_pro2skill == 0, neg_inf_step)
            now_pro_skill_attn = torch.softmax(now_pro_skill_attn, dim=-1)

            now_need_state = torch.matmul(now_pro_skill_attn, skill_state).squeeze(1)

            all_attn = torch.sigmoid(self.predict_attn(
                self.dropout(torch.cat([now_need_state, forget_now_all_state, now_pro_embed], dim=-1))))
            final_state = torch.cat([(1 - all_attn) * now_need_state, all_attn * forget_now_all_state], dim=-1)

            now_ability = torch.sigmoid(self.pro_ability(torch.cat([final_state, now_pro_embed], dim=-1)))
            now_diff_val = next_pro_diff[:, now_step]

            # Emit logits for BCEWithLogitsLoss
            now_output = self.logit_scale * (now_ability - now_diff_val)
            res_p.append(now_output.squeeze(-1))

            # State Update
            now_X = next_X[:, now_step]
            
            all_state = forget_now_all_state + torch.tanh(self.all_obtain(self.dropout(now_X))).squeeze(1)
            
            to_get = torch.tanh(self.now_obtain(self.dropout(now_X))).unsqueeze(1)
            
            f1_update = to_get
            f2_update = skill_state
            
            update_attn = torch.matmul(f1_update, f2_update.transpose(-1, -2)) / f1_update.shape[-1]
            neg_inf_step2 = torch.finfo(update_attn.dtype).min
            update_attn = torch.masked_fill(update_attn, now_pro2skill == 0, neg_inf_step2)
            update_attn = torch.softmax(update_attn, dim=-1)
            
            now_get = torch.matmul(update_attn.transpose(-1, -2), to_get)
            skill_state = skill_state + now_get

        P = torch.vstack(res_p).T

        return P, contrast_loss