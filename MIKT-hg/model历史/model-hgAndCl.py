import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import glo

# ==========================================
# 模块 1: 超图神经网络层 (HGNN Layer)
# ==========================================
class HGNNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.5, use_layernorm=True):
        super(HGNNLayer, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.theta = nn.Linear(in_dim, out_dim)
        self.use_layernorm = use_layernorm
        self.ln = nn.LayerNorm(out_dim) if use_layernorm else None

    def forward(self, x, H):
        """
        x: [N_skill, dim]
        H: [N_skill, N_problem] (关联矩阵)
        """
        # 1. 特征变换
        x = self.theta(self.dropout(x))

        # 2. 计算度矩阵 (动态计算，节省显存)
        # H 是稀疏的，sum 操作很快。 clamp_min 防止除以 0
        d_v = torch.sum(H, dim=1).clamp_min(1e-8)  # [N_skill]
        d_e = torch.sum(H, dim=0).clamp_min(1e-8)  # [N_problem]

        d_v_inv_sqrt = torch.pow(d_v, -0.5).view(-1, 1)
        d_e_inv = torch.pow(d_e, -1.0).view(-1, 1)

        # 3. Node -> Hyperedge (聚合: 生成结构视图)
        # 公式: Y = D_e^{-1} H^T D_v^{-1/2} X
        x_norm = x * d_v_inv_sqrt
        y = torch.matmul(H.t(), x_norm)  # [N_problem, dim]
        hyperedge_feature = y * d_e_inv

        # 4. Hyperedge -> Node (反馈: 增强知识点表示)
        # 公式: X_new = D_v^{-1/2} H Y
        z = torch.matmul(H, hyperedge_feature)
        node_feature = z * d_v_inv_sqrt

        if self.use_layernorm:
            node_feature = self.ln(node_feature)

        # 返回: [Updated Skills, Updated Problems]
        return node_feature, hyperedge_feature

class HypergraphEncoder(nn.Module):
    def __init__(self, dim, num_layers=1, dropout=0.4):
        super().__init__()
        # ASSIST12 比较稀疏，1层 HGNN 足够，多层容易过平滑
        self.layers = nn.ModuleList([
            HGNNLayer(dim, dim, dropout=dropout, use_layernorm=True)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, H):
        hyperedge_feature = None
        for layer in self.layers:
            x_new, hyperedge_feature = layer(x, H)
            # 残差连接 (Residual Connection) 防止梯度消失
            x = x + self.dropout(x_new)
        return x, hyperedge_feature

# ==========================================
# 模块 2: MIKT 主模型 (集成双视图对比)
# ==========================================
class MIKT(nn.Module):
    def __init__(self, skill_max, pro_max, embed, p):
        super(MIKT, self).__init__()

        self.skill_max = skill_max
        self.pro_max = pro_max

        # 基础 Embeddings (用于 Key 和 Input View)
        self.pro_embed = nn.Parameter(torch.rand(pro_max, embed))
        self.skill_embed = nn.Parameter(torch.rand(skill_max, embed))
        nn.init.xavier_uniform_(self.pro_embed)
        nn.init.xavier_uniform_(self.skill_embed)

        # 兼容性保留参数 (即使不用也不要删，防止加载旧权重报错)
        self.var = nn.Parameter(torch.rand(pro_max, embed))
        self.change = nn.Parameter(torch.rand(pro_max, 1))

        d = embed
        state_d = glo.get_value('state_d')
        max_seq = glo.get_value('max_seq')

        self.pos_embed = nn.Parameter(torch.rand(max_seq, embed))
        nn.init.xavier_uniform_(self.pos_embed)

        # 状态向量
        self.skill_state = nn.Parameter(torch.rand(skill_max, state_d))
        self.time_state = nn.Parameter(torch.rand(max_seq, state_d))
        self.all_state = nn.Parameter(torch.rand(1, state_d))

        # 核心门控网络
        self.all_forget = nn.Sequential(
            nn.Linear(2 * state_d, state_d), nn.ReLU(),
            nn.Linear(state_d, state_d), nn.Sigmoid()
        )
        self.skill_forget = nn.Sequential(
            nn.Linear(3 * d, d), nn.ReLU(),
            nn.Dropout(p), nn.Linear(d, d)
        )
        self.ans_embed = nn.Embedding(2, d)
        
        # 即使不用 LSTM 也要保留定义，保持模型结构一致性
        self.lstm = nn.LSTM(2 * d, d, batch_first=True)

        self.now_obtain = nn.Sequential(
            nn.Linear(d, state_d), nn.Tanh(),
            nn.Linear(state_d, state_d), nn.Tanh()
        )
        self.all_obtain = nn.Linear(d, d)

        # 预测层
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
        ) # 保留定义

        # Dropout
        self.dropout = nn.Dropout(p=p)

        # --- 创新模块：超图编码器 ---
        # 如果显存依然吃紧，可以把 dropout 调高一点
        self.hgnn = HypergraphEncoder(embed, num_layers=1, dropout=p)

        # --- 创新模块：对比学习配置 ---
        # 将温度稍微调大，使训练更“宽容”，减少梯度震荡
        self.register_buffer('contrast_temp', torch.tensor(0.1))
        # 将对比损失作为很弱的正则项，避免喧宾夺主
        self.contrast_weight = 0.005
        self.contrast_sample_cap = 256 # 【显存保护】每次最多采样对比 256 个题目
        
        # 初始化权重
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)) and hasattr(m, 'weight') and isinstance(getattr(m, 'weight', None), torch.Tensor):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, last_problem, last_ans, next_problem, next_ans):
        device = last_problem.device
        seq = last_problem.shape[1]
        batch = last_problem.shape[0]

        # 1. 准备图结构
        pro2skill = glo.get_value('pro2skill')  # [pro, skill]
        H = pro2skill.t()                       # [skill, pro]

        # 2. 超图前向传播 (获取双视图特征)
        # current_skill_embed: HGNN增强后的知识点特征 (用于 Value)
        # hyper_problem_embed: HGNN提取的题目结构特征 (视图 A)
        current_skill_embed, hyper_problem_embed = self.hgnn(self.skill_embed, H)

        # 3. 增强题目表示 (Structure-Enhanced Representation)
        # 强残差连接：允许模型退化回“原始题目 embedding”，避免 HGNN 噪声拖累主任务
        # hyper_problem_embed: 图结构视图
        skill_mean = self.pro_embed + 0.5 * hyper_problem_embed

        # ======================================================
        # 4. 双视图对比学习 (Dual-View Contrastive Learning)
        # ======================================================
        contrast_loss = torch.tensor(0.0, device=device)
        
        # 仅在训练阶段且 batch 内题目足够多时计算
        if self.training:
            # 提取当前 batch 涉及的所有题目 ID (去重)
            flat_probs = torch.cat([last_problem.view(-1), next_problem.view(-1)])
            unique_probs = torch.unique(flat_probs)
            unique_probs = unique_probs[unique_probs > 0] # 去除 padding 0

            # 【显存保护】限制采样数量
            # 如果 batch 里的题目种类超过 cap，随机采样 cap 个来算 loss
            if len(unique_probs) > self.contrast_sample_cap:
                perm = torch.randperm(len(unique_probs), device=device)[:self.contrast_sample_cap]
                unique_probs = unique_probs[perm]

            if len(unique_probs) > 1:
                # 视图 A (Structure View): 来自 HGNN
                view_struct = F.embedding(unique_probs, hyper_problem_embed) 
                # 视图 B (Input View): 来自原始 Embedding
                view_input = F.embedding(unique_probs, self.pro_embed)

                # 归一化
                view_struct = F.normalize(view_struct, dim=1)
                view_input = F.normalize(view_input, dim=1)

                # InfoNCE Loss
                logits = torch.matmul(view_struct, view_input.t()) / self.contrast_temp
                labels = torch.arange(len(unique_probs), device=device)
                
                loss_1 = F.cross_entropy(logits, labels)
                loss_2 = F.cross_entropy(logits.t(), labels)
                contrast_loss = (loss_1 + loss_2) * 0.5 * self.contrast_weight

        # ======================================================
        # 5. MIKT 主流程 (含 Attention 修复)
        # ======================================================
        pro_idx = torch.arange(self.pro_max, device=device)
        pro_diff = torch.sigmoid(self.pro_diff(pro_idx))

        # --- Attention 修复 (关键步骤) ---
        q_pro = self.pro_linear(self.pro_embed)
        
        # [Key]: 使用原始静态特征，保证 Attention 寻址清晰
        q_skill_static = self.skill_linear(self.skill_embed) 
        
        attn = torch.matmul(q_pro, q_skill_static.transpose(-1, -2)) / math.sqrt(q_pro.shape[-1])
        neg_inf = torch.finfo(attn.dtype).min
        attn = torch.masked_fill(attn, pro2skill == 0, neg_inf)
        attn = torch.softmax(attn, dim=-1)
        
        # [Value]: 使用 HGNN 增强后的动态特征，传递上下文信息
        skill_attn = torch.matmul(attn, current_skill_embed) 
        # -------------------------------

        # 融合难度信息
        now_embed = skill_attn + pro_diff * self.pro_change(skill_mean)
        pro_embed = self.dropout(now_embed)

        # 序列输入准备
        last_pro_rasch = F.embedding(last_problem, pro_embed)
        next_pro_rasch = F.embedding(next_problem, pro_embed)
        next_pro_guess = torch.sigmoid(self.pro_guess(next_problem))
        next_pro_divide = self.pro_divide(next_problem)
        next_pro_diff = F.embedding(next_problem, pro_diff)

        # 交互向量 (Question + Answer)
        next_X = next_pro_rasch + self.ans_embed(next_ans)

        # 状态初始化
        time_embed = self.time_state
        last_all_time = torch.ones((batch), device=device).long()
        all_gap_embed = F.embedding(last_all_time, time_embed)
        
        last_skill_time = torch.zeros((batch, self.skill_max), device=device).long()
        
        # [内存优化] 使用简单初始化，避免复杂梯度图
        skill_state = self.skill_state.unsqueeze(0).repeat(batch, 1, 1)
        all_state = self.all_state.repeat(batch, 1)

        res_p = []

        # 时间步循环
        for now_step in range(seq):
            now_pro = next_problem[:, now_step]
            now_pro2skill = F.embedding(now_pro, pro2skill).unsqueeze(1) # [batch, 1, skill]
            now_pro_embed = next_pro_rasch[:, now_step]

            # 1. 技能状态遗忘与更新 (Skill State Forget)
            skill_time_gap = now_step - now_pro2skill.squeeze(1) * last_skill_time
            skill_time_gap_embed = F.embedding(skill_time_gap.long(), time_embed)

            # 更新 last_skill_time
            last_skill_time = torch.masked_fill(last_skill_time, now_pro2skill.squeeze(1) == 1, now_step)

            # 计算遗忘门
            now_all_state = all_state
            forget_now_all_state = now_all_state * self.all_forget(
                self.dropout(torch.cat([now_all_state, all_gap_embed], dim=-1)))
            
            effect_all_state = forget_now_all_state.unsqueeze(1).repeat(1, skill_state.shape[1], 1)
            
            skill_forget_gate = torch.sigmoid(self.skill_forget(
                self.dropout(torch.cat([skill_state, skill_time_gap_embed, effect_all_state], dim=-1))))
            
            # 仅对相关技能应用遗忘
            skill_forget_gate = torch.masked_fill(skill_forget_gate, now_pro2skill.transpose(-1, -2) == 0, 1)
            skill_state = skill_state * skill_forget_gate

            # 2. 预测 (Prediction)
            f1 = now_pro_embed.unsqueeze(1) # Query
            # Key = skill_state
            now_pro_skill_attn = torch.matmul(f1, skill_state.transpose(-1, -2)) / f1.shape[-1]
            neg_inf_step = torch.finfo(now_pro_skill_attn.dtype).min
            now_pro_skill_attn = torch.masked_fill(now_pro_skill_attn, now_pro2skill == 0, neg_inf_step)
            now_pro_skill_attn = torch.softmax(now_pro_skill_attn, dim=-1)

            # Read Memory
            now_need_state = torch.matmul(now_pro_skill_attn, skill_state).squeeze(1)

            # Fusion with Global State
            all_attn = torch.sigmoid(self.predict_attn(
                self.dropout(torch.cat([now_need_state, forget_now_all_state, now_pro_embed], dim=-1))))
            final_state = torch.cat([(1 - all_attn) * now_need_state, all_attn * forget_now_all_state], dim=-1)

            # IRT Prediction
            now_ability = torch.sigmoid(self.pro_ability(torch.cat([final_state, now_pro_embed], dim=-1)))
            now_diff_val = next_pro_diff[:, now_step]
            
            # Emit logits for BCEWithLogitsLoss (restore discrimination)
            now_output = 5.0 * (now_ability - now_diff_val)
            res_p.append(now_output.squeeze(-1))

            # 3. 状态更新 (State Update with Answer)
            now_X = next_X[:, now_step]
            
            # Update Global State
            all_state = forget_now_all_state + torch.tanh(self.all_obtain(self.dropout(now_X))).squeeze(1)
            
            # Update Skill State
            to_get = torch.tanh(self.now_obtain(self.dropout(now_X))).unsqueeze(1)
            
            # Write Attention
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