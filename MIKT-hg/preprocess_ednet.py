import pandas as pd
import numpy as np
import os
import glob
from tqdm import tqdm

# ================= 配置区域 =================
# EdNet-KT1 原始数据目录
INPUT_DIR = 'data/ednet/EdNet-KT1/KT1'
# EdNet 题目元数据
CONTENT_FILE = 'data/ednet/EdNet-Contents/contents/questions.csv'
# 处理后的输出目录
OUTPUT_DIR = 'data/ednet'

MIN_SEQ_LEN = 3    # 丢弃做题过少的学生
MAX_SEQ_LEN = 200  # 截断过长的序列 (防止显存溢出)

# 对标 MIKT 论文设置：随机抽取 5000 名学生
TARGET_USER_COUNT = 5000 
# ===========================================

def ensure_dir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

def preprocess():
    ensure_dir(OUTPUT_DIR)

    # 路径校验
    if not os.path.exists(CONTENT_FILE):
        raise FileNotFoundError(f"Cannot find CONTENT_FILE: {CONTENT_FILE}")
    if not os.path.exists(INPUT_DIR):
        raise FileNotFoundError(f"Cannot find INPUT_DIR: {INPUT_DIR}")
    
    # 1. 加载题目元数据并建立映射
    print("Step 1: Loading question metadata and building ID mappings...")
    content_df = pd.read_csv(CONTENT_FILE, low_memory=False)
    content_df['tags'] = content_df['tags'].fillna("-1")
    
    # 题目和知识点的 0-based 连续编码
    raw_qids = sorted(content_df['question_id'].unique())
    qid2id = {raw: i for i, raw in enumerate(raw_qids)}
    
    skill_set = set()
    for tags in content_df['tags']:
        for t in str(tags).split(';'):
            skill_set.add(t)
    all_skills = sorted(list(skill_set))
    sid2id = {raw: i for i, raw in enumerate(all_skills)}
    
    q_info = {}
    for _, row in content_df.iterrows():
        q_info[row['question_id']] = {
            'correct': str(row['correct_answer']).strip().lower(),
            'new_id': qid2id[row['question_id']],
            'new_skills': [sid2id[t] for t in str(row['tags']).split(';')]
        }

    # 2. 获取并采样 5000 名学生 (对标 MIKT 论文)
    user_files = glob.glob(os.path.join(INPUT_DIR, "*.csv"))
    if len(user_files) > TARGET_USER_COUNT:
        np.random.seed(42) # 固定种子确保实验可复现
        user_files = np.random.choice(user_files, TARGET_USER_COUNT, replace=False)
    print(f"Step 2: Processing {len(user_files)} sampled user sessions...")

    all_sequences = []
    
    # 3. 遍历用户提取序列
    for fpath in tqdm(user_files):
        df = pd.read_csv(fpath)
        df = df[df['question_id'].isin(q_info)].copy()
        
        if len(df) < MIN_SEQ_LEN:
            continue

        df.sort_values('timestamp', inplace=True)
        p_seq, s_seq, c_seq = [], [], []
        
        for _, row in df.iterrows():
            info = q_info[row['question_id']]
            # 计算真实正确性
            is_correct = 1 if str(row['user_answer']).strip().lower() == info['correct'] else 0
            
            p_seq.append(str(info['new_id']))
            s_seq.append(str(info['new_skills'][0]))
            c_seq.append(str(is_correct))
            
            if len(p_seq) >= MAX_SEQ_LEN:
                break

        all_sequences.append((p_seq, s_seq, c_seq))

    # 4. 生成 ques_skill.csv
    print("Step 3: Generating ques_skill.csv...")
    with open(os.path.join(OUTPUT_DIR, 'ques_skill.csv'), 'w') as f:
        f.write('ques,skill\n')
        for raw_qid, info in q_info.items():
            for sid in info['new_skills']:
                f.write(f"{info['new_id']},{sid}\n")

    # 5. 划分数据集并保存 (80% Train, 20% Test)
    print("Step 4: Splitting and saving sequences...")
    np.random.shuffle(all_sequences)
    split_idx = int(len(all_sequences) * 0.8)
    
    def save_files(data, prefix):
        q_path = os.path.join(OUTPUT_DIR, f'ednet_{prefix}_question.txt')
        s_path = os.path.join(OUTPUT_DIR, f'ednet_{prefix}_skill.txt')
        with open(q_path, 'w') as fq, open(s_path, 'w') as fs:
            for p, s, c in data:
                fq.write(f"{len(p)}\n{','.join(p)}\n{','.join(c)}\n")
                fs.write(f"{len(s)}\n{','.join(s)}\n{','.join(c)}\n")

    save_files(all_sequences[:split_idx], 'train')
    save_files(all_sequences[split_idx:], 'test')

    print(f"\nSuccessfully processed EdNet sampled subset!")
    print(f"- Max Question ID: {len(raw_qids) - 1}")
    print(f"- Max Skill ID: {len(all_skills) - 1}")

if __name__ == "__main__":
    preprocess()