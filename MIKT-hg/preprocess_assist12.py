import pandas as pd
import numpy as np
import os
import tqdm

# ================= 配置区域 =================
# 输入文件名 (请确保该文件在当前目录下)
DATA_FILE_NAME = '2012-2013-data-with-predictions-4-final.csv'

# 输出目录：生成 assist09 风格的数据集文件
# （不会覆盖原 data/assist12，方便对比）
OUTPUT_DIR = 'data/assist12_sample5000'

# 最小序列长度 (做题少于这个数的学生会被丢弃)
MIN_SEQ_LEN = 3

# 从 assist12 中抽取的学生数量
SAMPLE_USERS = 5000

# 抽样随机种子（保证可复现）
SAMPLE_SEED = 42
# ===========================================

def save_list(list_to_save, file_path):
    with open(file_path, 'w') as f:
        f.write(str(list_to_save))

def save_dict(dict_to_save, file_path):
    with open(file_path, 'w') as f:
        f.write(str(dict_to_save))

def ensure_dir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

def preprocess():
    ensure_dir(OUTPUT_DIR)

    print(f"Loading raw data from {DATA_FILE_NAME}...")

    # 尝试读取
    try:
        # 这里的 encoding 设为 ISO-8859-1 是为了防止特殊字符报错
        df = pd.read_csv(DATA_FILE_NAME, encoding='ISO-8859-1', low_memory=False)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    # 1. 统一列名 (Rename)
    print("Standardizing column names...")

    rename_map = {
        'user_id': 'user_id',
        'problem_id': 'problem_id',
        'correct': 'correct',
        'start_time': 'start_time',
        'skill': 'skill_name',
        'skill_id': 'skill_name'
    }
    df.rename(columns=rename_map, inplace=True)

    # 2. 【核心修复】处理重复列名
    df = df.loc[:, ~df.columns.duplicated()]

    # 3. 筛选需要的列
    required_cols = ['user_id', 'problem_id', 'skill_name', 'correct', 'start_time']

    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        print(f"Error: Missing columns in CSV: {missing_cols}")
        print("Available columns:", df.columns.tolist())
        return

    df = df[required_cols]

    # 4. 防止 'skill_name' 依然是 DataFrame
    if isinstance(df['skill_name'], pd.DataFrame):
        print("Warning: 'skill_name' is still a DataFrame. Forcing selection of first column.")
        df['skill_name'] = df['skill_name'].iloc[:, 0]

    print(f"Original records: {len(df)}")

    # 5. 去除空知识点
    df.dropna(subset=['skill_name'], inplace=True)
    print(f"After removing empty skills: {len(df)}")

    # 6. 聚合序列 (Aggregating)
    print("Aggregating sequences...")
    df_unique = df.groupby(['user_id', 'problem_id', 'start_time'], as_index=False)[['correct', 'skill_name']].first()
    print(f"Unique interaction sequences: {len(df_unique)}")

    # 7. 时间排序
    print("Sorting by time...")
    try:
        df_unique['start_time'] = pd.to_datetime(df_unique['start_time'])
    except Exception:
        print("Warning: Could not parse dates. Using string sort (might be inaccurate).")

    df_unique.sort_values(by=['user_id', 'start_time'], inplace=True)

    # 8. 过滤短序列学生，并从中抽样 5000 名学生
    print("Filtering users by MIN_SEQ_LEN and sampling users...")
    user_counts = df_unique.groupby('user_id').size()
    eligible_users = user_counts[user_counts >= MIN_SEQ_LEN].index.to_numpy()

    if len(eligible_users) == 0:
        print("Error: No eligible users found after MIN_SEQ_LEN filtering.")
        return

    rng = np.random.default_rng(SAMPLE_SEED)
    if len(eligible_users) <= SAMPLE_USERS:
        sampled_users = eligible_users
        print(f"Eligible users ({len(eligible_users)}) <= SAMPLE_USERS ({SAMPLE_USERS}); using all eligible users.")
    else:
        sampled_users = rng.choice(eligible_users, size=SAMPLE_USERS, replace=False)
        print(f"Sampled users: {len(sampled_users)} / {len(eligible_users)} eligible")

    df_unique = df_unique[df_unique['user_id'].isin(sampled_users)].copy()

    # 9. 构建 Question-Skill 映射（基于抽样后的子集）
    print("Building Question-Skill mapping (sampled subset)...")
    prob_skill_map = df_unique.groupby('problem_id')['skill_name'].apply(set).to_dict()

    # 10. 编码 (Encoding) —— 在抽样子集上重新编码，保证 ID 连续
    print("Encoding Users, Problems, and Skills...")

    users = df_unique['user_id'].unique()
    user2id = {u: i for i, u in enumerate(users)}
    df_unique['user_id'] = df_unique['user_id'].map(user2id)

    problems = df_unique['problem_id'].unique()
    prob2id = {p: i for i, p in enumerate(problems)}
    df_unique['problem_id'] = df_unique['problem_id'].map(prob2id)

    all_skills = df_unique['skill_name'].unique()
    skill2id = {s: i for i, s in enumerate(all_skills)}
    df_unique['skill_name'] = df_unique['skill_name'].map(skill2id)

    encode_dir = os.path.join(OUTPUT_DIR, 'encode')
    ensure_dir(encode_dir)
    save_dict(prob2id, os.path.join(encode_dir, 'prob_id_dict.txt'))
    save_dict(skill2id, os.path.join(encode_dir, 'skill_id_dict.txt'))

    print(f"Num Users (sampled): {len(users)}")
    print(f"Num Problems (sampled): {len(problems)}")
    print(f"Num Skills (sampled): {len(all_skills)}")

    # 11. 生成 ques_skill.csv（基于抽样子集）
    print("Generating graph file: ques_skill.csv ...")
    with open(os.path.join(OUTPUT_DIR, 'ques_skill.csv'), 'w') as f:
        f.write('ques,skill\n')
        for raw_prob, raw_skills in prob_skill_map.items():
            if raw_prob in prob2id:
                pid = prob2id[raw_prob]
                for raw_skill in raw_skills:
                    if raw_skill in skill2id:
                        sid = skill2id[raw_skill]
                        f.write(f"{pid},{sid}\n")

    # 12. 写出 assist09 风格的数据文件（train/test）
    print("Writing assist09-style train/test files...")

    all_sequences = []
    user_group = df_unique.groupby('user_id', sort=False)
    for uid, group in tqdm.tqdm(user_group):
        if len(group) < MIN_SEQ_LEN:
            continue

        p_list = [str(int(x)) for x in group['problem_id'].tolist()]
        s_list = [str(int(x)) for x in group['skill_name'].tolist()]
        c_list = [str(int(x)) for x in group['correct'].tolist()]
        all_sequences.append((p_list, s_list, c_list))

    np.random.seed(SAMPLE_SEED)
    indices = np.random.permutation(len(all_sequences))
    n_train = int(len(all_sequences) * 0.8)

    train_indices = indices[:n_train]
    test_indices = indices[n_train:]

    def write_dataset(indices, prefix):
        # assist09 的命名习惯：assistment2009_train_question.txt / _train_skill.txt
        q_file = os.path.join(OUTPUT_DIR, f'assist12_{prefix}_question.txt')
        s_file = os.path.join(OUTPUT_DIR, f'assist12_{prefix}_skill.txt')

        with open(q_file, 'w') as fq, open(s_file, 'w') as fs:
            for idx in indices:
                p_seq, s_seq, a_seq = all_sequences[idx]
                seq_len = len(p_seq)

                fq.write(f"{seq_len}\n")
                fq.write(",".join(p_seq) + "\n")
                fq.write(",".join(a_seq) + "\n")

                fs.write(f"{seq_len}\n")
                fs.write(",".join(s_seq) + "\n")
                fs.write(",".join(a_seq) + "\n")

    write_dataset(train_indices, 'train')
    write_dataset(test_indices, 'test')

    print("Done! Data saved to:", OUTPUT_DIR)
    print(f"Max Skill ID (for main.py): {len(all_skills)}")

if __name__ == "__main__":
    preprocess()