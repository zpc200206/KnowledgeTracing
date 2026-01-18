import sys
import os
import os.path
import glob
import logging
import argparse
import numpy as np
import torch
from load_data import DATA, PID_DATA
from run import train, test
from utils import try_makedirs, load_model, get_file_name_identifier


def debug_demo(params):
    """Run a minimal AKT forward pass and print intermediate variables.

    This is meant for understanding the data flow, not for training.
    """
    import numpy as np
    import torch
    from akt import AKT

    torch.manual_seed(0)
    np.random.seed(0)

    # Tiny synthetic example (batch=2, seq=6)
    bs, sl = 2, 6
    n_question = min(getattr(params, 'n_question', 110), 50)
    n_pid = getattr(params, 'n_pid', 0) if 'pid' in params.dataset else 0

    # question ids in [1, n_question]
    q = torch.tensor(
        [[1, 2, 3, 4, 5, 6],
         [2, 3, 1, 5, 4, 6]], dtype=torch.long)

    # responses in {0,1}; build qa_data encoding expected by this repo: q + r*n_question
    r = torch.tensor(
        [[1, 0, 1, 1, 0, 1],
         [0, 1, 0, 1, 1, 0]], dtype=torch.long)
    qa = q + r * n_question

    # target uses floor((qa-1)/n_question) -> becomes r
    target = r.float()

    pid = None
    if n_pid and n_pid > 0:
        pid = torch.tensor(
            [[1, 10, 3, 7, 2, 5],
             [2, 11, 4, 8, 1, 6]], dtype=torch.long)

    model = AKT(
        n_question=n_question,
        n_pid=n_pid,
        d_model=32,
        n_blocks=1,
        kq_same=1,
        dropout=0.0,
        model_type='akt',
        final_fc_dim=64,
        n_heads=4,
        d_ff=64,
        l2=1e-5,
        separate_qa=False,
    )
    model.eval()

    print('=== Debug demo (tiny forward pass) ===')
    print('q shape:', tuple(q.shape), 'q[0]:', q[0].tolist())
    print('r shape:', tuple(r.shape), 'r[0]:', r[0].tolist())
    print('qa shape:', tuple(qa.shape), 'qa[0]:', qa[0].tolist())
    if pid is not None:
        print('pid shape:', tuple(pid.shape), 'pid[0]:', pid[0].tolist())

    with torch.no_grad():
        # --- replicate key steps in AKT.forward to show intermediates ---
        q_embed = model.q_embed(q)
        print('\n[Embedding] q_embed:', tuple(q_embed.shape))

        # In this repo, when separate_qa=False:
        # qa_data is transformed into response rt via (qa-q)//n_question
        rt = (qa - q) // n_question
        qa_embed = model.qa_embed(rt) + q_embed
        print('[Embedding] rt:', tuple(rt.shape), 'rt[0]:', rt[0].tolist())
        print('[Embedding] qa_embed:', tuple(qa_embed.shape))

        if n_pid and n_pid > 0:
            q_diff = model.q_embed_diff(q)
            pid_embed = model.difficult_param(pid)  # (bs, sl, 1)
            print('[PID] q_embed_diff:', tuple(q_diff.shape))
            print('[PID] pid_embed:', tuple(pid_embed.shape), 'sample:', float(pid_embed[0, 0, 0]))
            q_embed2 = q_embed + pid_embed * q_diff
            qa_diff = model.qa_embed_diff(qa)
            qa_embed2 = qa_embed + pid_embed * (qa_diff + q_diff)
        else:
            q_embed2 = q_embed
            qa_embed2 = qa_embed

        print('\n[Architecture] input q_embed2:', tuple(q_embed2.shape))
        print('[Architecture] input qa_embed2:', tuple(qa_embed2.shape))
        d_out = model.model(q_embed2, qa_embed2)
        print('[Architecture] output d_out:', tuple(d_out.shape))

        concat = torch.cat([d_out, q_embed2], dim=-1)
        print('\n[Head] concat:', tuple(concat.shape))
        logits = model.out(concat).reshape(bs, sl)
        probs = torch.sigmoid(logits)
        print('[Head] logits:', tuple(logits.shape))
        print('[Head] probs[0]:', [round(float(x), 4) for x in probs[0].tolist()])

        # mask semantics in this repo: target labels > -0.9 are valid
        mask = (target.reshape(-1) > -0.9)
        print('\n[Loss] mask valid count:', int(mask.sum().item()), '/', mask.numel())

    print('=== End debug demo ===')


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_dataset(params, file_name, train_q_data, train_qa_data, train_pid, valid_q_data, valid_qa_data, valid_pid):
    # ================================== model initialization ==================================

    model = load_model(params)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=params.lr, betas=(0.9, 0.999), eps=1e-8)

    print("\n")

    # ================================== start training ==================================
    all_train_loss = {}
    all_train_accuracy = {}
    all_train_auc = {}
    all_valid_loss = {}
    all_valid_accuracy = {}
    all_valid_auc = {}
    best_valid_auc = 0

    for idx in range(params.max_iter):
        # Train Model
        train_loss, train_accuracy, train_auc = train(
            model, params, optimizer, train_q_data, train_qa_data, train_pid,  label='Train')
        # Validation step
        valid_loss, valid_accuracy, valid_auc = test(
            model,  params, optimizer, valid_q_data, valid_qa_data, valid_pid, label='Valid')

        print('epoch', idx + 1)
        print("valid_auc\t", valid_auc, "\ttrain_auc\t", train_auc)
        print("valid_accuracy\t", valid_accuracy,
              "\ttrain_accuracy\t", train_accuracy)
        print("valid_loss\t", valid_loss, "\ttrain_loss\t", train_loss)

        try_makedirs('model')
        try_makedirs(os.path.join('model', params.model))
        try_makedirs(os.path.join('model', params.model, params.save))

        all_valid_auc[idx + 1] = valid_auc
        all_train_auc[idx + 1] = train_auc
        all_valid_loss[idx + 1] = valid_loss
        all_train_loss[idx + 1] = train_loss
        all_valid_accuracy[idx + 1] = valid_accuracy
        all_train_accuracy[idx + 1] = train_accuracy

        # output the epoch with the best validation auc
        if valid_auc > best_valid_auc:
            path = os.path.join('model', params.model,
                                params.save,  file_name) + '_*'
            for i in glob.glob(path):
                os.remove(i)
            best_valid_auc = valid_auc
            best_epoch = idx+1
            torch.save({'epoch': idx,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': train_loss,
                        },
                       os.path.join('model', params.model, params.save,
                                    file_name)+'_' + str(idx+1)
                       )
        if idx-best_epoch > 40:
            break   

    try_makedirs('result')
    try_makedirs(os.path.join('result', params.model))
    try_makedirs(os.path.join('result', params.model, params.save))
    f_save_log = open(os.path.join(
        'result', params.model, params.save, file_name), 'w')
    f_save_log.write("valid_auc:\n" + str(all_valid_auc) + "\n\n")
    f_save_log.write("train_auc:\n" + str(all_train_auc) + "\n\n")
    f_save_log.write("valid_loss:\n" + str(all_valid_loss) + "\n\n")
    f_save_log.write("train_loss:\n" + str(all_train_loss) + "\n\n")
    f_save_log.write("valid_accuracy:\n" + str(all_valid_accuracy) + "\n\n")
    f_save_log.write("train_accuracy:\n" + str(all_train_accuracy) + "\n\n")
    f_save_log.close()
    return best_epoch


def test_one_dataset(params, file_name, test_q_data, test_qa_data, test_pid,  best_epoch):
    print("\n\nStart testing ......................\n Best epoch:", best_epoch)
    model = load_model(params)

    checkpoint = torch.load(os.path.join(
        'model', params.model, params.save, file_name) + '_'+str(best_epoch))
    model.load_state_dict(checkpoint['model_state_dict'])

    test_loss, test_accuracy, test_auc = test(
        model, params, None, test_q_data, test_qa_data, test_pid, label='Test')
    print("\ntest_auc\t", test_auc)
    print("test_accuracy\t", test_accuracy)
    print("test_loss\t", test_loss)

    # Now Delete all the models
    path = os.path.join('model', params.model, params.save,  file_name) + '_*'
    for i in glob.glob(path):
        os.remove(i)


if __name__ == '__main__':

    # Parse Arguments
    parser = argparse.ArgumentParser(description='Script to test KT')
    parser.add_argument('--debug_demo', action='store_true', help='run a tiny forward-pass demo and print intermediate variables')
    # Basic Parameters
    parser.add_argument('--max_iter', type=int, default=300,
                        help='number of iterations')
    parser.add_argument('--train_set', type=int, default=1)
    parser.add_argument('--seed', type=int, default=224, help='default seed')

    # Common parameters
    parser.add_argument('--optim', type=str, default='adam',
                        help='Default Optimizer')
    parser.add_argument('--batch_size', type=int,
                        default=24, help='the batch size')
    parser.add_argument('--lr', type=float, default=1e-5,
                        help='learning rate')
    parser.add_argument('--maxgradnorm', type=float,
                        default=-1, help='maximum gradient norm')
    parser.add_argument('--final_fc_dim', type=int, default=512,
                        help='hidden state dim for final fc layer')

    # AKT Specific Parameter
    parser.add_argument('--d_model', type=int, default=256,
                        help='Transformer d_model shape')
    parser.add_argument('--d_ff', type=int, default=1024,
                        help='Transformer d_ff shape')
    parser.add_argument('--dropout', type=float,
                        default=0.05, help='Dropout rate')
    parser.add_argument('--n_block', type=int, default=1,
                        help='number of blocks')
    parser.add_argument('--n_head', type=int, default=8,
                        help='number of heads in multihead attention')
    parser.add_argument('--kq_same', type=int, default=1)

    # AKT-R Specific Parameter
    parser.add_argument('--l2', type=float,
                        default=1e-5, help='l2 penalty for difficulty')

    # DKVMN Specific  Parameter
    parser.add_argument('--q_embed_dim', type=int, default=50,
                        help='question embedding dimensions')
    parser.add_argument('--qa_embed_dim', type=int, default=256,
                        help='answer and question embedding dimensions')
    parser.add_argument('--memory_size', type=int,
                        default=50, help='memory size')
    parser.add_argument('--init_std', type=float, default=0.1,
                        help='weight initialization std')
    # DKT Specific Parameter
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--lamda_r', type=float, default=0.1)
    parser.add_argument('--lamda_w1', type=float, default=0.1)
    parser.add_argument('--lamda_w2', type=float, default=0.1)

    # Datasets and Model
    parser.add_argument('--model', type=str, default='akt_pid',
                        help="combination of akt/sakt/dkvmn/dkt (mandatory), pid/cid (mandatory) separated by underscore '_'. For example tf_pid")
    parser.add_argument('--dataset', type=str, default="assist2009_pid")

    params = parser.parse_args()

    if getattr(params, 'debug_demo', False):
        debug_demo(params)
        raise SystemExit(0)

    dataset = params.dataset

    if dataset in {"assist2009_pid"}:
        params.n_question = 110
        params.batch_size = 24
        params.seqlen = 200
        params.data_dir = 'data/'+dataset
        params.data_name = dataset
        params.n_pid = 16891

    if dataset in {"assist2017_pid"}:
        params.batch_size = 24
        params.seqlen = 200
        params.data_dir = 'data/'+dataset
        params.data_name = dataset
        params.n_question = 102
        params.n_pid = 3162

    if dataset in {"assist2015"}:
        params.n_question = 100
        params.batch_size = 24
        params.seqlen = 200
        params.data_dir = 'data/'+dataset
        params.data_name = dataset

    if dataset in {"statics"}:
        params.n_question = 1223
        params.batch_size = 24
        params.seqlen = 200
        params.data_dir = 'data/'+dataset
        params.data_name = dataset

    params.save = params.data_name
    params.load = params.data_name

    # Setup
    if "pid" not in params.data_name:
        dat = DATA(n_question=params.n_question,
                   seqlen=params.seqlen, separate_char=',')
    else:
        dat = PID_DATA(n_question=params.n_question,
                       seqlen=params.seqlen, separate_char=',')
    seedNum = params.seed
    np.random.seed(seedNum)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seedNum)
    np.random.seed(seedNum)
    file_name_identifier = get_file_name_identifier(params)

    ###Train- Test
    d = vars(params)
    for key in d:
        print('\t', key, '\t', d[key])
    file_name = ''
    for item_ in file_name_identifier:
        file_name = file_name+item_[0] + str(item_[1])

    train_data_path = params.data_dir + "/" + \
        params.data_name + "_train"+str(params.train_set)+".csv"
    valid_data_path = params.data_dir + "/" + \
        params.data_name + "_valid"+str(params.train_set)+".csv"

    train_q_data, train_qa_data, train_pid = dat.load_data(train_data_path)
    valid_q_data, valid_qa_data, valid_pid = dat.load_data(valid_data_path)

    print("\n")
    print("train_q_data.shape", train_q_data.shape)
    print("train_qa_data.shape", train_qa_data.shape)
    print("valid_q_data.shape", valid_q_data.shape)  # (1566, 200)
    print("valid_qa_data.shape", valid_qa_data.shape)  # (1566, 200)
    print("\n")
    # Train and get the best episode
    best_epoch = train_one_dataset(
        params, file_name, train_q_data, train_qa_data, train_pid, valid_q_data, valid_qa_data, valid_pid)
    test_data_path = params.data_dir + "/" + \
        params.data_name + "_test"+str(params.train_set)+".csv"
    test_q_data, test_qa_data, test_index = dat.load_data(
        test_data_path)
    test_one_dataset(params, file_name, test_q_data,
                     test_qa_data, test_index, best_epoch)
