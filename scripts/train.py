import argparse
import os
import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

import warnings
warnings.filterwarnings('ignore', category=FutureWarning, module='sklearn')

import torch
import numpy as np

from core.data import load_network_data, random_planetoid_splits, get_train_data, get_dataset, setup_seed
from models.gat import MultiHeadGAT
from core.propagate import sample_idx
from core.loss import multihead_contrastive_loss

from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression


def train(args):
    setup_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = get_dataset(args.dataset)
    data = data.to(device)
    data.x[data.x > 0] = 1
    features, adj, labels = load_network_data(args.dataset, data)
    num_classes = labels.shape[1]

    heads = [args.num_heads] * args.num_layers
    net = MultiHeadGAT(
        num_layers=args.num_layers,
        in_dim=data.num_features,
        hidden_dim=args.hidden_dim,
        heads=heads,
        feat_drop=args.feat_drop,
        attn_drop=args.attn_drop,
        negative_slope=args.negative_slope
    ).to(device)

    pos_mask, neg_mask = sample_idx(adj, features, p_tau=args.p_tau, n_tau=args.n_tau, alpha=args.alpha, beta=args.beta)

    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    dur = []
    test_acc = []

    counter = 0
    min_train_loss = 100
    early_stop_counter = 100
    best_t = -1

    output_dir = Path(__file__).parent.parent / 'outputs' / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / 'checkpoint.pth'
    log_path = output_dir / 'train.log'

    f = open(str(log_path), 'a')
    f.write('\n\n\n{}\n'.format(args))
    f.write('num_heads:{}    hidden_dim:{}    feat_drop:{}    attn_drop:{}\n'.format(
        args.num_heads, args.hidden_dim, args.feat_drop, args.attn_drop))
    f.flush()

    for epoch in range(args.epochs):
        if epoch >= 0:
            t0 = time.time()
        net.train()
        optimizer.zero_grad()
        heads = net(data)
        loss = multihead_contrastive_loss(heads, pos_mask, neg_mask, tau=args.tau)
        loss.backward()
        optimizer.step()

        net.eval()
        with torch.no_grad():
            heads = net(data)
            loss_train = multihead_contrastive_loss(heads, pos_mask, neg_mask, tau=args.tau)

        if loss_train < min_train_loss:
            counter = 0
            min_train_loss = loss_train
            best_t = epoch
            torch.save(net.state_dict(), str(checkpoint_path))
        else:
            counter += 1

        if counter >= early_stop_counter:
            print('early stop')
            break

        if epoch >= 0:
            dur.append(time.time() - t0)

        print("Epoch {:04d} | Time(s) {:.4f} | TrainLoss {:.4f} ".
              format(epoch + 1, np.mean(dur), loss_train.item()))

    print('Loading {}th epoch'.format(best_t))
    net.load_state_dict(torch.load(str(checkpoint_path)))
    net.eval()
    with torch.no_grad():
        heads = net(data)
    embeds = torch.cat(heads, axis=1)
    embeds = embeds.detach().cpu()
    labels = labels.cpu()
    y = torch.argmax(labels, 1).numpy()

    # Save embeddings
    np.save(str(output_dir / 'embeddings.npy'), embeds.numpy())
    np.save(str(output_dir / 'labels.npy'), y)

    Accuaracy_test_allK = []
    numRandom = 20

    for train_num in [1, 2, 3, 4, 20]:
        AccuaracyAll = []
        for random_state in range(numRandom):
            print(
                "\n=============================%d-th random split with training num %d============================="
                % (random_state + 1, train_num))

            if train_num == 20:
                if args.dataset in ['cora', 'citeseer', 'pubmed']:
                    val_num = 500
                    idx_train, idx_val, idx_test = random_planetoid_splits(
                        num_classes, labels, train_num, random_state)
                else:
                    val_num = 30
                    idx_train, idx_val, idx_test = get_train_data(labels, train_num, val_num, random_state)
            else:
                val_num = 0
                idx_train, idx_val, idx_test = get_train_data(labels, train_num, val_num, random_state)

            train_embs = embeds[idx_train, :]
            val_embs = embeds[idx_val, :]
            test_embs = embeds[idx_test, :]

            if train_num == 20:
                best_val_score = 0.0
                for param in [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100]:
                    LR = LogisticRegression(solver='liblinear', multi_class='ovr', random_state=0, C=param)
                    LR.fit(train_embs, y[idx_train])
                    val_score = LR.score(val_embs, y[idx_val])
                    if val_score > best_val_score:
                        best_val_score = val_score
                        best_parameters = {'C': param}

                LR_best = LogisticRegression(solver='liblinear', multi_class='ovr', random_state=0, **best_parameters)
                LR_best.fit(train_embs, y[idx_train])
                y_pred_test = LR_best.predict(test_embs)
                print("Best accuracy on validation set:{:.4f}".format(best_val_score))
                print("Best parameters:{}".format(best_parameters))
            else:
                LR = LogisticRegression(solver='liblinear', multi_class='ovr', random_state=0)
                LR.fit(train_embs, y[idx_train])
                y_pred_test = LR.predict(test_embs)

            test_acc = accuracy_score(y[idx_test], y_pred_test)
            print("test accuaray:{:.4f}".format(test_acc))
            AccuaracyAll.append(test_acc)

        average_acc = np.mean(AccuaracyAll) * 100
        std_acc = np.std(AccuaracyAll) * 100
        print('avg accuracy over %d random splits: %.1f +/- %.1f, for train_num: %d, val_num:%d\n' % (
            numRandom, average_acc, std_acc, train_num, val_num))
        f.write('avg accuracy over %d random splits: %.1f +/- %.1f, for train_num: %d, val_num:%d\n' % (
            numRandom, average_acc, std_acc, train_num, val_num))
        f.flush()

        Accuaracy_test_allK.append(average_acc)

    f.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MultiHeadGAT')
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["Cora", "CiteSeer", "Photo", "Coauthor_CS"])
    cmd_args = parser.parse_args()

    # Load hyperparameters from YAML config
    import yaml
    from argparse import Namespace
    config_path = Path(__file__).parent.parent / 'configs' / f'{cmd_args.dataset.lower()}.yaml'
    config = yaml.safe_load(open(config_path))

    args = Namespace()
    args.dataset = config['dataset']
    args.seed = config['seed']
    args.gpu = config['gpu']
    args.epochs = config['training']['epochs']
    args.num_heads = config['model']['num_heads']
    args.num_layers = config['model']['num_layers']
    args.hidden_dim = config['model']['hidden_dim']
    args.feat_drop = config['model']['feat_drop']
    args.attn_drop = config['model']['attn_drop']
    args.lr = config['training']['lr']
    args.weight_decay = config['training']['weight_decay']
    args.negative_slope = config['model']['negative_slope']
    args.tau = config['loss']['tau']
    args.p_tau = config['loss']['p_tau']
    args.n_tau = config['loss']['n_tau']
    args.alpha = config['similarity']['alpha']
    args.beta = config['similarity']['beta']

    train(args)
