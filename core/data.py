import torch
from torch_sparse import SparseTensor
from torch.nn.functional import one_hot
import numpy as np
import random
import os


def load_network_data(dataset, data):
    """
    加载网络数据并进行处理。

    Args:
        dataset: 未使用，保留参数，用于未来可能的扩展。
        data: 包含网络数据的对象，其中包括节点特征、边索引和标签。

    Returns:
        features: 节点特征矩阵。
        adj: 邻接矩阵的密集表示。
        one_hot_labels: one-hot 编码后的标签。
    """
    # 提取节点特征矩阵
    features = data.x
    # 提取边索引
    edge_index = data.edge_index
    # 获取节点数量
    num_nodes = data.num_nodes

    # 创建稀疏邻接矩阵
    adj_matrix_sparse = SparseTensor(row=edge_index[0], col=edge_index[1], 
                              sparse_sizes=(num_nodes, num_nodes))
    # 将稀疏邻接矩阵转换为密集格式
    adj = adj_matrix_sparse.to_dense()

    # 提取标签
    labels = data.y
    # 计算类别数量
    num_classes = torch.max(labels).item() + 1
    # 对标签进行one-hot编码
    one_hot_labels = one_hot(labels, num_classes=num_classes)

    # 返回节点特征、邻接矩阵和one-hot编码后的标签
    return features, adj, one_hot_labels


def random_planetoid_splits(num_classes, y, train_num, seed):
    # Set new random planetoid splits:
    # *  train_num * num_classes labels for training
    # * 500 labels for validation
    # * 1000 labels for testing

    np.random.seed(seed)
    indices = []

    for i in range(num_classes):
        index = (y == i).nonzero().reshape(-1)
        index = index[torch.randperm(index.size(0))]
        indices.append(index)

    train_index = torch.cat([i[:train_num] for i in indices], dim=0)

    rest_index = torch.cat([i[train_num:] for i in indices], dim=0)
    rest_index = rest_index[torch.randperm(rest_index.size(0))]

    val_index = rest_index[:500]
    test_index = rest_index[500:1500]

    return train_index, val_index, test_index


def get_train_data(labels, tr_num, val_num, seed):
    np.random.seed(seed)
    labels_vec = labels.argmax(1)
    labels_num = labels_vec.max() + 1

    idx_train = []
    idx_val = []
    for label_idx in range(labels_num):
        pos0 = np.argwhere(labels_vec == label_idx).flatten()
        pos0 = np.random.permutation(pos0)
        idx_train.append(pos0[0:tr_num])
        idx_val.append(pos0[tr_num:val_num + tr_num])

    idx_train = np.array(idx_train).flatten()
    idx_val = np.array(idx_val).flatten()
    idx_test = np.setdiff1d(range(labels.shape[0]), np.union1d(idx_train, idx_val))

    idx_train = torch.LongTensor(np.random.permutation(idx_train))
    idx_val = torch.LongTensor(np.random.permutation(idx_val))
    idx_test = torch.LongTensor(np.random.permutation(idx_test))

    return idx_train, idx_val, idx_test


from torch_geometric.datasets import Planetoid, Amazon, Coauthor
import torch_geometric.transforms as T
def get_dataset(dataset):
    if dataset in ['Cora', 'CiteSeer', 'PubMed']:
        dataset = Planetoid(root='./data', name=dataset, transform=T.AddRemainingSelfLoops())
    elif dataset in ['Photo', 'Computers']:
        dataset = Amazon(root='./data', name=dataset, transform=T.AddRemainingSelfLoops())
    elif dataset in ['Coauthor_CS']:
        dataset = Coauthor(root='./data', name='cs', transform=T.AddRemainingSelfLoops())
    return dataset[0]

def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
