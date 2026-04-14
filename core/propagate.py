import torch
import torch.nn.functional as F

def sample_idx(adj, feature, p_tau=0.01, n_tau=0.01, alpha=0.1, beta = 0.01):
    n_node = len(feature)

    feature_norm = F.normalize(feature, p=2, dim=1)
    feature_sim_mat = torch.mm(feature_norm, feature_norm.t())

    S = katz_sim(adj, beta, device=adj.device)
    S = min_max_normalize_along_dim(S)

    sim_mat = S * (1 - alpha) + feature_sim_mat * alpha

    res1 = torch.nan_to_num(torch.exp(sim_mat / p_tau)) - 1
    res1[range(n_node), range(n_node)] = torch.clamp(res1.diag(), min=1)

    res2 = torch.nan_to_num(torch.exp(-sim_mat / n_tau)).fill_diagonal_(0)
    return res1, res2

# def postive_sample_idx(adj, feature, tau=0.01,  alpha=0.1, beta = 0.01):
#     n_node = len(feature)

#     feature_norm = F.normalize(feature, p=2, dim=1)
#     feature_sim_mat = torch.mm(feature_norm, feature_norm.t())

#     S = katz_sim(adj, beta, device=adj.device)
#     S = min_max_normalize_along_dim(S)

#     sim_mat = S * (1 - alpha) + feature_sim_mat * alpha

#     res = torch.nan_to_num(torch.exp(sim_mat / tau)) - 1
#     res[range(n_node), range(n_node)] = torch.clamp(res.diag(), min=1)
#     return res


# def postive_sample_idx(adj, feature, tau=0.01,  alpha=0.1, beta = 0.01):
#     n_node = len(feature)

#     feature_norm = F.normalize(feature, p=2, dim=1)
#     feature_sim_mat = torch.mm(feature_norm, feature_norm.t())

#     S = katz_sim(adj, beta, device=adj.device)
#     S = min_max_normalize_along_dim(S)

#     sim_mat = S * (1 - alpha) + feature_sim_mat * alpha

#     res = torch.nan_to_num(torch.exp(sim_mat / tau)) - 1
#     res[range(n_node), range(n_node)] = torch.clamp(res.diag(), min=1)
#     return res


def katz_sim(adj, beta, device, max_iter=1000, eps=1e-6):
    if not isinstance(adj, torch.Tensor):
        adj = torch.tensor(adj, dtype=torch.float32)
    adj = adj.to(device)
    S = torch.zeros_like(adj).to(device)
    S_prev = S.clone()

    for i in range(max_iter):
        # 更新Katz相似性矩阵
        S = beta * adj @ S + beta * adj
        # 检查收敛
        if torch.norm(S - S_prev) < eps:
            break
        S_prev = S.clone()
    return S



def min_max_normalize_along_dim(tensor, dim=1):
    # 计算每行的最小值和最大值
    min_vals, _ = tensor.min(dim=dim, keepdim=True)
    max_vals, _ = tensor.max(dim=dim, keepdim=True)
    
    # 防止除以零的情况
    range_vals = max_vals - min_vals
    range_vals[range_vals == 0] = 1.0  # 如果范围为0，则设置为1，避免除以0
    
    # 归一化
    normalized_tensor = (tensor - min_vals) / range_vals
    
    return normalized_tensor
