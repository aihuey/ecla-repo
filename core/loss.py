# -*- coding: utf-8 -*-
import torch
import torch.nn.functional as F
import numpy as np


def sim(z1: torch.Tensor, z2: torch.Tensor, hidden_norm: bool = True):
    if hidden_norm:
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
    return torch.mm(z1, z2.t())


def semi_loss(z1: torch.Tensor, z2: torch.Tensor, pos_mask: torch.Tensor, neg_mask: torch.Tensor, tau: float, mask):
    f = lambda x: torch.exp(x / tau)
    intra_view_sim = f(sim(z1, z1))
    inter_view_sim = f(sim(z1, z2))

    intra_selected_pos = (intra_view_sim * pos_mask)[mask, :][:, mask]
    inter_selected_pos = (inter_view_sim * pos_mask)[mask, :][:, mask]

    intra_selected_neg = (intra_view_sim * neg_mask)[mask, :][:, mask]
    inter_selected_neg = (inter_view_sim * neg_mask)[mask, :][:, mask]

    b = inter_selected_pos.to(torch.float32).diag() + (intra_selected_neg.to(torch.float32).fill_diagonal_(0)).sum(dim=1) + (
        inter_selected_neg.to(torch.float32).fill_diagonal_(0)).sum(dim=1)
    
    # b = inter_view_sim[mask][:, mask].diag() + (intra_selected_neg.to(torch.float32).fill_diagonal_(0)).sum(dim=1) + (
    #     inter_selected_neg.to(torch.float32).fill_diagonal_(0)).sum(dim=1)

    a = (intra_selected_pos.to(torch.float32).fill_diagonal_(0)).sum(dim=1) + inter_selected_pos.to(torch.float32).sum(dim=1)


    return -torch.log(a / b)


def contrastive_loss(z1: torch.Tensor, z2: torch.Tensor, pos_mask: torch.Tensor, neg_mask: torch.Tensor, batch_size,
                     mean: bool = False, tau: float = 1.0, ):
    n_node = z1.size(0)
    mask = torch.tensor(np.random.choice(np.arange(0, n_node), size=min(batch_size, n_node), replace=False),
                        dtype=torch.int32)

    l1 = semi_loss(z1, z2, pos_mask, neg_mask, tau, mask)
    l2 = semi_loss(z2, z1, pos_mask, neg_mask, tau, mask)

    ret = (l1 + l2) * 0.5
    ret = ret.mean() if mean else ret.sum()

    return ret


def multihead_contrastive_loss(heads, pos_mask, neg_mask, batch_size=5000, tau: float = 1.0):
    loss = torch.tensor(0, dtype=float, requires_grad=True)
    for i in range(1, len(heads)):
        loss = loss + contrastive_loss(heads[0], heads[i], pos_mask, neg_mask, batch_size, True, tau)
    return loss / (len(heads) - 1)
