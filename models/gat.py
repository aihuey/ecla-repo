import torch
import torch.nn.functional as F
import torch.nn as nn


from torch_geometric.nn import GATConv

class MultiHeadGAT(nn.Module):
    def __init__(self, 
                 num_layers,
                 in_dim, 
                 hidden_dim,
                 heads,
                 feat_drop,
                 attn_drop,
                 negative_slope):
        super(MultiHeadGAT, self).__init__()
        self.num_layers = num_layers
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.feat_drop = feat_drop
        self.atyn_drop = attn_drop
        self.heads = heads
        self.gat_layers = nn.ModuleList()  

        self.gat_layers.append(
            GATConv(in_dim, hidden_dim, heads[0], dropout=attn_drop, negative_slope=negative_slope)
        )

        for l in range(1, num_layers):
            self.gat_layers.append(
                GATConv(self.hidden_dim * heads[l - 1], hidden_dim, heads[l], dropout=attn_drop, negative_slope=negative_slope)
            )

        
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        for l in range(self.num_layers):
            x = F.dropout(x, p=self.feat_drop, training=self.training)
            x = self.gat_layers[l](x, edge_index)
            x = F.elu(x)
        out = []
        for i in range(self.heads[-1]):
            out.append(x[:, i  * self.hidden_dim:(i + 1) * self.hidden_dim])

        return out


