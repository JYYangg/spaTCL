import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
from torch.nn.functional import normalize
from torch_scatter import scatter_add
from torch_geometric.utils import add_remaining_self_loops
import sys
import copy

EPS = sys.float_info.epsilon

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class LGCN_vanilla(nn.Module):
    def __init__(self, K=1):
        super(LGCN_vanilla, self).__init__()
        self.K = K

    def sym_norm(self, edge_index, num_nodes, edge_weight=None):
        if edge_weight is None:
            edge_weight = torch.ones((edge_index.size(1), ), device=edge_index.device)

        fill_value = 1
        edge_index, edge_weight = add_remaining_self_loops(edge_index, edge_weight, fill_value, num_nodes)

        row, col = edge_index
        deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

        return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

    def forward(self, x, adj):
        adj_coo = adj.to_sparse()
        edge_index = adj_coo.indices()
        edge_weight = adj_coo.values()

        edge_index, norm = self.sym_norm(edge_index, x.size(0), edge_weight)

        xs = [x]
        for k in range(self.K):
            row, col = edge_index
            x_j = x[col]
            x_j = norm.view(-1, 1) * x_j

            aggr_out = torch.zeros_like(x)
            aggr_out.index_add_(0, row, x_j)

            xs.append(aggr_out)

        return torch.cat(xs, dim=1)

class LGCNEncoder(nn.Module):
    def __init__(self, in_features, out_features, K=8, hidden_size=512, dropout=0.2, slope=0.2):
        super(LGCNEncoder, self).__init__()
        self.conv = LGCN_vanilla(K=K)
        self.fc1 = nn.Linear(in_features * (K + 1), hidden_size)
        self.bn = nn.BatchNorm1d(hidden_size)
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(hidden_size, out_features)
        self.negative_slope = slope

    def forward(self, x, adj):
        x = self.conv(x, adj)
        x = F.leaky_relu(self.fc1(x), negative_slope=self.negative_slope)
        x = self.bn(x)
        x = self.dropout(x)
        z = self.fc2(x)
        return z

class ProjectionHead(nn.Module):
    def __init__(self, input_dim, proj_dim):
        super(ProjectionHead, self).__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim)
        )

    def forward(self, x):
        return self.proj(x)

def sim_con(z1, z2, temperature=0.2):
    z1_norm = torch.norm(z1, dim=-1, keepdim=True)
    z2_norm = torch.norm(z2, dim=-1, keepdim=True)
    dot_numerator = torch.mm(z1, z2.t())
    dot_denominator = torch.mm(z1_norm, z2_norm.t()) + EPS
    sim_matrix = dot_numerator / dot_denominator / temperature
    return sim_matrix

def calc_lower_bound(z_1, z_2, pos, temperature=0.2):
    matrix_1 = torch.exp(sim_con(z_1, z_2, temperature))
    matrix_2 = matrix_1.t()

    matrix_1 = matrix_1 / (torch.sum(matrix_1, dim=1).view(-1, 1) + EPS)
    lori_1 = -torch.log(matrix_1.mul(pos).sum(dim=-1)).mean()

    matrix_2 = matrix_2 / (torch.sum(matrix_2, dim=1).view(-1, 1) + EPS)
    lori_2 = -torch.log(matrix_2.mul(pos).sum(dim=-1)).mean()

    return (lori_1 + lori_2) / 2

class Encoder(Module):
    def __init__(self, node_num, in_features1, in_features2, out_features, 
                 graph_neigh1, graph_neigh2,
                 n_clusters=7, dropout=0.0, act=F.relu, K=8, hidden_size=512, 
                 proj_dim=256, seed=41):
        super(Encoder, self).__init__()

        set_seed(seed)
        self.node_num = node_num
        self.act = act

        self.encoder_gene = LGCNEncoder(in_features1, out_features, K=K, hidden_size=hidden_size)
        self.encoder_spatial1 = LGCNEncoder(in_features1, out_features, K=K, hidden_size=hidden_size)
        self.encoder_protein = LGCNEncoder(in_features2, out_features, K=K, hidden_size=hidden_size)
        self.encoder_spatial2 = LGCNEncoder(in_features2, out_features, K=K, hidden_size=hidden_size)

        self.proj_gene = ProjectionHead(out_features, proj_dim)
        self.proj_spatial1 = ProjectionHead(out_features, proj_dim)
        self.proj_protein = ProjectionHead(out_features, proj_dim)
        self.proj_spatial2 = ProjectionHead(out_features, proj_dim)
        self.proj_fusion = ProjectionHead(out_features, proj_dim)

        self.fusion_layer = nn.Sequential(
            nn.Linear(out_features * 4, out_features),
            nn.ReLU(),
            nn.Linear(out_features, out_features)
        )

        self.graph_neigh1 = graph_neigh1
        self.graph_neigh2 = graph_neigh2

    def forward(self, feat1, feat2, gene_graph, protein_graph, spatial_graph):
        h1_gene = self.encoder_gene(feat1, gene_graph)
        h1_spatial = self.encoder_spatial1(feat1, spatial_graph)
        h2_protein = self.encoder_protein(feat2, protein_graph)
        h2_spatial = self.encoder_spatial2(feat2, spatial_graph)

        h_concat = torch.cat([h1_gene, h1_spatial, h2_protein, h2_spatial], dim=1)
        h_fusion = self.fusion_layer(h_concat)

        z1_gene = F.normalize(self.proj_gene(h1_gene), dim=1)
        z1_spatial = F.normalize(self.proj_spatial1(h1_spatial), dim=1)
        z2_protein = F.normalize(self.proj_protein(h2_protein), dim=1)
        z2_spatial = F.normalize(self.proj_spatial2(h2_spatial), dim=1)
        z_fusion = F.normalize(self.proj_fusion(h_fusion), dim=1)

        return h1_gene, h1_spatial, h2_protein, h2_spatial, z1_gene, z1_spatial, z2_protein, z2_spatial, z_fusion

    def calculate_loss(self, z1_gene, z1_spatial, z2_protein, z2_spatial, z_fusion, 
                      smi_weight=1.0, fused_weight=1.0, umi_weight=1.0):
        batch_size = z_fusion.size(0)
        pos_eye = torch.eye(batch_size).to(z_fusion.device)

        loss_smi = (calc_lower_bound(z1_gene, z2_protein, pos_eye) + 
                   calc_lower_bound(z1_spatial, z2_spatial, pos_eye)) / 2

        loss_fused = (calc_lower_bound(z_fusion, z1_gene, pos_eye) + 
                     calc_lower_bound(z_fusion, z1_spatial, pos_eye) +
                     calc_lower_bound(z_fusion, z2_protein, pos_eye) +
                     calc_lower_bound(z_fusion, z2_spatial, pos_eye)) / 4

        loss_umi = (calc_lower_bound(z1_gene, z1_spatial, pos_eye) + 
                   calc_lower_bound(z2_protein, z2_spatial, pos_eye)) / 2

        total_loss = (smi_weight * loss_smi + 
                     fused_weight * loss_fused + 
                     umi_weight * loss_umi)

        losses = {
            'total_loss': total_loss.item(),
            'smi_loss': loss_smi.item(),
            'fused_loss': loss_fused.item(),
            'umi_loss': loss_umi.item()
        }

        return total_loss, losses