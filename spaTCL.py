import torch
from preprocess import *
import time
import random
import numpy as np
import sys
import math
from tqdm import tqdm
from torch import nn
import torch.nn.functional as F
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix
import pandas as pd
from utils import *
from sklearn.utils import shuffle
from model import *

EPS = sys.float_info.epsilon

class spaTCL():
    def __init__(self, 
        adata1,
        adata2,
        adata_sc = None,
        device= torch.device('cpu'),
        learning_rate=0.001,
        weight_decay=0.00,
        epochs=1000,
        highly_genes=3000, 
        dim_input=3000,
        dim_output=64,
        random_seed = 41,
        dataset = 'HLA1',
        k1 = 6,
        k2 = 15,
        n_clusters = 7,
        batch_size = 256,
        K = 8,
        hidden_size = 512,
        proj_dim = 256,
        smi_weight = 1.0,
        fused_weight = 1.0,
        umi_weight = 1.0
        ):

        self.adata1 = adata1.copy()
        self.adata2 = adata2.copy()
        self.device = device
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.random_seed = random_seed
        self.dataset = dataset
        self.k1 = k1
        self.k2 = k2
        self.highly_genes = highly_genes
        self.n_clusters = n_clusters
        self.batch_size = min(batch_size, adata1.shape[0])
        self.K = K
        self.hidden_size = hidden_size
        self.proj_dim = proj_dim
        self.smi_weight = smi_weight
        self.fused_weight = fused_weight
        self.umi_weight = umi_weight

        fix_seed(self.random_seed)

        if self.dataset in ['MPB1', 'MVC']:
            self.adata1 = RNA_preprocess(self.adata1, highly_genes=self.highly_genes)
            adata1_high = self.adata1[:, self.adata1.var['highly_variable']]
            self.adata1.obsm['feat'] = pca(adata1_high, n_comps=50)
            self.adata2 = self.adata2[self.adata1.obs_names].copy()
            self.adata2.obsm['feat'] = pca(adata2, n_comps=50-1)
        else:
            if self.dataset in ['HLA1', 'HT1', 'DBiT']:
                self.adata1 = RNA_preprocess(self.adata1, highly_genes=self.highly_genes)
                self.adata2 = protein_preprocess(self.adata2)
                adata1_high = self.adata1[:, self.adata1.var['highly_variable']]
                self.adata1.obsm['feat'] = pca(adata1_high, n_comps=adata2.n_vars-1)
                self.adata2.obsm['feat'] = pca(adata2, n_comps=adata2.n_vars-1)
            else:
                if self.dataset in ['MOB']:
                    self.adata2 = protein_preprocess(self.adata2)
                    self.adata1.obsm['feat'] = pca(self.adata1, n_comps=adata2.n_vars-1)
                    self.adata2.obsm['feat'] = pca(adata2, n_comps=adata2.n_vars-1)

                else:
                    self.adata1 = RNA_preprocess(self.adata1, highly_genes=self.highly_genes)
                    adata1_high = self.adata1[:, self.adata1.var['highly_variable']]
                    self.adata1.obsm['feat'] = pca(adata1_high, n_comps=50)
                    self.adata2 = self.adata2[self.adata1.obs_names].copy()
                    if 'X_lsi' not in self.adata2.obsm.keys():
                        sc.pp.highly_variable_genes(self.adata2, flavor="seurat_v3", n_top_genes=3000)
                        lsi(self.adata2, use_highly_variable=False, n_components=51)
                    self.adata2.obsm['feat'] = self.adata2.obsm['X_lsi'].copy()

        self.features = torch.FloatTensor(self.adata1.obsm['feat'].copy()).to(self.device)
        self.features2 = torch.FloatTensor(self.adata2.obsm['feat'].copy()).to(self.device)

        if 'adj' not in adata1.obsm.keys():
            construct_interaction(self.adata1, n_neighbors=self.k1)

        if 'adj3' not in adata1.obsm.keys():
            features_construct_graph2(self.adata1, k=self.k2)

        if 'adj' not in adata2.obsm.keys():
            features_construct_graph(self.adata2, k=self.k2)

        self.adj = self.adata1.obsm['adj']
        self.adj_gene = self.adata1.obsm['adj3']
        self.adj2 = self.adata2.obsm['adj']
        self.n_adj = self.adata1.obsm['n_adj']
        self.graph_neigh = torch.FloatTensor(
            self.adata1.obsm['graph_neigh'].copy() + np.eye(self.adj.shape[0])
        ).to(self.device)
        self.graph_neigh2 = torch.FloatTensor(
            self.adata2.obsm['graph_neigh'].copy() + np.eye(self.adj2.shape[0])
        ).to(self.device)
        self.graph_neigh3 = torch.FloatTensor(
            self.adata1.obsm['graph_neigh_gene'].copy() + np.eye(self.adj_gene.shape[0])
        ).to(self.device)

        self.node_num = self.features.shape[0]
        self.dim_input = self.features.shape[1]
        self.dim_input2 = self.features2.shape[1]
        self.dim_output = dim_output

        self.adj = preprocess_adj(self.adj)
        self.adj = torch.FloatTensor(self.adj).to(self.device)
        self.adj2 = preprocess_adj(self.adj2)
        self.adj2 = torch.FloatTensor(self.adj2).to(self.device)
        self.adj_gene = preprocess_adj(self.adj_gene)
        self.adj_gene = torch.FloatTensor(self.adj_gene).to(self.device)
        self.n_adj = torch.FloatTensor(self.n_adj).to(self.device)

    def train(self):
        torch.manual_seed(self.random_seed)
        torch.cuda.manual_seed(self.random_seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        self.model = Encoder(
            self.node_num,
            self.dim_input,
            self.dim_input2,
            self.dim_output,
            self.graph_neigh,
            self.graph_neigh2,
            n_clusters=self.n_clusters,
            K=self.K,
            hidden_size=self.hidden_size,
            proj_dim=self.proj_dim,
            seed=self.random_seed
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            self.learning_rate,
            weight_decay=self.weight_decay
        )

        print('Starting training on spatial multi-omics data...')
        print('Loss weights:')
        print(f'- Inter-view contrastive loss weight (inter_weight): {self.smi_weight}')
        print(f'- multi-views consistency contrastive loss weight (fused_weight): {self.fused_weight}')
        print(f'- Intra-view contrastive loss weight (intra_weight): {self.umi_weight}')

        self.model.train()
        losses_history = []

        for epoch in tqdm(range(self.epochs)):
            self.model.train()

            h1_gene, h1_spatial, h2_protein, h2_spatial, z1_gene, z1_spatial, z2_protein, z2_spatial, z_fusion = self.model(
                self.features,
                self.features2,
                self.adj_gene,
                self.adj2,
                self.adj
            )

            total_loss, losses = self.model.calculate_loss(
                z1_gene, z1_spatial, z2_protein, z2_spatial, z_fusion,
                smi_weight=self.smi_weight,
                fused_weight=self.fused_weight,
                umi_weight=self.umi_weight
            )

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

            losses_history.append(losses)

            if (epoch + 1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{self.epochs}], ' +
                      f'Total Loss: {losses["total_loss"]:.4f}, ' +
                      f'SMI Loss: {losses["smi_loss"]:.4f}, ' +
                      f'Fused Loss: {losses["fused_loss"]:.4f}, ' +
                      f'UMI Loss: {losses["umi_loss"]:.4f}')

        self.losses_history = losses_history

        self.model.eval()
        with torch.no_grad():
            h1_gene, h1_spatial, h2_protein, h2_spatial, _, _, _, _, z_fusion = self.model(
                self.features,
                self.features2,
                self.adj_gene,
                self.adj2,
                self.adj
            )

        self.adata1.obsm['X_gene'] = h1_gene.cpu().numpy()
        self.adata1.obsm['X_spatial'] = h1_spatial.cpu().numpy()
        self.adata2.obsm['X_protein'] = h2_protein.cpu().numpy()
        self.adata2.obsm['X_spatial'] = h2_spatial.cpu().numpy()
        self.adata1.obsm['emb'] = z_fusion.cpu().numpy()

        print('Training completed!')

        return self.adata1