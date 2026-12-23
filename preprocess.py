import anndata
import scipy
import os
import ot
import torch
import random
import sklearn
import numpy as np
import scanpy as sc
import scipy.sparse as sp
from torch.backends import cudnn
#from scipy.sparse import issparse
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.neighbors import kneighbors_graph
from sklearn.decomposition import PCA
from typing import Optional

def compute_interaction(adj1, adj2, adj3=None):
    if adj3 is not None:
        adj1_bool = adj1 > 0
        adj2_bool = adj2 > 0
        adj3_bool = adj3 > 0

        intersection = adj1_bool & adj2_bool & adj3_bool
        complement = ~(adj1_bool | adj2_bool | adj3_bool)
    else:
        adj1_bool = adj1 > 0
        adj2_bool = adj2 > 0

        intersection = adj1_bool & adj2_bool
        complement = ~(adj1_bool | adj2_bool)

    intersection = intersection.float()
    complement = complement.float()

    return intersection, complement

def RNA_preprocess(adata, highly_genes=3000):
    print("start RNA preprocess")
    sc.pp.filter_genes(adata, min_cells=10)
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=highly_genes)
    adata = adata[:, adata.var['highly_variable']].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.scale(adata, zero_center=False, max_value=10)
    return adata

def tfidf(X):
    r"""
    TF-IDF normalization (following the Seurat v3 approach)
    """
    idf = X.shape[0] / X.sum(axis=0)
    if scipy.sparse.issparse(X):
        tf = X.multiply(1 / X.sum(axis=1))
        return tf.multiply(idf)
    else:
        tf = X / X.sum(axis=1, keepdims=True)
        return tf * idf 

def lsi(
        adata: anndata.AnnData, n_components: int = 20,
        use_highly_variable: Optional[bool] = None, **kwargs
       ) -> None:
    r"""
    LSI analysis (following the Seurat v3 approach)
    """
    if use_highly_variable is None:
        use_highly_variable = "highly_variable" in adata.var
    adata_use = adata[:, adata.var["highly_variable"]] if use_highly_variable else adata
    X = tfidf(adata_use.X)
    #X = adata_use.X
    X_norm = sklearn.preprocessing.Normalizer(norm="l1").fit_transform(X)
    X_norm = np.log1p(X_norm * 1e4)
    X_lsi = sklearn.utils.extmath.randomized_svd(X_norm, n_components, **kwargs)[0]
    X_lsi -= X_lsi.mean(axis=1, keepdims=True)
    X_lsi /= X_lsi.std(axis=1, ddof=1, keepdims=True)
    #adata.obsm["X_lsi"] = X_lsi
    adata.obsm["X_lsi"] = X_lsi[:,1:]

def pca(adata, use_reps=None, n_comps=10):

    """Dimension reduction with PCA algorithm"""

    from sklearn.decomposition import PCA
    from scipy.sparse.csc import csc_matrix
    from scipy.sparse.csr import csr_matrix
    pca = PCA(n_components=n_comps)
    if use_reps is not None:
       feat_pca = pca.fit_transform(adata.obsm[use_reps])
    else: 
       if isinstance(adata.X, csc_matrix) or isinstance(adata.X, csr_matrix):
          feat_pca = pca.fit_transform(adata.X.toarray()) 
       else:   
          feat_pca = pca.fit_transform(adata.X)

    return feat_pca

def filter_with_overlap_gene(adata, adata_sc):
    # remove all-zero-valued genes
    #sc.pp.filter_genes(adata, min_cells=1)
    #sc.pp.filter_genes(adata_sc, min_cells=1)

    if 'highly_variable' not in adata.var.keys():
       raise ValueError("'highly_variable' are not existed in adata!")
    else:    
       adata = adata[:, adata.var['highly_variable']]

    if 'highly_variable' not in adata_sc.var.keys():
       raise ValueError("'highly_variable' are not existed in adata_sc!")
    else:    
       adata_sc = adata_sc[:, adata_sc.var['highly_variable']]   

    # Refine `marker_genes` so that they are shared by both adatas
    genes = list(set(adata.var.index) & set(adata_sc.var.index))
    genes.sort()
    print('Number of overlap genes:', len(genes))

    adata.uns["overlap_genes"] = genes
    adata_sc.uns["overlap_genes"] = genes

    adata = adata[:, genes]
    adata_sc = adata_sc[:, genes]

    return adata, adata_sc

def permutation(feature):
    # fix_seed(FLAGS.random_seed)
    ids = np.arange(feature.shape[0])
    ids = np.random.permutation(ids)
    feature_permutated = feature[ids] 

    return feature_permutated 

def construct_interaction(adata, n_neighbors=3):
    """Constructing spot-to-spot interactive graph"""
    position = adata.obsm['spatial']

    # calculate distance matrix
    distance_matrix = ot.dist(position, position, metric='euclidean')
    n_spot = distance_matrix.shape[0]

    adata.obsm['distance_matrix'] = distance_matrix

    # find k-nearest neighbors
    interaction = np.zeros([n_spot, n_spot])
    for i in range(n_spot):
        vec = distance_matrix[i, :]
        distance = vec.argsort()
        for t in range(1, n_neighbors + 1):
            y = distance[t]
            interaction[i, y] = 1

    adata.obsm['graph_neigh'] = interaction

    #transform adj to symmetrical adj
    adj = interaction
    adj = adj + adj.T
    adj = np.where(adj>1, 1, adj)

    adata.obsm['adj'] = adj

    n_adj = np.ones([n_spot,n_spot]) - adj
    adata.obsm['n_adj'] = n_adj

def construct_interaction_KNN(adata, n_neighbors=3):
    position = adata.obsm['spatial']
    n_spot = position.shape[0]
    nbrs = NearestNeighbors(n_neighbors=n_neighbors+1).fit(position)
    _ , indices = nbrs.kneighbors(position)
    x = indices[:, 0].repeat(n_neighbors)
    y = indices[:, 1:].flatten()
    interaction = np.zeros([n_spot, n_spot])
    interaction[x, y] = 1

    adata.obsm['graph_neigh'] = interaction

    #transform adj to symmetrical adj
    adj = interaction
    adj = adj + adj.T
    adj = np.where(adj>1, 1, adj)

    adata.obsm['adj'] = adj
    print('Graph constructed!')   

def dopca(data, dim=50):
    return PCA(n_components=dim).fit_transform(data)

def features_construct_graph(adata, k=15, pca=None, mode="connectivity", metric="cosine"):
    print("start features construct graph")

    features = adata.X
    if scipy.sparse.issparse(features):
        features = features.toarray()

    if np.any(np.isnan(features)):
        print("Warning: NaN values detected in features, replacing with 0")
        features = np.nan_to_num(features, nan=0.0)

    if pca is not None:
        features = dopca(features, dim=pca)
        if np.any(np.isnan(features)):
            print("Warning: NaN values detected after PCA, replacing with 0")
            features = np.nan_to_num(features, nan=0.0)

    n_spot = features.shape[0]
    A = kneighbors_graph(features, k + 1, mode=mode, metric=metric, include_self=True)
    A = A.toarray()
    row, col = np.diag_indices_from(A)
    A[row, col] = 0

    adata.obsm['graph_neigh'] = A
    adj = A
    adj = adj + adj.T
    adj = np.where(adj>1, 1, adj)
    adata.obsm['adj'] = adj

    n_adj = np.ones([n_spot,n_spot]) - adj
    adata.obsm['n_adj'] = n_adj


def features_construct_graph2(adata, k=15, pca=None, mode="connectivity", metric="cosine"):
    print("start features construct graph")

    features = adata.obsm['feat']

    if np.any(np.isnan(features)):
        print("Warning: NaN values detected in features, replacing with 0")
        features = np.nan_to_num(features, nan=0.0)

    if pca is not None:
        features = dopca(features, dim=pca)
        if np.any(np.isnan(features)):
            print("Warning: NaN values detected after PCA, replacing with 0")
            features = np.nan_to_num(features, nan=0.0)

    n_spot = features.shape[0]
    A = kneighbors_graph(features, k + 1, mode=mode, metric=metric, include_self=True)
    A = A.toarray()
    row, col = np.diag_indices_from(A)
    A[row, col] = 0

    adata.obsm['graph_neigh_gene'] = A
    adj = A
    adj = adj + adj.T
    adj = np.where(adj>1, 1, adj)
    adata.obsm['adj3'] = adj

    n_adj = np.ones([n_spot,n_spot]) - adj
    adata.obsm['n_adj3'] = n_adj


def construct_interaction_img(adata, adjacency_matrix, num=6):
    n = adjacency_matrix.shape[0]
    matrix = np.zeros([n, n], dtype=np.float32)
    raw = adjacency_matrix.copy()
    for i in range(n):
        top_indices = np.argsort(-adjacency_matrix[i,])[:num]
        for j in top_indices:
            matrix[i,j] = 1

    adata.obsm['graph_neigh2'] = matrix

    adj2 = matrix
    adj2 = adj2 + adj2.T
    adj2 = np.where(adj2>1, 1, adj2)

    adata.obsm['adj2'] = adj2


def preprocess(adata):
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.scale(adata, zero_center=False, max_value=10)

def protein_preprocess(adata, inplace=True):
    print("start protein preprocess")
    if not inplace:
        adata = adata.copy()

    if scipy.sparse.issparse(adata.X):
        adata.X = adata.X.toarray()

    adata.X = np.nan_to_num(adata.X, nan=0.0)

    def seurat_clr(x):
        # TODO: support sparseness
        return np.log1p(x / np.sum(x) * 1e4)

    # CLR normalization
    adata.X = np.apply_along_axis(seurat_clr, 1, adata.X)

    # Scale data
    sc.pp.scale(adata, zero_center=False, max_value=10)

    return adata


def get_feature(adata, deconvolution=False):
    if deconvolution:
       adata_Vars = adata
    else:   
       adata_Vars =  adata[:, adata.var['highly_variable']] #(6050x3000)

    if isinstance(adata_Vars.X, csc_matrix) or isinstance(adata_Vars.X, csr_matrix):
       feat1 = adata_Vars.X.toarray()[:, ]
    else:
       feat1 = adata_Vars.X[:, ] #array(6050x3000)


    adata.obsm['feat1'] = feat1


def get_feature_protein(adata):
    feat2 = adata.X


    adata.obsm['feat2'] = feat2


def get_feature_img(adata, feature_matrix):
    feat2 = feature_matrix
    # feat_a2 = permutation(feat2) #(6050x32285)

    adata.obsm['feat2'] = feat2
    # adata.obsm['feat_a2'] = feat_a2


def add_contrastive_label(adata):
    # contrastive label
    n_spot = adata.n_obs
    one_matrix = np.ones([n_spot, 1])
    zero_matrix = np.zeros([n_spot, 1])
    label_CSL = np.concatenate([one_matrix, zero_matrix], axis=1)
    adata.obsm['label_CSL'] = label_CSL #[n_spot, 2]


def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    adj = adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt)
    return adj.toarray()

def preprocess_adj(adj):
    """Preprocessing of adjacency matrix for simple GCN model and conversion to tuple representation."""
    adj_normalized = normalize_adj(adj)+np.eye(adj.shape[0])
    return adj_normalized 

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)

def preprocess_adj_sparse(adj):
    adj = sp.coo_matrix(adj)
    adj_ = adj + sp.eye(adj.shape[0])
    rowsum = np.array(adj_.sum(1))
    degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -0.5).flatten())
    adj_normalized = adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
    return sparse_mx_to_torch_sparse_tensor(adj_normalized)    

def fix_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False

    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'