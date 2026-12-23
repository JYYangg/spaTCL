import numpy as np
import pandas as pd
from sklearn import metrics
import scanpy as sc
import ot
from sklearn.decomposition import PCA
import torch
import random
from sklearn.preprocessing import OneHotEncoder
from numpy.random import randint
import os

def fix_seed(seed=41):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def regularization_loss(emb, adj, n_adj):
    mat = torch.sigmoid(cosine_similarity_emb(emb))  # .cpu()
    # mat = pd.DataFrame(mat.cpu().detach().numpy()).values

    # graph_neg = torch.ones(graph_nei.shape) - graph_nei

    neigh_loss = torch.mul(adj, torch.log(mat)).mean()
    neg_loss = torch.mul(n_adj, torch.log(1 - mat)).mean()
    pair_loss = -(neigh_loss + neg_loss) / 2
    return pair_loss

def cosine_similarity_emb(emb):
        mat = torch.matmul(emb, emb.T)
        norm = torch.norm(emb, p=2, dim=1).reshape((emb.shape[0], 1))
        mat = torch.div(mat, torch.matmul(norm, norm.T))
        if torch.any(torch.isnan(mat)):
            mat = _nan2zero(mat)
        mat = mat - torch.diag_embed(torch.diag(mat))
        return mat

def _nan2zero(x):
    return torch.where(torch.isnan(x), torch.zeros_like(x), x)

def get_mask(data_len, missing_rate=0.3, view_num=2):
    full_matrix = np.ones((int(data_len * (1 - missing_rate)), view_num))
    alldata_len = data_len - int(data_len * (1 - missing_rate))

    if alldata_len != 0:
        one_rate = 1.0 - missing_rate
        if one_rate <= (1 / view_num):
            enc = OneHotEncoder()
            view_preserve = enc.fit_transform(randint(0, view_num, size=(alldata_len, 1))).toarray()
            full_matrix = np.concatenate([view_preserve, full_matrix], axis=0)
            choice = np.random.choice(full_matrix.shape[0], size=full_matrix.shape[0], replace=False)
            matrix = full_matrix[choice]
            return matrix
        error = 1
        if one_rate == 1:
            matrix = randint(1, 2, size=(alldata_len, view_num))
            full_matrix = np.concatenate([matrix, full_matrix], axis=0)
            choice = np.random.choice(full_matrix.shape[0], size=full_matrix.shape[0], replace=False)
            matrix = full_matrix[choice]
            return matrix
        while error >= 0.005:
            enc = OneHotEncoder()
            view_preserve = enc.fit_transform(randint(0, view_num, size=(alldata_len, 1))).toarray()
            one_num = view_num * alldata_len * one_rate - alldata_len
            ratio = one_num / (view_num * alldata_len)
            matrix_iter = (randint(0, 100, size=(alldata_len, view_num)) < int(ratio * 100)).astype(np.int_)
            a = np.sum(((matrix_iter + view_preserve) > 1).astype(np.int_))
            one_num_iter = one_num / (1 - a / one_num)
            ratio = one_num_iter / (view_num * alldata_len)
            matrix_iter = (randint(0, 100, size=(alldata_len, view_num)) < int(ratio * 100)).astype(np.int_)
            matrix = ((matrix_iter + view_preserve) > 0).astype(np.int_)
            ratio = np.sum(matrix) / (view_num * alldata_len)
            error = abs(one_rate - ratio)
        full_matrix = np.concatenate([matrix, full_matrix], axis=0)

    choice = np.random.choice(full_matrix.shape[0], size=full_matrix.shape[0], replace=False)
    matrix = full_matrix[choice]
    return matrix

def transfer_similarity(dist1, dist2, mask):
    miss1 = (mask[:, 0] == False)
    miss2 = (mask[:, 1] == False)
    dist1[:, miss1] = 0
    dist1[miss1, :] = dist2[miss1, :]
    dist2[:, miss2] = 0
    dist2[miss2, :] = dist1[miss2, :]
    return dist1, dist2

def get_similarity_matrix(features, method='heat'):
    X = features
    dist = None

    if method == 'cosine':
        norm = np.sqrt(np.sum(X * X, axis=1))
        norm = norm.reshape(-1, 1)
        X_norm = X / norm
        dist = 1 - np.dot(X_norm, X_norm.T)
    elif method == 'heat':
        n = X.shape[0]
        dist = np.zeros((n, n))
        arr = np.sum(X * X, axis=1)
        t1 = np.repeat(arr.reshape(n, 1), n, axis=1)
        t2 = np.repeat(arr.reshape(1, n), n, axis=0)
        dist = t1 + t2 - 2 * np.dot(X, X.T)

        sum_dist = np.sum(dist) / (n * n - n)
        dist = np.exp(-dist / (2 * sum_dist))
        np.fill_diagonal(dist, 0)

    return dist

def get_miss_adjacency(features1, features2, mask, graph_neigh1=None, graph_neigh2=None):
    features1_np = features1.cpu().numpy() if isinstance(features1, torch.Tensor) else features1
    features2_np = features2.cpu().numpy() if isinstance(features2, torch.Tensor) else features2
    mask_np = mask.cpu().numpy() if isinstance(mask, torch.Tensor) else mask

    if graph_neigh1 is None or graph_neigh2 is None:
        dist1 = get_similarity_matrix(features1_np, 'heat')
        dist2 = get_similarity_matrix(features2_np, 'heat')

        dist1, dist2 = transfer_similarity(dist1, dist2, mask_np)

        return dist1, dist2
    else:
        graph_neigh1_np = graph_neigh1.cpu().numpy() if isinstance(graph_neigh1, torch.Tensor) else graph_neigh1
        graph_neigh2_np = graph_neigh2.cpu().numpy() if isinstance(graph_neigh2, torch.Tensor) else graph_neigh2

        miss1 = (mask_np[:, 0] == False)
        miss2 = (mask_np[:, 1] == False)

        for i in range(len(miss1)):
            if miss1[i]:
                graph_neigh1_np[i, :] = graph_neigh2_np[i, :]
                graph_neigh1_np[:, i] = graph_neigh2_np[:, i]

        for i in range(len(miss2)):
            if miss2[i]:
                graph_neigh2_np[i, :] = graph_neigh1_np[i, :]
                graph_neigh2_np[:, i] = graph_neigh1_np[:, i]

        return graph_neigh1_np, graph_neigh2_np

def mclust_R(adata, num_cluster, modelNames='EEE', used_obsm='emb_pca', random_seed=2020):
    """\
    Clustering using the mclust algorithm.
    The parameters are the same as those in the R package mclust.
    """

    np.random.seed(random_seed)
    import rpy2.robjects as robjects
    robjects.r.library("mclust")

    import rpy2.robjects.numpy2ri
    rpy2.robjects.numpy2ri.activate()
    r_random_seed = robjects.r['set.seed']
    r_random_seed(random_seed)
    rmclust = robjects.r['Mclust']

    res = rmclust(rpy2.robjects.numpy2ri.numpy2rpy(adata.obsm[used_obsm]), num_cluster, modelNames)
    mclust_res = np.array(res[-2])

    adata.obs['mclust'] = mclust_res
    adata.obs['mclust'] = adata.obs['mclust'].astype('int')
    adata.obs['mclust'] = adata.obs['mclust'].astype('category')
    return adata

def clustering(adata, n_clusters=7, radius=50, key='emb', method='mclust', start=0.1, end=3.0, increment=0.01, refinement=False):
    """\
    Spatial clustering based the learned representation.

    Parameters
    ----------
    adata : anndata
        AnnData object of scanpy package.
    n_clusters : int, optional
        The number of clusters. The default is 7.
    radius : int, optional
        The number of neighbors considered during refinement. The default is 50.
    key : string, optional
        The key of the learned representation in adata.obsm. The default is 'emb'.
    method : string, optional
        The tool for clustering. Supported tools include 'mclust', 'leiden', and 'louvain'. The default is 'mclust'.
    start : float
        The start value for searching. The default is 0.1.
    end : float
        The end value for searching. The default is 3.0.
    increment : float
        The step size to increase. The default is 0.01.
    refinement : bool, optional
        Refine the predicted labels or not. The default is False.

    Returns
    -------
    None.

    """
    pca = PCA(n_components=20, random_state=42)
    embedding = pca.fit_transform(adata.obsm['emb'].copy())
    adata.obsm['emb_pca'] = embedding

    if method == 'mclust':
       adata = mclust_R(adata, used_obsm='emb_pca', num_cluster=n_clusters)
       adata.obs['domain'] = adata.obs['mclust']
    elif method == 'leiden':
       res = search_res(adata, n_clusters, use_rep='emb_pca', method=method, start=start, end=end, increment=increment)
       sc.tl.leiden(adata, random_state=0, resolution=res)
       adata.obs['domain'] = adata.obs['leiden']
    elif method == 'louvain':
       res = search_res(adata, n_clusters, use_rep='emb_pca', method=method, start=start, end=end, increment=increment)
       sc.tl.louvain(adata, random_state=0, resolution=res)
       adata.obs['domain'] = adata.obs['louvain']

    if refinement:
       new_type = refine_label(adata, radius, key='domain')
       adata.obs['domain'] = new_type

def refine_label(adata, radius=50, key='label'):
    n_neigh = radius
    new_type = []
    old_type = adata.obs[key].values

    #calculate distance
    position = adata.obsm['spatial']
    distance = ot.dist(position, position, metric='euclidean')

    n_cell = distance.shape[0]

    for i in range(n_cell):
        vec = distance[i, :]
        index = vec.argsort()
        neigh_type = []
        for j in range(1, n_neigh+1):
            neigh_type.append(old_type[index[j]])
        max_type = max(neigh_type, key=neigh_type.count)
        new_type.append(max_type)

    new_type = [str(i) for i in list(new_type)]
    #adata.obs['label_refined'] = np.array(new_type)

    return new_type

def extract_top_value(map_matrix, retain_percent=0.1):
    '''\
    Filter out cells with low mapping probability

    Parameters
    ----------
    map_matrix : array
        Mapped matrix with m spots and n cells.
    retain_percent : float, optional
        The percentage of cells to retain. The default is 0.1.

    Returns
    -------
    output : array
        Filtered mapped matrix.

    '''

    #retain top 1% values for each spot
    top_k = retain_percent * map_matrix.shape[1]
    output = map_matrix * (np.argsort(np.argsort(map_matrix)) >= map_matrix.shape[1] - top_k)

    return output

def construct_cell_type_matrix(adata_sc):
    label = 'cell_type'
    n_type = len(list(adata_sc.obs[label].unique()))
    zeros = np.zeros([adata_sc.n_obs, n_type])
    cell_type = list(adata_sc.obs[label].unique())
    cell_type = [str(s) for s in cell_type]
    cell_type.sort()
    mat = pd.DataFrame(zeros, index=adata_sc.obs_names, columns=cell_type)
    for cell in list(adata_sc.obs_names):
        ctype = adata_sc.obs.loc[cell, label]
        mat.loc[cell, str(ctype)] = 1
    #res = mat.sum()
    return mat

def project_cell_to_spot(adata, adata_sc, retain_percent=0.1):
    '''\
    Project cell types onto ST data using mapped matrix in adata.obsm

    Parameters
    ----------
    adata : anndata
        AnnData object of spatial data.
    adata_sc : anndata
        AnnData object of scRNA-seq reference data.
    retrain_percent: float
        The percentage of cells to retain. The default is 0.1.
    Returns
    -------
    None.

    '''

    # read map matrix
    map_matrix = adata.obsm['map_matrix']   # spot x cell

    # extract top-k values for each spot
    map_matrix = extract_top_value(map_matrix) # filtering by spot

    # construct cell type matrix
    matrix_cell_type = construct_cell_type_matrix(adata_sc)
    matrix_cell_type = matrix_cell_type.values

    # projection by spot-level
    matrix_projection = map_matrix.dot(matrix_cell_type)

    # rename cell types
    cell_type = list(adata_sc.obs['cell_type'].unique())
    cell_type = [str(s) for s in cell_type]
    cell_type.sort()
    #cell_type = [s.replace(' ', '_') for s in cell_type]
    df_projection = pd.DataFrame(matrix_projection, index=adata.obs_names, columns=cell_type)  # spot x cell type

    #normalize by row (spot)
    df_projection = df_projection.div(df_projection.sum(axis=1), axis=0).fillna(0)

    #add projection results to adata
    adata.obs[df_projection.columns] = df_projection

def search_res(adata, n_clusters, method='leiden', use_rep='emb', start=0.1, end=3.0, increment=0.01):
    '''\
    Searching corresponding resolution according to given cluster number

    Parameters
    ----------
    adata : anndata
        AnnData object of spatial data.
    n_clusters : int
        Targetting number of clusters.
    method : string
        Tool for clustering. Supported tools include 'leiden' and 'louvain'. The default is 'leiden'.
    use_rep : string
        The indicated representation for clustering.
    start : float
        The start value for searching.
    end : float
        The end value for searching.
    increment : float
        The step size to increase.

    Returns
    -------
    res : float
        Resolution.

    '''
    print('Searching resolution...')
    label = 0
    sc.pp.neighbors(adata, n_neighbors=50, use_rep=use_rep)
    for res in sorted(list(np.arange(start, end, increment)), reverse=True):
        if method == 'leiden':
           sc.tl.leiden(adata, random_state=0, resolution=res)
           count_unique = len(pd.DataFrame(adata.obs['leiden']).leiden.unique())
           print('resolution={}, cluster number={}'.format(res, count_unique))
        elif method == 'louvain':
           sc.tl.louvain(adata, random_state=0, resolution=res)
           count_unique = len(pd.DataFrame(adata.obs['louvain']).louvain.unique())
           print('resolution={}, cluster number={}'.format(res, count_unique))
        if count_unique == n_clusters:
            label = 1
            break

    assert label == 1, "Resolution is not found. Please try bigger range or smaller step!."

    return res

def calculate_icc(adata, modality='emb', cluster_col='domain', random_state=42):
    np.random.seed(random_state)

    X = adata.obsm[modality]
    y = adata.obs[cluster_col].astype('category').cat.codes.values

    cluster_ids = np.unique(y)
    n_clusters = len(cluster_ids)
    n_samples = X.shape[0]

    global_mean = np.mean(X, axis=0)
    global_cov = np.cov(X, rowvar=False)

    within_cov = np.zeros_like(global_cov)
    between_cov = np.zeros_like(global_cov)

    for cluster_id in cluster_ids:
        cluster_samples = X[y == cluster_id]
        n_cluster_samples = cluster_samples.shape[0]

        if n_cluster_samples > 1:
            cluster_cov = np.cov(cluster_samples, rowvar=False)
            within_cov += (n_cluster_samples - 1) * cluster_cov / (n_samples - n_clusters)

        cluster_mean = np.mean(cluster_samples, axis=0)
        mean_diff = cluster_mean - global_mean
        between_cov += n_cluster_samples * np.outer(mean_diff, mean_diff) / (n_clusters - 1)

    # ICC = trace(between_cov) / trace(between_cov + within_cov)
    icc = np.trace(between_cov) / np.trace(between_cov + within_cov)

    return icc