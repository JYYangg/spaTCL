# SpaTCL: Triple Contrastive Learning for Integrating Spatial Multi-omics to Identify Spatial Domain

## 1. Overview

![An overview of spaTCL](./overview.png "An overview of spaTCL")


## 2. Quick Start

Start by grabbing this source codes:

```bash
# Clone the repository
git clone https://github.com/JYYangg/spaTCL.git
cd spaTCL
```

## 3. Virtual environment

```
conda create -n spaTCL_env python=3.12
conda activate spaTCL_env
pip install -r spaTCL_requirement.txt
```

## 4. Tutorial
```python
import os
import torch
import pandas as pd
import scanpy as sc
from sklearn import metrics
import multiprocessing as mp
from spaTCL import *

device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
os.environ['R_HOME'] = 'D:\\R\\R-4.3.2'

dataset = 'HLA1'
n_clusters = 6

# Load feature matrix
file_fold = '/content/data/' + dataset + '/'
adata_omics1 = sc.read_h5ad(file_fold + 'adata_RNA.h5ad')
adata_omics2 = sc.read_h5ad(file_fold + 'adata_ADT.h5ad')
adata_omics1.var_names_make_unique()
adata_omics2.var_names_make_unique()

# Define model
model = spaTCL(
        adata_omics1,
        adata_omics2,
        device=device,
        learning_rate=0.01,
        weight_decay=0.00,
        epochs=200,
        dim_input=3000,
        dim_output=64,
        random_seed = 41,
        dataset = dataset,
        k1 = 10,
        k2 = 5,
        n_clusters = n_clusters,
        batch_size = 256,
        K = 6,
        hidden_size = 256,
        proj_dim = 128,
        smi_weight = 10,
        fused_weight = 1,
        umi_weight = 0
        )

# Train model
adata = model.train()

# Clustering
from utils import clustering

radius = 50
tool = 'leiden'

if tool == 'mclust':
   clustering(adata, n_clusters, radius=radius, method=tool, refinement=False)
elif tool == 'leiden':
   clustering(adata, n_clusters, radius=radius, method=tool, start=0.01, end=2.0, increment=0.05, refinement=False)
```
