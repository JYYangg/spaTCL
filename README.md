# SpaTCL: Triple Contrastive Learning for Integrating Spatial Multi-omics to Identify Spatial Domain

## 1. Overview

![An overview of UNICORN](./overview/overview.jpg "An overview of UNICORN")


## 2. Quick Start

Start by grabbing this source codes:

```bash
# Clone the repository
git clone https://github.com/JYYangg/UNICORN.git
cd UNICORN
```

## 3. Virtual environment

```
conda create -n UNICORN_env python=3.11
conda activate UNICORN_env
pip install -r UNICORN_requirement.txt
```

## 4. Tutorial

### 4-1 cut image and extract image feature

```bash
python image_tool.py --dataset DLPFC --name 151672 --size 224
```

### 4-2 calculate morphological similarity network

```bash
python deal_network.py --dataset DLPFC --name 151672 --distance cos --neighbor 6
```

### 4-3 train

```python
import os
import torch
import pandas as pd
import scanpy as sc
from sklearn import metrics
import multiprocessing as mp
import numpy as np
from UNICORN import *

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

dataset = '151672'
n_clusters = 5 if dataset in ['151669', '151670', '151671', '151672'] else 7

file_fold = f'./data/DLPFC/{dataset}'
adata = sc.read_visium(file_fold,
                       count_file='filtered_feature_bc_matrix.h5',
                       load_images=False)
adata.var_names_make_unique()
print(adata)

# Load feature matrix
feature_matrix = np.load(f'./output/emb_{dataset}.npy', allow_pickle=True)
feature_matrix

# Load adjacency matrix
adjacency_matrix = pd.read_csv(f'./output/cor_{dataset}_cos.csv', header=None)
adjacency_matrix = np.array(adjacency_matrix)
adjacency_matrix

# Define model
model = UNICORN(adata,
                feature_matrix,
                adjacency_matrix,
                device=device,
                learning_rate=0.01,
                weight_decay=0.0,
                epochs=800,
                dim_output=64,
                random_seed=65,
                alpha=15,
                beta=5,
                gama=15,
                eta=1,
                num1=4,
                num=4,
                enhance=True)

# Train model
adata = model.train()

# Clustering
from utils import clustering

radius = 50
tool = 'mclust'
if tool == 'mclust':
    clustering(adata, n_clusters, radius=radius, method=tool, refinement=False)
elif tool == 'leiden':
    clustering(adata,
               n_clusters,
               radius=radius,
               method=tool,
               start=0.01,
               end=2.0,
               increment=0.1,
               refinement=False)
```

## Contact

For any questions or issues, please open an issue on GitHub or contact [yangjiayu@cug.edu.cn]. 
