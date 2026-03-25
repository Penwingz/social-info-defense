# Dataset Download & Preparation Guide

## DATASET DETAILS & ACCESS

### Primary: wiki-talk-temporal

**Official Source:** Stanford Network Analysis Project (SNAP)  
**URL:** http://snap.stanford.edu/data/wiki-Talk.html  
**Format:** TSV (source, target, timestamp)  
**Size:** ~2.3GB raw, ~15GB processed

**Basic specs:**
- Nodes: ~2.4M (Wikipedia users)
- Edges: ~63M (directed talk page interactions)
- Time range: Jan 2001 - Oct 2019 (18+ years)
- Timestamps: UNIX epoch in seconds

```bash
# Quick download
wget http://snap.stanford.edu/data/wiki-Talk.txt.gz
gunzip wiki-Talk.txt.gz

# File structure:
# source user_id
# target user_id  
# timestamp (UNIX seconds)
```

**Loading in Python:**
```python
import pandas as pd
import networkx as nx

# Read edge list with timestamps
df = pd.read_csv('wiki-Talk.txt', sep='\t', header=None, 
                  names=['source', 'target', 'timestamp'], skiprows=4)

# Convert to temporal windows (monthly)
df['date'] = pd.to_datetime(df['timestamp'], unit='s')
df['month'] = df['date'].dt.to_period('M')

# Create graphs per month
for month, group in df.groupby('month'):
    G = nx.DiGraph()
    for _, row in group.iterrows():
        G.add_edge(row['source'], row['target'])
    # Use G for analysis
```

---

### Secondary: ogbn-mag (Heterogeneous)

**Official Source:** OGB (Open Graph Benchmark)  
**URL:** https://ogb.Stanford.edu/docs/nodeprop/#ogbn-mag  
**Package:** PyG (PyTorch Geometric) integration available

**Basic specs:**
- Papers: 228,169 nodes
- Authors: 1,629,629 nodes
- Venues: 35,522 nodes
- Edge types: paper→author, paper→venue, paper→cites, author→writes
- Publication dates: 1900-2020 (can use for temporal ordering)
- Features: Paper abstracts (384-dim embeddings)

```bash
# Install PyTorch Geometric
pip install torch torch-geometric

# Download using OGB utility
python -c "from ogb.nodeproppred import PygNodePropPredDataset; \
           dataset = PygNodePropPredDataset('ogbn-mag')"

# Alternative: Download manually from
# https://data.ogb.stanford.edu/data/nodeproppred/ogbn-mag.zip
```

**Loading in Python:**
```python
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.data import Data

# Load dataset
dataset = PygNodePropPredDataset('ogbn-mag')
data = dataset[0]

# Heterogeneous graph structure
print("Node types:", data.node_types)
print("Edge types:", data.edge_types)
print("Features:", data.x_dict, data.y_dict)

# Convert to homogeneous subgraphs for testing
# Subgraph 1: Citation network only (paper→paper)
# Subgraph 2: Paper + Author (mixed)
# Subgraph 3: Full (paper, author, venue)
```

---

## DATA PREPROCESSING SETUP

### Step 1: Create project data directory

```bash
cd /Users/Aadit/Documents/Projects/Social_information_network/example_SocialInfoNetwork
mkdir -p data/raw data/processed
cd data
```

### Step 2: Download wiki-talk

```bash
cd raw
wget http://snap.stanford.edu/data/wiki-Talk.txt.gz
gunzip wiki-Talk.txt.gz
# File size: ~1.4GB uncompressed
cd ..
```

### Step 3: Download ogbn-mag

```python
# save as download_ogb_data.py
from ogb.nodeproppred import PygNodePropPredDataset

dataset = PygNodePropPredDataset('ogbn-mag')
print("Dataset downloaded to ./data/raw/ogbn-mag")
print("Size (GB):", sum(f.stat().st_size for f in Path('data/raw').rglob('*')) / 1e9)
```

```bash
python download_ogb_data.py
```

### Step 4: Preprocess for MVP

```python
# save as preprocess_temporal_data.py

import pandas as pd
import networkx as nx
import pickle
from pathlib import Path

def preprocess_wiki_talk():
    """
    Convert raw wiki-talk to monthly temporal snapshots
    Output: {month_index: networkx.Graph}
    """
    df = pd.read_csv('data/raw/wiki-Talk.txt', sep='\t', 
                      header=None, names=['source', 'target', 'timestamp'],
                      skiprows=4, dtype={'source': int, 'target': int, 'timestamp': int})
    
    # Convert timestamps
    df['date'] = pd.to_datetime(df['timestamp'], unit='s')
    df['month'] = df['date'].dt.to_period('M')
    
    # Create snapshots (keep only months with >100 edges)
    snapshots = {}
    for month_idx, (month, group) in enumerate(df.groupby('month')):
        if len(group) > 100:  # Filter sparse months
            G = nx.DiGraph()
            G.add_edges_from(zip(group['source'], group['target']))
            snapshots[month_idx] = G
    
    # Save
    Path('data/processed').mkdir(exist_ok=True)
    with open('data/processed/wiki_talk_temporal_snapshots.pkl', 'wb') as f:
        pickle.dump(snapshots, f)
    
    print(f"Created {len(snapshots)} temporal snapshots")
    print(f"Snapshot sizes: {[len(G) for G in snapshots.values()][:5]}... (first 5)")
    
    return snapshots

def preprocess_ogbn_mag():
    """
    Create 3 heterogeneity-level subgraphs from ogbn-mag for MVP
    """
    from ogb.nodeproppred import PygNodePropPredDataset
    from torch_geometric.utils import to_networkx
    
    dataset = PygNodePropPredDataset('ogbn-mag')
    hetero_data = dataset[0]
    
    # Subgraph 1: Citation network only (homogeneous)
    citation_edges = hetero_data['paper', 'cites', 'paper'].edge_index
    G_citations = nx.DiGraph()
    for u, v in zip(citation_edges[0].tolist(), citation_edges[1].tolist()):
        G_citations.add_edge(int(u), int(v))
    
    # Save
    with open('data/processed/ogbn_mag_citations.pkl', 'wb') as f:
        pickle.dump(G_citations, f)
    
    print(f"Citation graph: {len(G_citations)} nodes, {len(G_citations.edges())} edges")
    
    return {'citations': G_citations}

if __name__ == '__main__':
    wiki_snapshots = preprocess_wiki_talk()
    ogb_subgraphs = preprocess_ogbn_mag()
```

```bash
python preprocess_temporal_data.py
```

---

## STORAGE REQUIREMENTS

| Dataset | Raw Size | Processed Size | Purpose |
|---------|----------|---|---|
| wiki-talk-temporal | 1.4GB | ~500MB (pickled snapshots) | Primary training |
| ogbn-mag | ~3GB | ~1GB (subgraphs) | Secondary validation |
| **Total** | **~4.4GB** | **~1.5GB** | Full MVP pipeline |

**Disk space needed:** 8GB min (raw + intermediate + results)

---

## VERIFICATION CHECKLIST

- [ ] Can load wiki-talk-temporal into pandas (df shape = 63M rows)
- [ ] Can create 180 monthly snapshots (years 2001-2019)
- [ ] Snapshots maintain connectivity (largest component size = 2M+ nodes)
- [ ] Can load and decompose ogbn-mag heterogeneous graph
- [ ] ogbn-mag citations subgraph has 228k papers + 2.5M citations
- [ ] Both datasets loaded to `data/processed/` directory

---

## QUICK START CODE

```python
# quick_load_datasets.py
import pickle
from pathlib import Path

# Load preprocessed wiki-talk temporal snapshots
with open('data/processed/wiki_talk_temporal_snapshots.pkl', 'rb') as f:
    wiki_temporal = pickle.load(f)

print(f"Loaded {len(wiki_temporal)} wiki-talk temporal snapshots")
print(f"Snapshot 0: {len(wiki_temporal[0])} nodes, {len(wiki_temporal[0].edges())} edges")

# Load ogbn-mag citation graph
with open('data/processed/ogbn_mag_citations.pkl', 'rb') as f:
    ogb_citations = pickle.load(f)

print(f"Loaded OGB citation graph: {len(ogb_citations)} nodes, {len(ogb_citations.edges())} edges")

# Ready for MVP!
```

---

## TROUBLESHOOTING

| Issue | Solution |
|-------|----------|
| Wiki-talk download timeout | Use mirror or try splitting download |
| OGB PyTorch dependency issue | Install CUDA-compatible torch first |
| Memory error loading large snapshots | Process month-by-month instead of all at once |
| Edge list parsing error | Check for UTF-8 encoding; use `encoding='utf-8'` in pd.read_csv |

---

## NEXT STEPS

1. ✅ Download both datasets
2. ✅ Preprocess to create temporal snapshots & subgraphs
3. → Start MVP Week 1: Data Processor module
4. → Extract baseline features (betweenness, clustering, etc.)
5. → Build Temporal State Manager (feature history buffer)

