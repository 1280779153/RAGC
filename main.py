import os
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter
from matplotlib import ticker
from torch_geometric.data import Data

from torch_geometric.nn import GCNConv
from torch_geometric.datasets import WikipediaNetwork, WebKB, Actor, Planetoid, Flickr, AttributedGraphDataset
from torch_geometric.utils import (
    to_undirected, to_scipy_sparse_matrix, coalesce,
    get_laplacian, to_dense_adj
)

import time
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import matplotlib.pyplot as plt

try:
    from vis import (
        compute_merged_distances,
        analyze_merged_pair_distances,
        compute_sd_standard
    )
except ImportError:
    pass


os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
warnings.filterwarnings("ignore")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Utilities for estimating homophily and edge purity
# ============================================================
def estimate_homophily(data):
    row, col = data.edge_index
    return (data.y[row] == data.y[col]).float().mean().item()

def get_unique_undirected_edges(edge_index):
    """Return each non-self undirected edge exactly once."""
    row, col = edge_index

    # edge_index has been symmetrized, so row < col keeps one direction
    mask = row < col

    return row[mask], col[mask]


def compute_edge_purity(edge_index, cmap, y, tr_mask=None):
    row, col = edge_index

    undirected_mask = row < col
    row = row[undirected_mask]
    col = col[undirected_mask]

    if tr_mask is not None:
        valid = tr_mask[row] & tr_mask[col]
        row = row[valid]
        col = col[valid]

    internal = cmap[row] == cmap[col]
    row_i = row[internal]
    col_i = col[internal]

    if row_i.numel() == 0:
        return 0.0, 0.0, 0

    same_label = (y[row_i] == y[col_i]).float()

    edge_purity = same_label.mean().item()
    edge_impurity = 1.0 - edge_purity

    return edge_purity, edge_impurity, row_i.numel()


def plot_tsne_coarsening_quality(
    x,
    cmap,
    y,
    num_c,
    ds_name,
    save_path=None
):
    from sklearn.manifold import TSNE

    X_np = x.float().cpu().numpy()
    y_np = y.cpu().numpy()
    cmap_np = cmap.cpu().numpy()

    max_nodes = 3000

    if X_np.shape[0] > max_nodes:
        idx = np.random.choice(
            X_np.shape[0],
            max_nodes,
            replace=False
        )

        X_np = X_np[idx]
        y_np = y_np[idx]
        cmap_np = cmap_np[idx]

    print(f"Running t-SNE for {ds_name}...")

    tsne = TSNE(
        n_components=2,
        random_state=42,
        perplexity=30,
        n_iter=1000
    )

    X_2d = tsne.fit_transform(X_np)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6)
    )

    axes[0].scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        c=y_np,
        cmap="tab10",
        s=8,
        alpha=0.7
    )

    axes[0].set_title(
        f"{ds_name}: Original\n(colored by true label)",
        fontsize=12
    )
    axes[0].axis("off")

    axes[1].scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        c=cmap_np % 20,
        cmap="tab20",
        s=8,
        alpha=0.7
    )

    axes[1].set_title(
        f"{ds_name}: After Coarsening\n"
        f"(colored by supernode assignment)",
        fontsize=12
    )

    axes[1].axis("off")

    plt.suptitle(
        "Coarsening Quality Visualization (50% Compression)",
        fontsize=13
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()


@torch.no_grad()
def pair_dot_batched(features, left, right, batch_size=None):
    """Pair dot products with bounded temporary feature storage."""
    if batch_size is None:
        batch_size = max(1, int(os.environ.get("RAGC_PAIR_BATCH", "256")))
    result = torch.empty(left.numel(), device=features.device, dtype=torch.float32)
    for start in range(0, left.numel(), batch_size):
        end = min(start + batch_size, left.numel())
        result[start:end] = (
            features[left[start:end]] * features[right[start:end]]
        ).sum(dim=1).float()
    return result


def fuel_homophily_estimate(data, X_norm):
    """
    Estimate h_feat using

        m_ref = min(N, |E|),

    where |E| counts unique undirected edges.
    """
    N = data.num_nodes
    device = X_norm.device

    edge_u, edge_v = get_unique_undirected_edges(
        data.edge_index
    )

    num_edges = edge_u.numel()

    if num_edges == 0:
        return 0.5

    # Paper definition: m_ref = min(N, |E|)
    m_ref = min(N, num_edges)

    # S_e: distinct original edges sampled without replacement
    perm = torch.randperm(
        num_edges,
        device=device
    )[:m_ref]

    row_s = edge_u[perm]
    col_s = edge_v[perm]

    edge_sim = pair_dot_batched(X_norm, row_s, col_s)

    # S_r: m_ref non-self node pairs, sampled with replacement
    rand_a = torch.randint(
        0,
        N,
        (m_ref,),
        device=device
    )

    # Sample uniformly from all nodes except rand_a
    rand_b = torch.randint(
        0,
        N - 1,
        (m_ref,),
        device=device
    )

    rand_b = rand_b + (
        rand_b >= rand_a
    ).long()

    # Convert to unordered pairs
    rand_u = torch.minimum(
        rand_a,
        rand_b
    )

    rand_v = torch.maximum(
        rand_a,
        rand_b
    )

    rand_sim = pair_dot_batched(X_norm, rand_u, rand_v)

    tau = rand_sim.median()

    h_feat = (
        edge_sim > tau
    ).float().mean().item()

    return float(h_feat)



def build_RAGC_cache(data, d=32):
    N = data.num_nodes

    X = data.x.float()
    X_norm = F.normalize(
        X,
        p=2,
        dim=-1
    )

    row, col = data.edge_index

    deg = torch_scatter.scatter_add(
        torch.ones(
            row.size(0),
            device=X.device
        ),
        row,
        dim=0,
        dim_size=N
    ).clamp(min=1.0)

    deg_inv_sqrt = deg.pow(-0.5)

    weight = (
        deg_inv_sqrt[row] *
        deg_inv_sqrt[col]
    )

    torch.manual_seed(42)

    R = torch.randn(
        N,
        d,
        device=X.device
    )

    Z1 = torch_scatter.scatter_add(
        weight.unsqueeze(1) * R[col],
        row,
        dim=0,
        dim_size=N
    )

    Z2 = torch_scatter.scatter_add(
        weight.unsqueeze(1) * Z1[col],
        row,
        dim=0,
        dim_size=N
    )

    Z_norm = F.normalize(
        Z2,
        p=2,
        dim=-1
    )

    # FUEL-style unsupervised homophily estimation
    h_feat = fuel_homophily_estimate(
        data,
        X_norm
    )

    # ========================================================
    # Full RAGC:
    # Adaptively combine X and Z
    #
    # w_x = h_feat
    # w_z = 1 - h_feat
    # ========================================================
    h = float(h_feat)
    h = min(
        max(h, 0.0),
        1.0
    )

    w_x = h
    w_z = 1.0 - h

    # Construct the same normalized concatenation a few rows at a time.
    E = torch.empty((N, X_norm.size(1) + Z_norm.size(1)),
                    device=X.device, dtype=X_norm.dtype)
    feature_rows = max(1, int(os.environ.get("RAGC_PAIR_BATCH", "256")))
    for start in range(0, N, feature_rows):
        end = min(start + feature_rows, N)
        E[start:end] = F.normalize(torch.cat(
            [w_x * X_norm[start:end], w_z * Z_norm[start:end]], dim=-1
        ), p=2, dim=-1)

    return {
        "E": E,
        "h_feat": h_feat,
        "weights": {
            "w_x": w_x,
            "w_z": w_z
        }
    }


# ============================================================
# Utility function: scatter max
# ============================================================
def safe_scatter_max(
    src,
    index,
    dim_size
):
    if dim_size == 0:
        return torch.empty(
            0,
            device=src.device,
            dtype=src.dtype
        )

    out, _ = torch_scatter.scatter_max(
        src,
        index,
        dim=0,
        dim_size=dim_size
    )

    out[out < -1e20] = 0.0

    return out


# ============================================================
# Sample two-hop node pairs
# ============================================================
def sample_two_hop_pairs(
    edge_index,
    N,
    num_sample,
    device
):
    row, col = edge_index

    if row.numel() == 0:
        return (
            torch.empty(
                0,
                dtype=torch.long,
                device=device
            ),
            torch.empty(
                0,
                dtype=torch.long,
                device=device
            ),
        )

    order = torch.argsort(row)

    row_s = row[order]
    col_s = col[order]

    deg = torch_scatter.scatter_add(
        torch.ones(
            row_s.numel(),
            device=device
        ),
        row_s,
        dim=0,
        dim_size=N
    ).long()

    ptr = torch.zeros(
        N + 1,
        dtype=torch.long,
        device=device
    )

    ptr[1:] = torch.cumsum(
        deg,
        dim=0
    )

    e_num = row.numel()

    idx1 = torch.randint(
        0,
        e_num,
        (num_sample,),
        device=device
    )

    src = row[idx1]
    mid = col[idx1]

    mid_deg = deg[mid].clamp(min=1)

    rand_offset = torch.floor(
        torch.rand(
            num_sample,
            device=device
        ) * mid_deg.float()
    ).long()

    dst = col_s[
        ptr[mid] + rand_offset
    ]

    valid = src != dst

    return src[valid], dst[valid]


# ============================================================
# Estimate source preference rho without supervision
# ============================================================
def estimate_source_preference_rho(
    data,
    E,
    h_feat=None
):
    """
    Estimate rho using

        m_ref = min(N, |E|),

    where |E| counts unique undirected edges.
    """
    N = data.num_nodes
    device = E.device

    edge_u, edge_v = get_unique_undirected_edges(
        data.edge_index
    )

    num_edges = edge_u.numel()

    if num_edges == 0:
        return (
            torch.tensor(
                0.0,
                device=device
            ),
            {
                "rho": 0.0
            }
        )

    # Paper definition: m_ref = min(N, |E|)
    m_ref = min(N, num_edges)

    # S_1: distinct original edges sampled without replacement
    perm = torch.randperm(
        num_edges,
        device=device
    )[:m_ref]

    u1 = edge_u[perm]
    v1 = edge_v[perm]

    sim_1hop = pair_dot_batched(E, u1, v1)

    # S_2: m_ref two-hop sampling trials
    u2, v2 = sample_two_hop_pairs(
        data.edge_index,
        N=N,
        num_sample=m_ref,
        device=device
    )

    # The paper sets rho = 0 if either collection is empty
    if u2.numel() == 0:
        return (
            torch.tensor(
                0.0,
                device=device
            ),
            {
                "mu_1hop": sim_1hop.mean().item(),
                "mu_2hop": float("nan"),
                "local_diff": 0.0,
                "rho": 0.0,
            }
        )

    sim_2hop = pair_dot_batched(E, u2, v2)

    mu_1 = sim_1hop.mean()
    mu_2 = sim_2hop.mean()

    std_ref = torch.cat(
        [
            sim_1hop,
            sim_2hop
        ],
        dim=0
    ).std(
        unbiased=False
    ).clamp(
        min=1e-6
    )

    local_diff = (
        mu_1 - mu_2
    ) / std_ref

    rho = torch.tanh(
        local_diff
    )

    stat = {
        "mu_1hop": mu_1.item(),
        "mu_2hop": mu_2.item(),
        "local_diff": local_diff.item(),
        "rho": rho.item(),
    }

    return rho, stat



def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ============================================================
# Full RAGC coarsening
#
# Fixed configuration:
#   1. KNN and graph candidates
#   2. Source-adaptive rho
#   3. hub_alpha = 0
# ============================================================
def RAGC_coarsen(
    data,
    base_cache,
    ratio,
    tr_mask=None,
    # hub_alpha=0.0,
    debug_reliability=False
):
    """
    Full RAGC graph coarsening.

    score(u,v) =
        similarity(u,v)
        + rho * source_sign
        - hub_penalty

    Here:
        source_sign = +1 for an original graph edge.
        source_sign = -1 for a KNN-only candidate edge.
    """

    N = data.num_nodes
    device = data.edge_index.device

    E = base_cache["E"]

    k_target = max(
        int(N * ratio),
        1
    )

    target_matches = (
        N - k_target
    )

    if target_matches == 0:
        return (
            N,
            torch.arange(
                N,
                device=device
            )
        )

    dynamic_K = int(
        np.ceil(
            target_matches /
            k_target
        )
    )

    # ========================================================
    # KNN candidates
    # ========================================================
    use_half = (
        device.type == "cuda"
    )

    E_sim = (
        E.half()
        if use_half
        else E
    )

    NEG_INF = torch.finfo(
        E_sim.dtype
    ).min

    row_list = []
    col_list = []
    val_list = []
    mean_list = []

    chunk_size = max(1, int(os.environ.get("RAGC_KNN_BLOCK", "128")))

    for start in range(
        0,
        N,
        chunk_size
    ):
        end = min(
            N,
            start + chunk_size
        )

        sim = torch.mm(
            E_sim[start:end],
            E_sim.t()
        )

        local_idx = torch.arange(
            end - start,
            device=device
        )

        global_idx = torch.arange(
            start,
            end,
            device=device
        )

        # Exclude self-matches
        sim[
            local_idx,
            global_idx
        ] = NEG_INF

        vals, indices = torch.topk(
            sim,
            dynamic_K,
            dim=1
        )

        u = torch.arange(
            start,
            end,
            device=device
        ).unsqueeze(1).expand_as(
            indices
        )

        row_list.append(
            u.flatten()
        )

        col_list.append(
            indices.flatten()
        )

        val_list.append(
            vals.flatten().float()
        )

        mean_list.append(
            vals.float().mean(
                dim=1
            )
        )
        del sim  # Release this block before allocating the next one.

    knn_row = torch.cat(
        row_list
    )

    knn_col = torch.cat(
        col_list
    )

    knn_mean = torch.cat(
        mean_list
    ).float()

    # ========================================================
    # Construct KNN and original-graph candidates
    # ========================================================
    ku = torch.minimum(
        knn_row,
        knn_col
    )

    kv = torch.maximum(
        knn_row,
        knn_col
    )

    k_valid = ku != kv

    ku = ku[k_valid]
    kv = kv[k_valid]

    gr, gc = data.edge_index

    gu = torch.minimum(
        gr,
        gc
    )

    gv = torch.maximum(
        gr,
        gc
    )

    g_valid = gu != gv

    gu = gu[g_valid]
    gv = gv[g_valid]

    all_u = torch.cat(
        [
            ku,
            gu
        ]
    )

    all_v = torch.cat(
        [
            kv,
            gv
        ]
    )

    all_keys_raw = (
        all_u.long() * N +
        all_v.long()
    )

    # KNN = 0
    # Graph = 1
    src_graph = torch.cat(
        [
            torch.zeros(
                ku.numel(),
                device=device,
                dtype=torch.float32
            ),
            torch.ones(
                gu.numel(),
                device=device,
                dtype=torch.float32
            )
        ]
    )

    unique_keys, inverse = torch.unique(
        all_keys_raw,
        return_inverse=True
    )

    is_graph = safe_scatter_max(
        src_graph,
        inverse,
        unique_keys.numel()
    )

    u_t = (
        unique_keys // N
    )

    v_t = (
        unique_keys % N
    )

    # ========================================================
    # Unified candidate scoring
    # ========================================================
    base_sim = pair_dot_batched(E, u_t, v_t)

    current_h_feat = base_cache.get(
        "h_feat",
        0.5
    )

    rho, rho_stat = estimate_source_preference_rho(
        data,
        E,
        current_h_feat
    )

    source_sign = torch.where(
        is_graph > 0.5,
        torch.ones_like(
            is_graph
        ),
        -torch.ones_like(
            is_graph
        )
    )

    # ========================================================
    # Full RAGC score
    #
    # score =
    #     base_similarity
    #     + rho * source_sign
    #     - hub_penalty
    # ========================================================
    source_adapt = (
        rho * source_sign
    )

    # hub_penalty = (
    #     hub_alpha *
    #     (
    #         knn_mean[u_t] +
    #         knn_mean[v_t]
    #     )
    # )

    pair_score = (
        base_sim +
        source_adapt
    )

    # ========================================================
    # Extract sorted candidate edges
    # ========================================================
    if u_t.numel() > 0:
        order = torch.argsort(
            pair_score,
            descending=True
        )

        eu_list = (
            u_t[order]
            .cpu()
            .numpy()
            .tolist()
        )

        ev_list = (
            v_t[order]
            .cpu()
            .numpy()
            .tolist()
        )

    else:
        eu_list = []
        ev_list = []

    # ========================================================
    # Greedy coarsening on the Python side
    # ========================================================
    parent = list(
        range(N)
    )

    cluster_size = [
        1
    ] * N

    reductions = 0

    # avg_req_size = (
    #     1.0 / ratio
    #     if ratio > 0
    #     else 100.0
    # )
    #
    # schedules = sorted(
    #     set(
    #         s
    #         for s in [
    #             2,
    #             3,
    #             4,
    #             int(avg_req_size * 2),
    #             int(avg_req_size * 4),
    #             target_matches + 1
    #         ]
    #         if s > 0
    #     )
    # )

    schedules = range(
        2,
        target_matches + 2
    )

    active_edges = list(
        zip(
            eu_list,
            ev_list
        )
    )

    for max_c_size in schedules:

        if (
            reductions >= target_matches
            or not active_edges
        ):
            break

        next_edges = []

        for u, v in active_edges:

            pu = u

            while parent[pu] != pu:
                parent[pu] = parent[
                    parent[pu]
                ]
                pu = parent[pu]

            pv = v

            while parent[pv] != pv:
                parent[pv] = parent[
                    parent[pv]
                ]
                pv = parent[pv]

            if pu == pv:
                continue

            su = cluster_size[pu]
            sv = cluster_size[pv]

            if su + sv > max_c_size:
                next_edges.append(
                    (u, v)
                )
                continue

            if su < sv:
                pu, pv = pv, pu
                su, sv = sv, su

            parent[pv] = pu

            cluster_size[pu] = (
                su + sv
            )

            reductions += 1

            if reductions >= target_matches:
                break

        active_edges = next_edges

    if reductions < target_matches:
        warnings.warn(
            f"Coarsening target not met! "
            f"Achieved "
            f"{reductions}/"
            f"{target_matches} merges. "
            f"Dataset size "
            f"{data.y.shape[0]} "
            f"and ratio {ratio}."
        )

    parent_np = np.asarray(
        parent,
        dtype=np.int32
    )

    while True:
        next_parent = (
            parent_np[parent_np]
        )

        if np.array_equal(
            parent_np,
            next_parent
        ):
            break

        parent_np = next_parent

    unique_roots, cmap_np = np.unique(
        parent_np,
        return_inverse=True
    )

    cmap = torch.from_numpy(
        cmap_np
    ).to(
        device
    )

    return (
        len(unique_roots),
        cmap
    )


# ============================================================
# Build the coarsened graph
# ============================================================
def build_coarse_graph(
    x_orig,
    edge_index,
    cmap,
    num_c
):
    N = x_orig.size(0)
    device = x_orig.device

    cx = torch_scatter.scatter_mean(
        x_orig.float(),
        cmap,
        dim=0,
        dim_size=num_c
    )

    L_index, L_val = get_laplacian(
        edge_index,
        normalization=None,
        num_nodes=N
    )

    L = torch.sparse_coo_tensor(
        L_index,
        L_val,
        (N, N),
        device=device
    ).coalesce()

    p_values = torch.ones(
        N,
        device=device
    )

    p_indices = torch.stack(
        [
            cmap,
            torch.arange(
                N,
                device=device
            )
        ],
        dim=0
    )

    P = torch.sparse_coo_tensor(
        p_indices,
        p_values,
        (num_c, N),
        device=device
    ).coalesce()

    PL = torch.sparse.mm(
        P,
        L
    )

    Lc = torch.sparse.mm(
        PL,
        P.transpose(
            0,
            1
        )
    )

    Lc = Lc.coalesce()

    row, col = Lc.indices()
    val = Lc.values()

    offdiag_mask = (
        row != col
    )

    a_row = row[
        offdiag_mask
    ]

    a_col = col[
        offdiag_mask
    ]

    a_val = (
        -val[offdiag_mask]
    ).clamp(
        min=0
    )

    nz_mask = (
        a_val > 0
    )

    ce = torch.stack(
        [
            a_row[nz_mask],
            a_col[nz_mask]
        ],
        dim=0
    )

    ew = a_val[
        nz_mask
    ]

    ce, ew = coalesce(
        ce,
        ew,
        num_nodes=num_c
    )

    return cx, ce, ew


def build_coarse_labels(
    cmap,
    y,
    tr_mask,
    num_c,
    num_classes
):
    tr_idx = tr_mask.nonzero(
        as_tuple=True
    )[0]

    if tr_idx.numel() == 0:
        return torch.full(
            (num_c,),
            -1,
            dtype=torch.long,
            device=device
        )

    tc = cmap[tr_idx]

    ty = y[
        tr_idx
    ].long().clamp(
        0,
        num_classes - 1
    )

    vote = torch_scatter.scatter_add(
        F.one_hot(
            ty,
            num_classes
        ).float(),
        tc,
        dim=0,
        dim_size=num_c
    )

    has_tr = (
        vote.sum(dim=1) > 0
    )

    labs = vote.argmax(
        dim=1
    ).long()

    labs[~has_tr] = -1

    return labs


# ============================================================
# GCN model
# ============================================================
class GNNModel(nn.Module):
    def __init__(
        self,
        in_ch,
        hid,
        out_ch
    ):
        super().__init__()

        self.conv1 = GCNConv(
            in_ch,
            hid
        )

        self.conv2 = GCNConv(
            hid,
            out_ch
        )

    def forward(
        self,
        x,
        edge_index,
        ew=None
    ):
        x = F.relu(
            self.conv1(
                x,
                edge_index,
                ew
            )
        )

        x = F.dropout(
            x,
            0.5,
            training=self.training
        )

        x = self.conv2(
            x,
            edge_index,
            ew
        )

        return F.log_softmax(
            x,
            dim=1
        )


# ============================================================
# Data loading
# ============================================================
def load_local_crocodile_raw(dataset_root):
    """Read the SNAP/MUSAE Crocodile CSV/JSON release, aligning by node ID."""
    import csv
    import json

    folders = []
    if os.environ.get("CROCODILE_DIR"):
        folders.append(os.environ["CROCODILE_DIR"])
    folders.extend([
        os.path.join(dataset_root, "crocodile"),
        os.path.join(dataset_root, "wikipedia", "crocodile"),
        os.path.join(dataset_root, "WikipediaNetwork", "crocodile", "raw"),
        r"C:/Users/付豪玉/Desktop/文字转语音/wikipedia/crocodile",
    ])
    filenames = ["musae_crocodile_edges.csv", "musae_crocodile_features.json",
                 "musae_crocodile_target.csv"]
    folder = next((p for p in folders if all(
        os.path.isfile(os.path.join(p, f)) for f in filenames)), None)
    if folder is None:
        raise FileNotFoundError(
            "Crocodile raw files not found. Put " + ", ".join(filenames) +
            " in dataset/crocodile, or set CROCODILE_DIR to their folder."
        )
    with open(os.path.join(folder, filenames[1]), encoding="utf-8-sig") as f:
        feature_dict = json.load(f)
    with open(os.path.join(folder, filenames[2]), encoding="utf-8-sig", newline="") as f:
        targets = {int(row["id"]): float(row["target"])
                   for row in csv.DictReader(f)}
    ids = sorted(targets)
    if ids != list(range(len(ids))) or set(map(int, feature_dict)) != set(ids):
        raise ValueError("Crocodile target/feature node IDs are missing or inconsistent.")
    n = len(ids)
    feature_dim = max((int(j) for values in feature_dict.values() for j in values),
                      default=-1) + 1
    if feature_dim == 0:
        raise ValueError("Crocodile has no node features.")
    x = torch.zeros((n, feature_dim), dtype=torch.float32)
    for node, values in feature_dict.items():
        if values:
            x[int(node), torch.tensor(values, dtype=torch.long)] = 1.0
    with open(os.path.join(folder, filenames[0]), encoding="utf-8-sig", newline="") as f:
        edges = [(int(row["id1"]), int(row["id2"])) for row in csv.DictReader(f)]
    edge_index = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).t().contiguous()
    if edge_index.numel() and (int(edge_index.min()) < 0 or int(edge_index.max()) >= n):
        raise ValueError("Crocodile edge endpoint is outside the node range.")
    y = torch.tensor([targets[i] for i in ids], dtype=torch.float64)
    print(f"Reading local Crocodile files: {folder}")
    return Data(x=x, y=y, edge_index=edge_index)


def load_data(name):
    # Resolve dataset paths relative to this script, not the working directory.
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
    path = os.environ.get("RAGC_DATA_DIR", path) + os.sep
    nl = name.lower().replace("-", "_")

    if nl in ["chameleon_filtered", "squirrel_filtered"]:
        npz_path = os.path.join(path, nl + ".npz")
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(f"Filtered dataset not found: {npz_path}")

        with np.load(npz_path, allow_pickle=False) as arrays:
            x = torch.tensor(arrays["node_features"], dtype=torch.float32)
            y = torch.tensor(arrays["node_labels"], dtype=torch.long).reshape(-1)
            edge_index = torch.tensor(arrays["edges"], dtype=torch.long).t().contiguous()
            data = Data(x=x, y=y, edge_index=edge_index)
            # Official masks are [10, N]; PyG convention is [N, 10].
            # The existing main loop still uses its own seeded random splits.
            for key in ["train_masks", "val_masks", "test_masks"]:
                if key in arrays:
                    setattr(data, key[:-1], torch.tensor(
                        arrays[key], dtype=torch.bool
                    ).t().contiguous())

        data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
        num_classes = int(data.y.max().item()) + 1
        print(f"Loaded {nl}: nodes={data.num_nodes}, "
              f"directed_edges={data.num_edges}, features={data.num_features}")
        return data.to(device), num_classes

    if nl in [
        "cora",
        "citeseer",
        "pubmed"
    ]:
        ds = Planetoid(
            root=path + "Planetoid",
            name=name
        )

    elif nl == "crocodile":
        # PyG provides raw continuous traffic targets for Crocodile, not the
        # Geom-GCN classification version. Define a traffic-quantile task here:
        # use 20/40/60/80 percentiles across all nodes, keeping equal targets
        # in the same class. This is a constructed classification protocol,
        # not an official classification split/label release.
        data = load_local_crocodile_raw(path)
        if not isinstance(data.x, torch.Tensor):
            data.x = data.x.to_dense()
        elif data.x.layout != torch.strided:
            data.x = data.x.to_dense()
        data.x = data.x.float()
        traffic = data.y.detach().cpu().numpy().reshape(-1).astype(np.float64)
        if traffic.size != data.num_nodes or not np.isfinite(traffic).all():
            raise ValueError("Crocodile requires one finite traffic target per node.")
        cutoffs = np.unique(np.quantile(traffic, [0.2, 0.4, 0.6, 0.8]))
        groups = np.searchsorted(cutoffs, traffic, side="left")
        # Remove empty intervals caused by tied quantiles; preserve target order.
        _, labels = np.unique(groups, return_inverse=True)
        data.y = torch.from_numpy(labels.astype(np.int64))
        data.y_regression = torch.from_numpy(traffic.astype(np.float32))
        num_classes = int(data.y.max().item()) + 1
        if num_classes < 2:
            raise ValueError("Crocodile traffic targets do not form multiple classes.")
        data.edge_index = to_undirected(
            data.edge_index, num_nodes=data.num_nodes
        )
        print(f"Loaded Crocodile: nodes={data.num_nodes}, "
              f"directed_edges={data.num_edges}, features={data.num_features}, "
              f"classes={num_classes}")
        print("  Label protocol: five traffic-quantile bins; ties kept together. "
              "Empty bins are removed if necessary. Existing random splits unchanged.")
        print(f"  Quantile cutoffs: {cutoffs.tolist()}")
        print(f"  Class counts: {torch.bincount(data.y).tolist()}")
        return data.to(device), num_classes

    elif nl in ["blogcatalog", "blog_catalog"]:
        # Auto-download, or place attrs.npz, edgelist.txt and labels.txt in
        # <dataset root>/blogcatalog/raw/.
        ds = AttributedGraphDataset(root=path, name="BlogCatalog")
        data = ds[0]
        # Handle dense/sparse PyTorch tensors and torch_sparse.SparseTensor.
        if not isinstance(data.x, torch.Tensor):
            data.x = data.x.to_dense()
        elif data.x.layout != torch.strided:
            data.x = data.x.to_dense()
        data.x = data.x.float()
        if data.y.dim() != 1:
            raise ValueError("Expected single-label BlogCatalog node labels.")
        data.y = data.y.long()
        num_classes = int(data.y.max().item()) + 1
        if (data.num_nodes, data.num_features, num_classes) != (5196, 8189, 6):
            raise ValueError(
                f"Expected BlogCatalog (5196 nodes, 8189 features, 6 classes); "
                f"got {data.num_nodes} nodes, {data.num_features} features, "
                f"{num_classes} classes."
            )
        data.edge_index = to_undirected(
            data.edge_index, num_nodes=data.num_nodes
        )
        print(f"Loaded BlogCatalog: nodes={data.num_nodes}, "
              f"directed_edges={data.num_edges}, features={data.num_features}, "
              f"classes={num_classes}")
        return data.to(device), num_classes

    elif nl in ["flickr_7575", "flickr_small"]:
        # Attributed-network Flickr: 7,575 users, 12,047 features, 9 classes.
        # Automatic download, or manually place attrs.npz, edgelist.txt and
        # labels.txt in <dataset root>/flickr/raw/.
        ds = AttributedGraphDataset(root=path, name="Flickr")
        data = ds[0]
        # 兼容 torch.Tensor 和 torch_sparse.SparseTensor
        if not isinstance(data.x, torch.Tensor):
            data.x = data.x.to_dense()
        elif data.x.layout != torch.strided:
            data.x = data.x.to_dense()

        data.x = data.x.float()
        data.y = data.y.long().reshape(-1)
        if data.num_nodes != 7575 or data.num_features != 12047:
            raise ValueError(
                f"Expected Flickr-7575 with 7575 nodes and 12047 features; "
                f"got {data.num_nodes} nodes and {data.num_features} features."
            )
        data.edge_index = to_undirected(
            data.edge_index, num_nodes=data.num_nodes
        )
        num_classes = int(data.y.max().item()) + 1
        print(f"Loaded Flickr-7575: nodes={data.num_nodes}, "
              f"directed_edges={data.num_edges}, features={data.num_features}, "
              f"classes={num_classes}")
        return data.to(device), num_classes

    elif nl == "flickr":
        ds = Flickr(
            root=path + "Flickr"
        )

    elif nl in [
        "chameleon",
        "squirrel"
    ]:
        ds = WikipediaNetwork(
            root=path + "WikipediaNetwork",
            name=nl
        )

    elif nl == "film":
        ds = Actor(
            root=path + "Actor"
        )

    elif nl in [
        "roman_empire",
        "amazon_ratings",
        "minesweeper",
        "tolokers",
        "questions"
    ]:
        from heterophilous_graph_dataset import (
            HeterophilousGraphDataset
        )

        ds = HeterophilousGraphDataset(
            root=path + "HeterophilousGraphDataset",
            name=name
        )

    # elif nl == "arxiv_year":
    #     from arxiv.dataset import load_nc_dataset
    #
    #     ds = load_nc_dataset(
    #         "arxiv-year"
    #     )
    #
    #     data = Data(
    #         x=torch.tensor(
    #             ds.graph["node_feat"]
    #         ).float(),
    #         edge_index=torch.tensor(
    #             ds.graph["edge_index"]
    #         ).long(),
    #         y=ds.label.squeeze().long()
    #     )
    #
    #     data = data.to(
    #         device
    #     )
    #
    #     data.edge_index = to_undirected(
    #         data.edge_index
    #     )
    #
    #     num_classes = (
    #         int(data.y.max()) + 1
    #     )
    #
    #     return (
    #         data,
    #         num_classes
    #     )
    #
    # elif nl == "snap_patents":
    #     from arxiv.dataset import load_nc_dataset
    #
    #     ds = load_nc_dataset(
    #         "snap-patents"
    #     )
    #
    #     data = Data(
    #         x=torch.tensor(
    #             ds.graph["node_feat"]
    #         ).float(),
    #         edge_index=torch.tensor(
    #             ds.graph["edge_index"]
    #         ).long(),
    #         y=ds.label.squeeze().long()
    #     )
    #
    #     data = data.to(
    #         device
    #     )
    #
    #     data.edge_index = to_undirected(
    #         data.edge_index
    #     )
    #
    #     num_classes = (
    #         int(data.y.max()) + 1
    #     )
    #
    #     return (
    #         data,
    #         num_classes
    #     )

    else:
        ds = WebKB(
            root=path + "WebKB",
            name=name
        )

    data = ds[0].to(
        device
    )

    data.edge_index = to_undirected(
        data.edge_index
    )

    num_classes = (
        int(data.y.max().item()) + 1
    )

    return (
        data,
        num_classes
    )


# ============================================================
# Spectral comparison
# ============================================================
def plot_ugc_spectral_comparison(
    adj_orig,
    adj_coarse_dict,
    ds_name,
    k=100
):
    def get_top_k_vals(
        A,
        k_val
    ):
        A = (
            A + A.T
        ) / 2

        n = A.shape[0]

        actual_k = min(
            k_val,
            n - 2
        )

        if actual_k <= 0:
            return np.array([])

        from scipy.sparse import csgraph

        L = csgraph.laplacian(
            A,
            normed=False
        )

        try:
            vals, _ = eigsh(
                L,
                k=actual_k,
                which="LM",
                tol=1e-4,
                maxiter=n * 10
            )

        except Exception:
            if sp.issparse(L):
                L = L.toarray()

            vals = np.linalg.eigvalsh(
                L
            )[-actual_k:]

        return np.sort(
            vals
        )

    plt.figure(
        figsize=(10, 6)
    )

    colors = {
        "Original": "black",
        "10%": "#1f77b4",
        "30%": "#ff7f0e",
        "50%": "#d62728"
    }

    s_orig = get_top_k_vals(
        adj_orig,
        k
    )

    if s_orig.size == 0:
        print(
            f"Unable to compute eigenvalues for "
            f"the original {ds_name} graph."
        )
        return

    plt.plot(
        np.arange(
            1,
            len(s_orig) + 1
        ),
        s_orig,
        label="Original",
        color=colors["Original"],
        linewidth=2,
        zorder=3
    )

    print(
        f"--- Spectral Analysis: "
        f"{ds_name.upper()} ---"
    )

    for ratio_label, adj_c in adj_coarse_dict.items():

        s_c = get_top_k_vals(
            adj_c,
            k
        )

        if s_c.size == 0:
            print(
                f"  Ratio {ratio_label} | "
                f"The coarsened graph is too small "
                f"to compute eigenvalues."
            )
            continue

        min_len = min(
            len(s_orig),
            len(s_c)
        )

        ree = np.mean(
            np.abs(
                s_orig[-min_len:] -
                s_c[-min_len:]
            ) /
            (
                s_orig[-min_len:] +
                1e-9
            )
        )

        print(
            f"  Ratio {ratio_label} | "
            f"REE: {ree:.6f}"
        )

        color = colors.get(
            ratio_label,
            None
        )

        plt.plot(
            np.arange(
                1,
                len(s_c) + 1
            ),
            s_c,
            label=(
                f"Coarsened "
                f"({ratio_label}, "
                f"REE={ree:.3f})"
            ),
            linestyle="--",
            color=color,
            alpha=0.8
        )

    plt.yscale(
        "log"
    )

    ax = plt.gca()

    ax.yaxis.set_major_formatter(
        ticker.ScalarFormatter()
    )

    ax.yaxis.get_major_formatter().set_scientific(
        False
    )

    ax.yaxis.get_major_formatter().set_useOffset(
        False
    )

    ax.yaxis.set_minor_formatter(
        ticker.ScalarFormatter()
    )

    plt.xlabel(
        "Eigenvalue Index"
    )

    plt.ylabel(
        "Magnitude (Value)"
    )

    plt.title(
        f"Spectrum & REE: "
        f"{ds_name.upper()}"
    )

    plt.legend()

    plt.grid(
        True,
        which="both",
        ls="-",
        alpha=0.2
    )


# ============================================================
# Mean and standard deviation
# ============================================================
def mean_std(values):
    values = np.asarray(
        values,
        dtype=np.float64
    )

    if len(values) == 0:
        return np.nan, np.nan

    if len(values) == 1:
        return (
            float(values.mean()),
            0.0
        )

    return (
        float(values.mean()),
        float(
            values.std(
                ddof=1
            )
        )
    )


# ============================================================
# Hyperbolic Error
# ============================================================
@torch.no_grad()
def compute_spectral_hyperbolic_error(
    x, edge_index_orig, edge_index_coarse, edge_weight_coarse, cmap, num_c
):
    """Same HE expression, evaluated with sparse Laplacians/feature blocks."""
    N = x.size(0)
    L_index, L_val = get_laplacian(edge_index_orig, num_nodes=N)
    L = torch.sparse_coo_tensor(L_index, L_val.float(), (N, N),
                               device=x.device).coalesce()
    ci, cv = get_laplacian(edge_index_coarse,
                           edge_weight=edge_weight_coarse, num_nodes=num_c)
    Lc = torch.sparse_coo_tensor(ci, cv.float(), (num_c, num_c),
                                device=x.device).coalesce()
    inv_sizes = torch.bincount(cmap, minlength=num_c).float().clamp(min=1).reciprocal()
    sums = torch.zeros(4, device=x.device, dtype=torch.float64)
    block = max(1, int(os.environ.get("RAGC_HE_FEATURE_BLOCK", "64")))
    for start in range(0, x.size(1), block):
        xb = x[:, start:start + block].float().contiguous()
        Cx = torch_scatter.scatter_add(xb, cmap, dim=0, dim_size=num_c)
        tmp = torch.sparse.mm(Lc, inv_sizes[:, None] * Cx)
        tmp = inv_sizes[:, None] * tmp
        lifted = tmp[cmap]
        original = torch.sparse.mm(L, xb)
        diff = original - lifted
        sums[0] += (diff * diff).sum(dtype=torch.float64)
        sums[1] += (xb * xb).sum(dtype=torch.float64)
        sums[2] += (xb * original).sum(dtype=torch.float64)
        sums[3] += (xb * lifted).sum(dtype=torch.float64)
    denom = (2.0 * sums[2] * sums[3]).clamp(min=1e-9)
    argument = (1.0 + sums[0] * sums[1] / denom).clamp(min=1.000001)
    return torch.acosh(argument).item()



# ============================================================
# Supernode Purity / Impurity
# ============================================================
def compute_supernode_impurity_micro(
    cmap,
    y,
    num_c,
    num_classes,
    tr_mask=None
):
    device = cmap.device

    if tr_mask is not None:
        valid_idx = tr_mask.nonzero(
            as_tuple=True
        )[0]

    else:
        valid_idx = torch.arange(
            cmap.size(0),
            device=device
        )

    c_valid = cmap[
        valid_idx
    ]

    y_valid = y[
        valid_idx
    ].long().clamp(
        0,
        num_classes - 1
    )

    vote = torch_scatter.scatter_add(
        F.one_hot(
            y_valid,
            num_classes
        ).float(),
        c_valid,
        dim=0,
        dim_size=num_c
    )

    node_counts = vote.sum(
        dim=1
    )

    majority_count = vote.max(
        dim=1
    ).values

    has_nodes = (
        node_counts > 0
    )

    impure_nodes = (
        node_counts[has_nodes] -
        majority_count[has_nodes]
    ).sum()

    total_nodes = (
        node_counts[has_nodes]
    ).sum()

    return (
        impure_nodes /
        total_nodes.clamp(
            min=1.0
        )
    ).item()


# ============================================================
# Main program
# ============================================================
if __name__ == "__main__":

    # ========================================================
    # Fixed full RAGC configuration
    # ========================================================


    datasets = ["pubmed"]

    for ds_name in datasets:

        try:
            data_orig, num_classes = load_data(
                ds_name
            )

        except Exception as e:
            print(
                f"Skipping {ds_name}: {e}"
            )
            continue

        h = estimate_homophily(
            data_orig
        )

        print(
            f"\n>>>> Dataset: "
            f"{ds_name.upper()} | "
            f"h={h:.2f}"
        )


        x_raw = data_orig.x.float()

        adj_orig_sp = to_scipy_sparse_matrix(
            data_orig.edge_index,
            num_nodes=data_orig.num_nodes
        )

        coarse_adjs_for_plot = {}


        ratios = [0.5]

        for r in ratios:

            accs = []
            w_snis = []
            hes = []

            ctime_list = []
            edge_purities = []
            h_feat_list = []

            for run_idx in range(10):

                torch.manual_seed(
                    run_idx * 17
                )

                N = data_orig.num_nodes

                perm = torch.randperm(
                    N,
                    device=device
                )

                tr_mask = torch.zeros(
                    N,
                    dtype=torch.bool,
                    device=device
                )

                tr_mask[
                    perm[
                        :int(
                            0.6 * N
                        )
                    ]
                ] = True

                va_idx = perm[
                    int(0.6 * N):
                    int(0.8 * N)
                ]

                te_idx = perm[
                    int(0.8 * N):
                ]

                t_start = time.time()

                # =================================================
                # Full RAGC cache
                # =================================================
                base_cache = build_RAGC_cache(
                    data_orig
                )

                h_feat_list.append(
                    base_cache["h_feat"]
                )

                # =================================================
                # Full RAGC coarsening
                # =================================================
                num_c, cmap = RAGC_coarsen(
                    data=data_orig,
                    base_cache=base_cache,
                    ratio=r,
                    tr_mask=tr_mask,
                    # hub_alpha=HUB_ALPHA,
                    debug_reliability=(
                        run_idx == 0
                    )
                )

                # =================================================
                # Build the coarsened graph
                # =================================================
                # The representation cache is not needed by training/metrics.
                del base_cache
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                cx, ce, ew = build_coarse_graph(
                    x_raw,
                    data_orig.edge_index,
                    cmap,
                    num_c
                )

                y_hard = build_coarse_labels(
                    cmap,
                    data_orig.y,
                    tr_mask,
                    num_c,
                    num_classes
                )


                ctime_list.append(
                        time.time() -t_start)


                last_ce = ce
                last_num_c = num_c

                # =================================================
                # Hyperbolic Error
                # Preserve the original behavior and compute it
                # only when run_idx == 1
                # =================================================
                # HE disabled: if run_idx == 1:
                # HE disabled: hes.append(
                # HE disabled: compute_spectral_hyperbolic_error(
                # HE disabled: x_raw,
                # HE disabled: data_orig.edge_index,
                # HE disabled: ce,
                # HE disabled: ew,
                # HE disabled: cmap,
                # HE disabled: num_c
                # HE disabled: )
                # HE disabled: )

                # =================================================
                # Supernode impurity
                # =================================================
                w_snis.append(
                    compute_supernode_impurity_micro(
                        cmap,
                        data_orig.y,
                        num_c,
                        num_classes,
                        tr_mask=None
                    )
                )

                # =================================================
                # Edge purity
                # =================================================
                ep, eimp, num_ie = compute_edge_purity(
                    data_orig.edge_index,
                    cmap,
                    data_orig.y,
                    tr_mask=tr_mask
                )

                edge_purities.append(
                    ep
                )

                # =================================================
                # GCN
                # =================================================
                model = GNNModel(
                    data_orig.num_features,
                    64,
                    num_classes
                ).to(
                    device
                )

                opt = torch.optim.Adam(
                    model.parameters(),
                    lr=0.01,
                    weight_decay=5e-4
                )

                best_va = 0.0
                final_te = 0.0

                for epoch in range(200):

                    model.train()

                    opt.zero_grad()

                    out = model(
                        cx,
                        ce,
                        ew
                    )

                    if (
                        y_hard >= 0
                    ).sum() == 0:
                        continue

                    loss = F.nll_loss(
                        out[
                            y_hard >= 0
                        ],
                        y_hard[
                            y_hard >= 0
                        ]
                    )

                    loss.backward()

                    opt.step()

                    if epoch % 5 == 0:

                        model.eval()

                        with torch.no_grad():

                            vo = model(
                                x_raw,
                                data_orig.edge_index
                            )

                            vac = (
                                vo[
                                    va_idx
                                ].argmax(1)
                                ==
                                data_orig.y[
                                    va_idx
                                ]
                            ).float().mean().item()

                            if vac > best_va:

                                best_va = vac

                                final_te = (
                                    vo[
                                        te_idx
                                    ].argmax(1)
                                    ==
                                    data_orig.y[
                                        te_idx
                                    ]
                                ).float().mean().item()

                # print(
                #     "acc:",
                #     final_te
                # )

                accs.append(
                    final_te
                )
                # Avoid keeping the previous run's model/optimizer and feature
                # tensors alive while constructing the next representation.
                del model, opt, out, cx, y_hard
                if "vo" in locals():
                    del vo
                if "loss" in locals():
                    del loss
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                if run_idx == 0:
                    print(
                        f"  [Sample Run] "
                        f"Final Coarse Nodes: "
                        f"{num_c}"
                        f" / Original Nodes: "
                        f"{N}"
                    )

            # =====================================================
            # Store coarsened adjacency matrices for spectral analysis
            # =====================================================
            label = (
                f"{int(r * 100)}%"
            )

            coarse_adjs_for_plot[
                label
            ] = to_scipy_sparse_matrix(
                last_ce,
                num_nodes=last_num_c
            )

            # =====================================================
            # Summarize the results
            # =====================================================
            acc_mean, acc_std = mean_std(
                accs
            )

            time_mean, time_std = mean_std(
                ctime_list
            )

            snp_values = [
                1.0 - v
                for v in w_snis
            ]

            snp_mean, snp_std = mean_std(
                snp_values
            )


            # HE disabled: no HE statistics are computed.

            print(
                f"  Ratio {r:.2f} | "
                f"Acc "
                f"{acc_mean:.4f} ± "
                f"{acc_std:.4f} | "
                f"HE disabled | "
                f"Coarsen Time "
                f"{time_mean:.4f} ± "
                f"{time_std:.4f}s"
            )

            print(
                f"  Micro SNP: "
                f"{snp_mean:.4f} ± "
                f"{snp_std:.4f}"
            )



        # ========================================================
        # Spectral comparison
        # ========================================================
        # try:
        #     plot_ugc_spectral_comparison(
        #         adj_orig_sp,
        #         coarse_adjs_for_plot,
        #         ds_name,
        #         k=100
        #     )
        #
        # except Exception as e:
        #     print(
        #         f"Plot generation failed: {e}"
        #     )
