import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.base.model import BaseModel


def _parse_indices(value, default):
    if value is None:
        return list(default)
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return list(default)
        return [int(x.strip()) for x in value.split(",") if x.strip() != ""]
    return [int(x) for x in value]


class SpatialPositionalEncoding(nn.Module):
    """
    2D Spatial Positional Encoding based on latitude and longitude.
    """

    def __init__(self, d_model, coords=None):
        super().__init__()
        self.d_model = d_model

        if coords is not None:
            pe = self._compute_positional_encoding(coords, d_model)
            self.register_buffer("pe", pe)
        else:
            self.pe = None

    @staticmethod
    def _compute_positional_encoding(coords, d_model):
        n_nodes = coords.shape[0]
        pe = np.zeros((n_nodes, d_model), dtype=np.float32)

        lats = coords[:, 0]
        lons = coords[:, 1]

        n_groups = d_model // 4

        for i in range(n_groups):
            freq = 10000.0 ** (2 * i / d_model)
            pe[:, 4 * i] = np.sin(lats / freq)
            pe[:, 4 * i + 1] = np.sin(lons / freq)
            pe[:, 4 * i + 2] = np.cos(lats / freq)
            pe[:, 4 * i + 3] = np.cos(lons / freq)

        remaining = d_model % 4
        if remaining > 0:
            base_idx = n_groups * 4
            freq = 10000.0 ** (2 * n_groups / d_model)
            if remaining >= 1:
                pe[:, base_idx] = np.sin(lats / freq)
            if remaining >= 2:
                pe[:, base_idx + 1] = np.sin(lons / freq)
            if remaining >= 3:
                pe[:, base_idx + 2] = np.cos(lats / freq)

        return torch.from_numpy(pe)

    def forward(self, n_nodes=None):
        if self.pe is None:
            raise ValueError("Positional encoding not initialized.")
        if n_nodes is not None and n_nodes != self.pe.shape[0]:
            raise ValueError(f"Expected {self.pe.shape[0]} nodes, got {n_nodes}")
        return self.pe


class VariatePositionalEncoding(nn.Module):
    """Learnable variate (channel) positional encoding."""

    def __init__(self, n_variates, d_model):
        super().__init__()
        self.ce = nn.Parameter(torch.zeros(n_variates, d_model))
        nn.init.normal_(self.ce, std=0.02)

    def forward(self, variate_indices=None):
        if variate_indices is not None:
            return self.ce[variate_indices]
        return self.ce


class TargetPatchEmbedding(nn.Module):
    """Target endogenous branch with temporal patching."""

    def __init__(self, seq_len, patch_len, patch_stride, d_model, dropout=0.1):
        super().__init__()
        if patch_len <= 0:
            raise ValueError("patch_len must be positive")
        if patch_stride <= 0:
            raise ValueError("patch_stride must be positive")
        if patch_len > seq_len:
            raise ValueError(f"patch_len={patch_len} cannot exceed seq_len={seq_len}")

        self.seq_len = seq_len
        self.patch_len = patch_len
        self.patch_stride = patch_stride
        self.n_patches = (seq_len - patch_len) // patch_stride + 1

        self.patch_proj = nn.Linear(patch_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, N, O, T = x.shape
        if T != self.seq_len:
            raise ValueError(f"Expected seq_len={self.seq_len}, got {T}")

        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_stride)
        patches = patches.contiguous()

        z = self.patch_proj(patches)
        return self.dropout(z)


class TargetPatchTemporalAttention(nn.Module):
    """Self-attention over temporal patch tokens P for each node-target pair."""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, h):
        B, N, O, P, D = h.shape
        if P <= 1:
            return h
        residual = h
        z = self.norm(h).contiguous().view(B * N * O, P, D)
        z, _ = self.attn(z, z, z)
        z = z.view(B, N, O, P, D)
        return residual + self.dropout(z)


class ExogenousEmbedding(nn.Module):
    """Exogenous variable branch."""

    def __init__(self, seq_len, d_model, dropout=0.1):
        super().__init__()
        self.time_proj = nn.Linear(seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, N, E, _ = x.shape
        if E == 0:
            return x.new_zeros(B, N, 0, self.time_proj.out_features)

        z = self.time_proj(x)
        return self.dropout(z)


class ExogenousVariableAttention(nn.Module):
    """Self-attention over exogenous variable tokens E."""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, h):
        B, N, E, D = h.shape
        if E <= 1:
            return h
        residual = h
        z = self.norm(h).contiguous().view(B * N, E, D)
        z, _ = self.attn(z, z, z)
        z = z.view(B, N, E, D)
        return residual + self.dropout(z)


class ExoTargetPatchCrossAttention(nn.Module):
    """Target patch tokens attend to exogenous variable tokens station-locally."""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, target, exo):
        B, N, O, P, D = target.shape
        E = exo.shape[2]
        if E == 0:
            return target

        q = self.q_norm(target).contiguous().view(B * N, O * P, D)
        kv = self.kv_norm(exo).contiguous().view(B * N, E, D)
        z, _ = self.attn(q, kv, kv)
        z = z.view(B, N, O, P, D)
        return target + self.dropout(z)


class StaticSparseGAT(nn.Module):
    """
    Static GAT with Sparse Attention over station/node axis N.

    Unlike GATv2, attention weights are learned parameters (not input-dependent).
    Sparse attention is applied via top-k selection per node.
    """

    def __init__(self, n_nodes, d_model, n_heads=4, dropout=0.1, attn_dropout=0.1,
                 top_k=None, sparsity_ratio=0.3):
        """
        Args:
            n_nodes: Number of nodes in the graph
            d_model: Model dimension
            n_heads: Number of attention heads
            dropout: Dropout rate for output
            attn_dropout: Dropout rate for attention weights
            top_k: If specified, keep only top-k neighbors per node (overrides sparsity_ratio)
            sparsity_ratio: Fraction of neighbors to keep (default 0.3 = 30%)
        """
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model={d_model} must be divisible by n_heads={n_heads} for StaticSparseGAT"
            )
        self.n_nodes = n_nodes
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_model = d_model
        self.attn_dropout = attn_dropout

        # Sparsity parameters
        if top_k is not None:
            self.top_k = min(top_k, n_nodes)
        else:
            self.top_k = max(1, int(n_nodes * sparsity_ratio))

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Static learnable attention weights: [n_heads, n_nodes, n_nodes]
        # These are learned during training and fixed at inference
        self.static_attn_logits = nn.Parameter(torch.empty(n_heads, n_nodes, n_nodes))
        nn.init.xavier_uniform_(self.static_attn_logits)

        # Value projection
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)

        # Mixing coefficient for static adjacency guidance
        self.alpha_logit = nn.Parameter(torch.tensor(0.0))

    def _compute_sparse_attention(self, A_static):
        """
        Compute sparse attention weights from static learnable logits.
        Uses top-k sparsification per node.
        """
        H, N, _ = self.static_attn_logits.shape

        # Get adjacency mask from static graph (use as structural prior)
        A_static = A_static.to(device=self.static_attn_logits.device,
                               dtype=self.static_attn_logits.dtype)

        # Combine learned logits with adjacency structure
        alpha = torch.sigmoid(self.alpha_logit)

        # Apply adjacency mask: heavily penalize non-edges
        adj_mask = (A_static < 1e-8)  # [N, N]
        logits = self.static_attn_logits.clone()  # [H, N, N]
        logits = logits.masked_fill(adj_mask.unsqueeze(0), float('-inf'))

        # Top-k sparse attention per node
        # For each node i, keep only top-k attention weights to other nodes
        topk_values, topk_indices = torch.topk(logits, k=self.top_k, dim=-1)  # [H, N, k]

        # Create sparse attention matrix
        sparse_logits = torch.full_like(logits, float('-inf'))
        sparse_logits.scatter_(-1, topk_indices, topk_values)

        # Softmax over selected neighbors
        attn = F.softmax(sparse_logits, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)

        return attn  # [H, N, N]

    def forward(self, h, A_static, A_adaptive):
        """
        Args:
            h: Input tensor [B, N, O, P, D]
            A_static: Static adjacency matrix [N, N]
            A_adaptive: Adaptive adjacency matrix [N, N] (ignored in static GAT)
        """
        B, N, O, P, D = h.shape
        residual = h
        H, dh = self.n_heads, self.d_head

        # Compute sparse static attention
        attn = self._compute_sparse_attention(A_static)  # [H, N, N]

        # Apply attention dropout during training
        if self.training:
            attn = F.dropout(attn, p=self.attn_dropout, training=True)

        # Normalize and project values
        x = self.norm(h)
        x = x.permute(0, 2, 3, 1, 4).contiguous().view(B * O * P, N, D)

        # Value projection: [B*O*P, N, H, dh]
        V = self.W_v(x).view(B * O * P, N, H, dh)
        V = V.permute(0, 2, 1, 3)  # [B*O*P, H, N, dh]

        # Apply static sparse attention
        # attn: [H, N, N], V: [B*O*P, H, N, dh]
        # Broadcasting: attn is shared across batch
        out = torch.einsum('hnm,bhmd->bhnd', attn, V)  # [B*O*P, H, N, dh]
        out = out.permute(0, 2, 1, 3).contiguous().view(B * O * P, N, D)

        out = self.out_proj(out)
        out = out.view(B, O, P, N, D).permute(0, 3, 1, 2, 4)
        return residual + self.dropout(out)

    def get_attention_weights(self, A_static):
        """Return the current sparse attention weights for visualization."""
        with torch.no_grad():
            return self._compute_sparse_attention(A_static)


class PositionwiseFFN(nn.Module):
    """FFN over the last dimension D."""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, h):
        residual = h
        z = self.fc2(self.dropout(self.act(self.fc1(self.norm(h)))))
        return residual + self.dropout(z)


class PatchXerGNNBlock(nn.Module):
    """
    Patch-TimeXer-GNN block:
    target patch temporal attention -> FFN
    -> StaticSparseGAT spatial convolution -> FFN
    -> exogenous variable attention -> FFN
    -> exo-to-target patch cross-attention -> FFN
    """

    def __init__(self, n_nodes, d_model, n_heads, d_ff, dropout,
                 use_exo_attn=True, use_cross=True, use_spatial=True,
                 top_k=None, sparsity_ratio=0.3):
        super().__init__()
        self.use_exo_attn = use_exo_attn
        self.use_cross = use_cross
        self.use_spatial = use_spatial

        self.target_temporal = TargetPatchTemporalAttention(d_model, n_heads, dropout)
        self.target_temporal_ffn = PositionwiseFFN(d_model, d_ff, dropout)

        if use_exo_attn:
            self.exo_attn = ExogenousVariableAttention(d_model, n_heads, dropout)
            self.exo_attn_ffn = PositionwiseFFN(d_model, d_ff, dropout)

        if use_cross:
            self.cross_attn = ExoTargetPatchCrossAttention(d_model, n_heads, dropout)
            self.cross_attn_ffn = PositionwiseFFN(d_model, d_ff, dropout)

        if use_spatial:
            self.spatial = StaticSparseGAT(
                n_nodes, d_model, n_heads=n_heads, dropout=dropout,
                attn_dropout=dropout, top_k=top_k, sparsity_ratio=sparsity_ratio,
            )
            self.spatial_ffn = PositionwiseFFN(d_model, d_ff, dropout)

    def forward(self, h_target, h_exo, A_static, A_adaptive):
        # 1. Temporal attention
        h_target = self.target_temporal(h_target)
        h_target = self.target_temporal_ffn(h_target)

        # 2. Spatial attention
        if self.use_spatial:
            h_target = self.spatial(h_target, A_static, A_adaptive)
            h_target = self.spatial_ffn(h_target)

        # 3. Exogenous variable attention
        if self.use_exo_attn:
            h_exo = self.exo_attn(h_exo)
            h_exo = self.exo_attn_ffn(h_exo)

        # 4. Cross attention (exo -> target)
        if self.use_cross:
            h_target = self.cross_attn(h_target, h_exo)
            h_target = self.cross_attn_ffn(h_target)

        return h_target, h_exo


class PatchPredictionHead(nn.Module):
    """Target-only patch head."""

    def __init__(self, n_patches, d_model, pred_len, d_head, dropout=0.1):
        super().__init__()
        self.n_patches = n_patches
        self.fc1 = nn.Linear(n_patches * d_model, d_head)
        self.fc2 = nn.Linear(d_head, pred_len)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, h):
        B, N, O, P, D = h.shape
        h = h.contiguous().view(B, N, O, P * D)
        h = self.dropout(self.act(self.fc1(h)))
        h = self.fc2(h)
        return h.permute(0, 1, 3, 2)


class ExoGNN(BaseModel):
    """
    Patch-TimeXer-style ExoGNN with Static Sparse GAT spatial module.

    Adapted for CauAir framework.
    Input: [B, T, N, F] (batch, time, node, feature)
    Output: [B, H, N, O] (batch, horizon, node, output_dim)

    The spatial module uses Static GAT with sparse attention:
    - Attention weights are learned parameters (not input-dependent)
    - Top-k sparsification is applied per node for efficiency
    """

    def __init__(self, adj_mx, d_model=64, n_heads=8, e_layers=2, d_ff=256,
                 dropout=0.1, patch_len=2, patch_stride=2,
                 target_var_indices=None, exogenous_var_indices=None,
                 ablation='full', coords=None,
                 top_k=None, sparsity_ratio=0.3, **args):
        """
        Args:
            adj_mx: Adjacency matrix
            d_model: Model dimension
            n_heads: Number of attention heads
            e_layers: Number of encoder layers
            d_ff: Feed-forward dimension
            dropout: Dropout rate
            patch_len: Patch length for temporal patching
            patch_stride: Patch stride
            target_var_indices: Indices of target variables
            exogenous_var_indices: Indices of exogenous variables
            ablation: Ablation mode ('full', 'no_var', 'no_exo', 'no_cross', 'no_spatial')
            coords: Node coordinates for spatial positional encoding
            top_k: Number of top neighbors to keep in sparse attention (overrides sparsity_ratio)
            sparsity_ratio: Fraction of neighbors to keep (default 0.3 = 30%)
        """
        super(ExoGNN, self).__init__(**args)

        self.top_k = top_k
        self.sparsity_ratio = sparsity_ratio

        n_nodes = self.node_num
        n_vars = self.input_dim
        seq_len = self.seq_len
        pred_len = self.horizon

        d_head = d_model * 4

        target_var_indices = _parse_indices(target_var_indices, default=[n_vars - 1])
        exogenous_var_indices = _parse_indices(exogenous_var_indices, default=list(range(n_vars - 1)))

        for idx in target_var_indices:
            if idx < 0 or idx >= n_vars:
                raise ValueError(f"target index {idx} is out of range for input_dim={n_vars}")
        if len(set(target_var_indices)) != len(target_var_indices):
            raise ValueError("target_var_indices contains duplicates")

        for idx in exogenous_var_indices:
            if idx < 0 or idx >= n_vars:
                raise ValueError(f"exogenous index {idx} is out of range for input_dim={n_vars}")

        overlap = set(target_var_indices) & set(exogenous_var_indices)
        if overlap:
            raise ValueError(f"target and exogenous indices overlap: {sorted(overlap)}")

        all_used_indices = sorted(set(exogenous_var_indices) | set(target_var_indices))
        orig_to_local = {orig_idx: local_idx for local_idx, orig_idx in enumerate(all_used_indices)}
        target_var_indices_local = [orig_to_local[i] for i in target_var_indices]
        exogenous_var_indices_local = [orig_to_local[i] for i in exogenous_var_indices]

        self.register_buffer("orig_var_idx", torch.tensor(all_used_indices, dtype=torch.long))

        self.n_vars = len(all_used_indices)
        self.n_vars_orig = n_vars
        self.patch_len = patch_len
        self.patch_stride = patch_stride
        self.n_out = len(target_var_indices_local)
        self.n_exo = len(exogenous_var_indices_local)
        self.register_buffer("target_idx", torch.tensor(target_var_indices_local, dtype=torch.long))
        self.register_buffer("exo_idx", torch.tensor(exogenous_var_indices_local, dtype=torch.long))

        valid_abl = {"full", "no_var", "no_exo", "no_cross", "no_spatial"}
        if ablation not in valid_abl:
            raise ValueError(f"--ablation must be one of {valid_abl}, got '{ablation}'")
        use_exo = ablation != "no_exo" and self.n_exo > 0
        use_exo_attn = ablation != "no_var" and use_exo
        use_cross = ablation != "no_cross" and use_exo
        use_spatial = ablation != "no_spatial"

        self.target_embedding = TargetPatchEmbedding(
            seq_len=seq_len,
            patch_len=patch_len,
            patch_stride=patch_stride,
            d_model=d_model,
            dropout=dropout,
        )
        self.n_patches = self.target_embedding.n_patches

        self.exo_embedding = ExogenousEmbedding(
            seq_len=seq_len,
            d_model=d_model,
            dropout=dropout,
        )

        self.use_spatial_pe = coords is not None
        if self.use_spatial_pe:
            self.spatial_pe = SpatialPositionalEncoding(d_model, coords)

        self.target_variate_pe = VariatePositionalEncoding(self.n_out, d_model)
        self.exo_variate_pe = VariatePositionalEncoding(max(self.n_exo, 1), d_model)

        self.blocks = nn.ModuleList([
            PatchXerGNNBlock(
                n_nodes, d_model, n_heads, d_ff, dropout,
                use_exo_attn=use_exo_attn,
                use_cross=use_cross,
                use_spatial=use_spatial,
                top_k=top_k,
                sparsity_ratio=sparsity_ratio,
            )
            for _ in range(e_layers)
        ])

        self.head = PatchPredictionHead(self.n_patches, d_model, pred_len, d_head, dropout)

        A_static = self._build_static_adjacency(n_nodes, adj_mx)
        self.register_buffer("A_static", torch.from_numpy(A_static))

        self.adaptive_emb1 = nn.Parameter(torch.empty(n_nodes, d_model))
        self.adaptive_emb2 = nn.Parameter(torch.empty(n_nodes, d_model))
        nn.init.xavier_uniform_(self.adaptive_emb1)
        nn.init.xavier_uniform_(self.adaptive_emb2)

    @staticmethod
    def _build_static_adjacency(n_nodes, adj_mx):
        if adj_mx is not None:
            if isinstance(adj_mx, torch.Tensor):
                A = adj_mx.cpu().numpy().astype(np.float32)
            else:
                A = np.array(adj_mx, dtype=np.float32)
            if A.shape != (n_nodes, n_nodes):
                raise ValueError(f"adj_matrix shape {A.shape} != ({n_nodes},{n_nodes})")
        else:
            A = np.zeros((n_nodes, n_nodes), dtype=np.float32)
        A = np.clip(A + np.eye(n_nodes, dtype=np.float32), 0.0, 1.0)
        return A.astype(np.float32)

    def _get_adaptive_adjacency(self):
        A_raw = self.adaptive_emb1 @ self.adaptive_emb2.T
        A_adaptive = F.softmax(A_raw, dim=-1)
        I = torch.eye(
            A_adaptive.shape[0], device=A_adaptive.device, dtype=A_adaptive.dtype
        )
        return A_adaptive + I

    def forward(self, input, label=None):
        """
        input: [B, T, N, F] (CauAir format)
        returns: [B, H, N, O]
        """
        x = input.permute(0, 2, 3, 1)  # [B, N, F, T]

        x = x.index_select(dim=2, index=self.orig_var_idx)

        x_target = x.index_select(dim=2, index=self.target_idx)
        x_exo = x.index_select(dim=2, index=self.exo_idx)

        h_target = self.target_embedding(x_target)
        h_exo = self.exo_embedding(x_exo)

        B, N, O, P, D = h_target.shape
        E = h_exo.shape[2]

        if self.use_spatial_pe:
            spatial_pe = self.spatial_pe(N)
            h_target = h_target + spatial_pe.view(1, N, 1, 1, D)
            if E > 0:
                h_exo = h_exo + spatial_pe.view(1, N, 1, D)

        target_ce = self.target_variate_pe()
        h_target = h_target + target_ce.view(1, 1, O, 1, D)

        if E > 0:
            exo_ce = self.exo_variate_pe()
            h_exo = h_exo + exo_ce[:E].view(1, 1, E, D)

        A_static = self.A_static
        A_adaptive = self._get_adaptive_adjacency()

        for block in self.blocks:
            h_target, h_exo = block(h_target, h_exo, A_static, A_adaptive)

        out = self.head(h_target)  # [B, N, H, O]
        return out.permute(0, 2, 1, 3)  # [B, H, N, O]

    def get_graph_info(self):
        alpha_values = []
        sparse_attention_weights = []

        for block in self.blocks:
            if not (hasattr(block, "spatial") and block.use_spatial):
                continue
            spatial = block.spatial
            if hasattr(spatial, "alpha_logit"):
                alpha_values.append(torch.sigmoid(spatial.alpha_logit).item())
            # Get sparse attention weights from StaticSparseGAT
            if hasattr(spatial, "get_attention_weights"):
                attn = spatial.get_attention_weights(self.A_static)
                sparse_attention_weights.append(attn.detach().cpu())

        info = {
            "alpha_values": alpha_values,
            "sparse_attention_weights": sparse_attention_weights,
            "A_static": self.A_static.detach(),
            "target_idx": self.target_idx.detach().cpu().tolist(),
            "exo_idx": self.exo_idx.detach().cpu().tolist(),
            "orig_var_idx": self.orig_var_idx.detach().cpu().tolist(),
            "n_vars": self.n_vars,
            "n_vars_orig": self.n_vars_orig,
            "patch_len": self.patch_len,
            "patch_stride": self.patch_stride,
            "n_patches": self.n_patches,
            "use_spatial_pe": self.use_spatial_pe,
            "top_k": self.top_k,
            "sparsity_ratio": self.sparsity_ratio,
        }
        if self.use_spatial_pe:
            info["spatial_pe"] = self.spatial_pe.pe.detach().cpu()
        info["target_variate_pe"] = self.target_variate_pe.ce.detach().cpu()
        info["exo_variate_pe"] = self.exo_variate_pe.ce.detach().cpu()
        return info
