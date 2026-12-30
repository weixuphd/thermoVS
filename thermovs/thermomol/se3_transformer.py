"""SE(3)-Invariant Transformer for 3D molecular encoding (Uni-Mol style).

Key design: Uses pairwise distances as the ONLY source of spatial information.
Since distances are invariant to rotation and translation, the entire network
is SE(3)-invariant by construction. No coordinate updates needed — just distance
encoding through attention biases.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_pairwise_distances(coords, batch_idx=None):
    """(N,3) -> (N,N) pairwise Euclidean distances.

    Memory-efficient: computes per-molecule distance matrices and assembles
    the full NxN matrix. For molecules exceeding max_atoms, subsamples atoms
    to prevent OOM.
    """
    N = coords.shape[0]
    max_per_mol = 2000  # max atoms per molecule for distance computation

    if batch_idx is not None:
        num_mol = batch_idx.max().item() + 1
        full_dists = torch.zeros(N, N, device=coords.device)
        for mol_id in range(num_mol):
            mask = batch_idx == mol_id
            indices = torch.where(mask)[0]
            n_atoms = indices.shape[0]
            if n_atoms <= 1:
                continue
            mol_coords = coords[indices]
            if n_atoms > max_per_mol:
                # Subsample to max_per_mol atoms
                perm = torch.randperm(n_atoms, device=coords.device)
                sel = perm[:max_per_mol]
                mol_coords = mol_coords[sel]
                indices = indices[sel]
                n_atoms = len(indices)
            diff = mol_coords.unsqueeze(0) - mol_coords.unsqueeze(1)
            mol_dists = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)
            full_dists[indices.unsqueeze(1), indices.unsqueeze(0)] = mol_dists
        return full_dists

    # Fallback: full batch computation (safe for small N)
    if N <= max_per_mol:
        diff = coords.unsqueeze(0) - coords.unsqueeze(1)
        return torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)
    else:
        # Chunk the full matrix
        chunk_size = 512
        full_dists = torch.zeros(N, N, device=coords.device)
        for i in range(0, N, chunk_size):
            end_i = min(i + chunk_size, N)
            diff = coords[i:end_i].unsqueeze(1) - coords.unsqueeze(0)
            d = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)
            full_dists[i:end_i] = d
        return full_dists


def gaussian_rbf(dists, num_basis=64, r_min=0.0, r_max=15.0):
    """(...,) -> (..., num_basis) Gaussian RBF expansion."""
    centers = torch.linspace(r_min, r_max, num_basis, device=dists.device)
    gamma = 1.0 / ((r_max - r_min) / num_basis) ** 2
    return torch.exp(-gamma * (dists.unsqueeze(-1) - centers) ** 2)


class SE3TransformerEncoder(nn.Module):
    """SE(3)-invariant transformer for 3D molecular encoding.

    Architecture:
    1. Atom type embedding
    2. Pairwise distance → RBF → pair embedding (SE(3) invariant by design)
    3. N layers of pair-aware multi-head self-attention
    4. Mean pooling per molecule → invariant molecular representation
    """

    def __init__(
        self,
        num_layers: int = 12,
        atom_embed_dim: int = 512,
        pair_embed_dim: int = 64,
        num_attention_heads: int = 8,
        ffn_embed_dim: int = 2048,
        dropout: float = 0.1,
        atom_vocab_size: int = 35,
        num_rbf_basis: int = 64,
        rbf_cutoff: float = 15.0,
    ):
        super().__init__()
        self.atom_embed_dim = atom_embed_dim

        self.atom_type_embed = nn.Embedding(atom_vocab_size, atom_embed_dim, padding_idx=0)
        self.pair_proj = nn.Linear(num_rbf_basis, pair_embed_dim)

        self.layers = nn.ModuleList([
            SE3TransformerLayer(
                atom_embed_dim=atom_embed_dim,
                pair_embed_dim=pair_embed_dim,
                num_heads=num_attention_heads,
                ffn_embed_dim=ffn_embed_dim,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)
        self.num_rbf_basis = num_rbf_basis
        self.rbf_cutoff = rbf_cutoff

    def forward(self, atom_types, coords, batch_idx, return_atom: bool = False):
        """
        Args:
            atom_types: (N_atoms,) atom type indices
            coords: (N_atoms, 3) 3D coordinates
            batch_idx: (N_atoms,) molecule index per atom
            return_atom: also return per-atom embeddings (needed for 3D denoising)

        Returns:
            h_mol: (batch_size, atom_embed_dim) SE(3)-invariant molecular repr
            (h_atom, h_mol) if return_atom=True
        """
        # Initial atom embeddings
        h = self.atom_type_embed(atom_types)
        h = self.dropout(h)

        # Pairwise distances (SE(3) invariant)
        dists = compute_pairwise_distances(coords, batch_idx)
        dist_rbf = gaussian_rbf(dists, self.num_rbf_basis, 0.0, self.rbf_cutoff)
        pair_emb = self.pair_proj(dist_rbf)

        # Build attention mask: atoms from different molecules should not attend to each other
        attn_mask = (batch_idx.unsqueeze(0) == batch_idx.unsqueeze(1))  # (N, N) bool

        # Transformer layers with pair-aware attention
        for layer in self.layers:
            h = layer(h, pair_emb, attn_mask)

        # Mean pooling per molecule (SE(3) invariant)
        num_molecules = batch_idx.max().item() + 1
        h_mol = torch.zeros(num_molecules, self.atom_embed_dim, device=h.device, dtype=h.dtype)
        h_mol.scatter_add_(0, batch_idx.unsqueeze(-1).expand(-1, self.atom_embed_dim), h)
        atom_counts = torch.zeros(num_molecules, device=h.device)
        atom_counts.scatter_add_(0, batch_idx, torch.ones(h.shape[0], device=h.device))
        h_mol = h_mol / atom_counts.unsqueeze(-1).clamp(min=1)

        if return_atom:
            return h, h_mol
        return h_mol


class SE3TransformerLayer(nn.Module):
    """Single SE(3)-invariant transformer layer with pair-aware attention."""

    def __init__(self, atom_embed_dim, pair_embed_dim, num_heads, ffn_embed_dim, dropout):
        super().__init__()
        self.self_attn = PairAwareMultiheadAttention(
            atom_embed_dim, pair_embed_dim, num_heads, dropout
        )
        self.ffn = nn.Sequential(
            nn.Linear(atom_embed_dim, ffn_embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_embed_dim, atom_embed_dim),
        )
        self.norm1 = nn.LayerNorm(atom_embed_dim)
        self.norm2 = nn.LayerNorm(atom_embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, pair_emb, attn_mask=None):
        h = self.norm1(h + self.dropout(self.self_attn(h, pair_emb, attn_mask)))
        h = self.norm2(h + self.dropout(self.ffn(h)))
        return h


class PairAwareMultiheadAttention(nn.Module):
    """Multi-head attention with pairwise distance bias.

    Attention score A_ij = softmax(Q_i · K_j^T / sqrt(d) + pair_bias_ij)
    where pair_bias_ij encodes the distance between atoms i and j.
    """

    def __init__(self, dim, pair_dim, num_heads, dropout):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim, f"dim {dim} not divisible by num_heads {num_heads}"

        self.qkv = nn.Linear(dim, dim * 3)
        self.pair_bias = nn.Sequential(
            nn.Linear(pair_dim, num_heads),
            nn.GELU(),
        )
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = dropout

    def forward(self, h, pair_emb, attn_mask=None):
        N = h.shape[0]

        qkv = self.qkv(h)
        qkv = qkv.reshape(N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        # Scale dot-product attention
        scale = self.head_dim ** 0.5
        attn = torch.einsum("ihd,jhd->hij", q, k) / scale

        # Add pairwise distance bias
        pair_bias = self.pair_bias(pair_emb)  # (N, N, H)
        attn = attn + pair_bias.permute(2, 0, 1)

        if attn_mask is not None:
            attn = attn.masked_fill(~attn_mask.unsqueeze(0), float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = F.dropout(attn, p=self.dropout, training=self.training)

        out = torch.einsum("hij,jhd->ihd", attn, v).reshape(N, self.dim)
        return self.out_proj(out)
