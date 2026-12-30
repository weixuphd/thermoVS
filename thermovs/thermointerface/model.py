"""ThermoInterface: SE(3)-invariant protein-ligand interface network.

Models protein-ligand interactions in 3D space with:
- Distance-based pair features (SE(3) invariant) used as attention biases
- Multi-scale cross-attention (ligand ↔ pocket) aware of 3D geometry
- Functional group classification for explainable interaction maps
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def gaussian_rbf(dists, num_basis=32, r_min=0.0, r_max=8.0):
    """Gaussian RBF expansion of distances."""
    centers = torch.linspace(r_min, r_max, num_basis, device=dists.device)
    gamma = 1.0 / ((r_max - r_min) / num_basis) ** 2
    return torch.exp(-gamma * (dists.unsqueeze(-1) - centers) ** 2)


class ThermoInterface(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        num_layers: int = 6,
        lmax: int = 2,
        num_rbf: int = 32,
        r_cutoff: float = 8.0,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.r_cutoff = r_cutoff
        self.num_rbf = num_rbf

        # Distance -> RBF -> per-head attention bias (SE(3) invariant)
        self.pair_bias_net = nn.Sequential(
            nn.Linear(num_rbf, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_heads),
        )

        # Geometry-aware cross-attention layers
        self.cross_attn_layers = nn.ModuleList([
            GeometryAwareCrossAttention(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # Output projections
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Functional group classifier (6 groups)
        self.group_classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 6),
        )

        # Atom importance
        self.importance_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def _pair_bias(self, rbf, chunk: int = 128):
        """Map RBF pairs to per-head biases without a full (B,Nl,Np,d) tensor.

        The intermediate ``pair_bias_net`` activation has d_model channels; a
        naive application for a 1,000-atom pocket at d_model=512 would allocate
        hundreds of MB. Chunking over the pocket axis bounds it.
        """
        if rbf.shape[2] <= chunk:
            return self.pair_bias_net(rbf)
        return torch.cat(
            [
                self.pair_bias_net(rbf[:, :, i : i + chunk])
                for i in range(0, rbf.shape[2], chunk)
            ],
            dim=2,
        )

    def forward(self, h_ligand, h_pocket, lig_coords, pock_coords, lig_mask, pock_mask):
        B, N_lig, D = h_ligand.shape
        N_pock = h_pocket.shape[1]

        # Pairwise ligand-pocket distances -> RBF -> per-head attention bias
        diff = lig_coords.unsqueeze(2) - pock_coords.unsqueeze(1)  # (B,Nl,Np,3)
        dists = diff.norm(dim=-1)  # (B,Nl,Np)
        rbf = gaussian_rbf(dists, self.num_rbf, 0.0, self.r_cutoff)  # (B,Nl,Np,32)
        pair_bias = self._pair_bias(rbf)  # (B,Nl,Np,num_heads)
        pair_bias_t = pair_bias.transpose(1, 2)  # (B,Np,Nl,num_heads) for pocket->lig

        for layer in self.cross_attn_layers:
            h_lig, h_pock = layer(h_ligand, h_pocket, pair_bias, pair_bias_t, lig_mask, pock_mask)
            h_ligand, h_pocket = h_lig, h_pock

        # Masked pooling: padded ligand atoms must not enter either output.
        mask_f = lig_mask.unsqueeze(-1).float()
        denom = lig_mask.sum(dim=1, keepdim=True).clamp(min=1)
        h_interface = (h_ligand * mask_f).sum(dim=1) / denom
        h_interface = self.output_proj(h_interface)

        # Interaction map: group classification averaged over valid ligand atoms
        group_logits = self.group_classifier(h_ligand)  # (B, N_lig, 6)
        interaction_map = (group_logits * mask_f).sum(dim=1) / denom  # (B, 6)
        interaction_map = interaction_map.unsqueeze(-1).expand(-1, 6, N_pock)  # (B, 6, N_pock)

        # Per-atom importance (zero for padding)
        importance = self.importance_head(h_ligand).squeeze(-1)  # (B, N_lig)
        importance = importance * lig_mask.float()

        return {
            "h_interface": h_interface,
            "interaction_map": interaction_map,
            "per_atom_importance": importance,
        }


class GeometryAwareCrossAttention(nn.Module):
    """Bidirectional cross-attention with 3D distance attention biases.

    Attention score A_ij = Q_i·K_j^T/sqrt(d) + pair_bias_ij, where pair_bias
    is learned from the SE(3)-invariant ligand-pocket distance.
    """

    def __init__(self, d_model, num_heads, dropout):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert self.head_dim * num_heads == d_model

        # Cross-attention projections: query from the attending stream,
        # key/value from the attended stream.
        self.q_lig = nn.Linear(d_model, d_model)
        self.kv_pock = nn.Linear(d_model, d_model * 2)
        self.q_pock = nn.Linear(d_model, d_model)
        self.kv_lig = nn.Linear(d_model, d_model * 2)
        self.out_lig = nn.Linear(d_model, d_model)
        self.out_pock = nn.Linear(d_model, d_model)
        self.norm_lig = nn.LayerNorm(d_model)
        self.norm_pock = nn.LayerNorm(d_model)
        self.ffn_lig = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model))
        self.ffn_pock = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model))
        self.norm_lig2 = nn.LayerNorm(d_model)
        self.norm_pock2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def _mha(self, q_w, q_b, kv_w, kv_b, x_q, x_kv, bias, key_mask):
        """Multi-head cross-attention with additive pair bias.

        x_q attends to x_kv: A_ij = Q_i·K_j^T/sqrt(d) + bias_ij over
        (B,H,Nq,Nk), softmax over the key axis. key_mask (B,Nk) masks
        padded key positions.
        """
        B, Nq, D = x_q.shape
        Nk = x_kv.shape[1]
        H, Dh = self.num_heads, self.head_dim
        q = F.linear(x_q, q_w, q_b).reshape(B, Nq, H, Dh)
        kv = F.linear(x_kv, kv_w, kv_b).reshape(B, Nk, 2, H, Dh)
        k, v = kv[:, :, 0], kv[:, :, 1]
        attn = torch.einsum("bihd,bjhd->bhij", q, k) / (Dh ** 0.5)
        attn = attn + bias.permute(0, 3, 1, 2)  # (B,H,Nq,Nk) add pair bias
        attn = attn.masked_fill(~key_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = F.dropout(attn, p=self.dropout.p, training=self.training)
        out = torch.einsum("bhij,bjhd->bihd", attn, v).reshape(B, Nq, D)
        return out

    def forward(self, h_lig, h_pock, pair_bias, pair_bias_t, lig_mask, pock_mask):
        # Ligand attends to pocket (with distance bias)
        attn_lig = self._mha(self.q_lig.weight, self.q_lig.bias,
                             self.kv_pock.weight, self.kv_pock.bias,
                             h_lig, h_pock, pair_bias, pock_mask)
        h_lig = self.norm_lig(h_lig + self.dropout(self.out_lig(attn_lig)))
        h_lig = self.norm_lig2(h_lig + self.dropout(self.ffn_lig(h_lig)))

        # Pocket attends to ligand
        attn_pock = self._mha(self.q_pock.weight, self.q_pock.bias,
                              self.kv_lig.weight, self.kv_lig.bias,
                              h_pock, h_lig, pair_bias_t, lig_mask)
        h_pock = self.norm_pock(h_pock + self.dropout(self.out_pock(attn_pock)))
        h_pock = self.norm_pock2(h_pock + self.dropout(self.ffn_pock(h_pock)))

        return h_lig, h_pock