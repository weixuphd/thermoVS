"""ThermoMol: Dual-channel pretraining model combining D-MPNN + SE(3) Transformer."""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from thermovs.thermomol.dmpnn import DMPNNEncoder
from thermovs.thermomol.se3_transformer import SE3TransformerEncoder
from thermovs.thermomol.contrastive import CrossModalAligner


class ThermoMol(nn.Module):
    """Dual-channel molecular foundation model.

    2D Channel: D-MPNN for topological features
    3D Channel: SE(3)-Invariant Transformer for geometric features
    Cross-Modal: Contrastive alignment between channels via InfoNCE
    """

    def __init__(
        self,
        d_model: int = 512,
        d_ffn: int = 1024,
        d_contrastive: int = None,
        num_mpnn_layers: int = 5,
        num_se3_layers: int = 12,
        num_attn_heads: int = 8,
        ffn_embed_dim: int = 2048,
        dropout: float = 0.1,
        atom_vocab_size: int = 35,
        atom_feat_dim: int = 55,
        bond_feat_dim: int = 13,
        queue_size: int = 65536,
        momentum: float = 0.999,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_contrastive = d_contrastive if d_contrastive is not None else d_model // 2
        self.momentum = momentum

        # 2D Channel
        self.dmpnn = DMPNNEncoder(
            hidden_size=d_model,
            depth=num_mpnn_layers,
            dropout=dropout,
            atom_feat_dim=atom_feat_dim,
            bond_feat_dim=bond_feat_dim,
        )
        self.dmpnn_ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
        )

        # 3D Channel
        self.se3_transformer = SE3TransformerEncoder(
            num_layers=num_se3_layers,
            atom_embed_dim=d_model,
            pair_embed_dim=64,
            num_attention_heads=num_attn_heads,
            ffn_embed_dim=ffn_embed_dim,
            dropout=dropout,
            atom_vocab_size=atom_vocab_size,
        )

        # Cross-modal alignment
        self.aligner = CrossModalAligner(d_in=d_model, d_proj=self.d_contrastive)

        # Pretraining head: masked atom type prediction
        self.atom_pred_head = nn.Linear(d_model, atom_vocab_size)

        # 3D denoising head: predict per-atom coordinate noise (Uni-Mol style)
        self.coord_denoise_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )

        # Momentum encoders for MoCo (not trained by gradient)
        self.momentum_dmpnn = copy.deepcopy(self.dmpnn)
        self.momentum_se3 = copy.deepcopy(self.se3_transformer)
        for p in self.momentum_dmpnn.parameters():
            p.requires_grad = False
        for p in self.momentum_se3.parameters():
            p.requires_grad = False

        # Negative queues
        self.register_buffer("queue_2d", F.normalize(torch.randn(queue_size, self.d_contrastive), dim=-1))
        self.register_buffer("queue_3d", F.normalize(torch.randn(queue_size, self.d_contrastive), dim=-1))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update(self):
        """Update momentum encoders with exponential moving average."""
        for p, mp in zip(self.dmpnn.parameters(), self.momentum_dmpnn.parameters()):
            mp.data = mp.data * self.momentum + p.data * (1.0 - self.momentum)
        for p, mp in zip(self.se3_transformer.parameters(), self.momentum_se3.parameters()):
            mp.data = mp.data * self.momentum + p.data * (1.0 - self.momentum)

    def forward(self, batch, mode="pretrain"):
        """Forward pass with multiple operating modes.

        Args:
            batch: dict with molecule data
            mode: "pretrain" | "encode_2d" | "encode_3d" | "encode_fused"

        Returns:
            dict with representations depending on mode
        """
        # === 2D Channel ===
        atom_features = batch.get("atom_features_flat", batch["atom_features"])
        atom_types_3d = batch.get(
            "atom_types_flat",
            batch.get("atom_types", batch.get("atom_types_3d", batch["atom_types"])),
        )
        batch_idx = batch.get("batch_idx_flat", batch.get("batch_idx"))

        if batch.get("edge_index") is not None and batch["edge_index"].numel() > 0:
            h_2d_atom, h_2d_mol = self.dmpnn(
                atom_features,
                batch["edge_attr"],
                batch["edge_index"],
                batch_idx,
            )
        else:
            h_2d_mol = torch.zeros(
                batch_idx.max().item() + 1, self.d_model,
                device=batch["atom_features"].device
            )
            h_2d_atom = torch.zeros(atom_features.shape[0], self.d_model,
                                    device=batch["atom_features"].device)
        h_2d_mol = self.dmpnn_ffn(h_2d_mol)

        # === 3D Channel ===
        h_3d_mol = self.se3_transformer(
            atom_types_3d,
            batch["coords"],
            batch_idx,
        )

        # === Encode modes (inference) ===
        if mode == "encode_2d":
            return {"h": h_2d_mol, "h_atom": h_2d_atom}
        elif mode == "encode_3d":
            return {"h": h_3d_mol}
        elif mode == "encode_fused":
            return {"h": (h_2d_mol + h_3d_mol) / 2.0, "h_2d": h_2d_mol, "h_3d": h_3d_mol}

        # === Pretrain mode ===
        # Cross-modal projections
        z_2d, z_3d = self.aligner(h_2d_mol, h_3d_mol)

        # Momentum encodings for MoCo keys (not trained by gradient)
        with torch.no_grad():
            if batch.get("edge_index") is not None and batch["edge_index"].numel() > 0:
                _, h_2d_mol_momentum = self.momentum_dmpnn(
                    atom_features, batch["edge_attr"],
                    batch["edge_index"], batch_idx,
                )
                h_2d_mol_momentum = self.dmpnn_ffn(h_2d_mol_momentum)
            else:
                h_2d_mol_momentum = h_2d_mol
            h_3d_mol_momentum = self.momentum_se3(
                atom_types_3d,
                batch["coords"], batch_idx,
            )
        z_2d_momentum, z_3d_momentum = self.aligner(h_2d_mol_momentum, h_3d_mol_momentum)

        # Masked atom prediction (from 2D channel)
        atom_logits = self.atom_pred_head(h_2d_atom)

        return {
            "h_2d": h_2d_mol,
            "h_3d": h_3d_mol,
            "z_2d": z_2d,
            "z_3d": z_3d,
            "z_2d_momentum": z_2d_momentum,
            "z_3d_momentum": z_3d_momentum,
            "atom_logits": atom_logits,
            "h_2d_atom": h_2d_atom,
        }

    def denoise_3d_loss(self, batch, noise_scale: float = 0.2, mask_ratio: float = 0.15):
        """3D coordinate denoising auxiliary task (Uni-Mol style).

        Perturbs a random subset of atom coordinates, encodes the noisy structure
        with the SE(3) transformer, and predicts the applied noise. This forces the
        3D channel to learn local geometry rather than only global shape.
        """
        coords = batch.get("coords")
        if coords is None or coords.numel() == 0:
            return torch.zeros((), device=next(self.parameters()).device), 0
        atom_types = batch.get("atom_types_flat", batch.get("atom_types"))
        batch_idx = batch.get("batch_idx_flat", batch.get("batch_idx"))
        N = coords.shape[0]
        n_masked = max(1, int(N * mask_ratio))
        noise_idx = torch.randperm(N, device=coords.device)[:n_masked]
        noise = torch.randn(n_masked, 3, device=coords.device) * noise_scale
        coords_noisy = coords.clone()
        coords_noisy[noise_idx] = coords_noisy[noise_idx] + noise
        h_atom, _ = self.se3_transformer(atom_types, coords_noisy, batch_idx, return_atom=True)
        pred = self.coord_denoise_head(h_atom[noise_idx])
        return F.mse_loss(pred, noise), n_masked
