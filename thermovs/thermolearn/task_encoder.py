"""Task encoder: support set -> task embedding."""
import torch
import torch.nn as nn


class TaskEncoder(nn.Module):
    def __init__(self, d_molecule=512, d_task=128):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            d_molecule, num_heads=8, batch_first=True
        )
        self.proj = nn.Sequential(
            nn.Linear(d_molecule, 256), nn.GELU(), nn.Linear(256, d_task)
        )

    def forward(self, support_mols, support_labels):
        active_mask = support_labels > 0.5
        if active_mask.any() and (~active_mask).any():
            h_a = support_mols[active_mask]
            h_i = support_mols[~active_mask]
            attn_out, _ = self.cross_attn(
                h_a.unsqueeze(0), h_i.unsqueeze(0), h_i.unsqueeze(0)
            )
            feat = attn_out.mean(dim=1).squeeze(0)
        else:
            feat = support_mols.mean(dim=0)
        return self.proj(feat)
