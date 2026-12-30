"""Thermodynamic prediction heads with gated fusion."""
import torch
import torch.nn as nn


class ThermodynamicPredictionHeads(nn.Module):
    def __init__(self, d_fused=256, n_toxicity=6):
        super().__init__()
        self.ensemble_gate = nn.Sequential(
            nn.Linear(d_fused + 4, d_fused), nn.Sigmoid()
        )

        def mlp(out_dim):
            return nn.Sequential(
                nn.Linear(d_fused, 512),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(512, 256),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(256, out_dim),
            )

        self.dG_head = mlp(1)
        self.dH_head = mlp(1)
        self.TdS_head = mlp(1)
        self.selectivity_head = mlp(1)
        self.toxicity_head = mlp(n_toxicity)
        self.epinet = nn.Sequential(
            nn.Linear(d_fused, 128), nn.GELU(), nn.Linear(128, 1)
        )

    def forward(self, h_fused, f_ensemble=None):
        if f_ensemble is not None:
            gate = self.ensemble_gate(torch.cat([h_fused, f_ensemble], dim=-1))
            h = h_fused + gate * h_fused
        else:
            h = h_fused
        return {
            "dG": self.dG_head(h),
            "dH": self.dH_head(h),
            "TdS": self.TdS_head(h),
            "selectivity": self.selectivity_head(h),
            "toxicity_logits": self.toxicity_head(h),
            "epistemic_var": torch.exp(self.epinet(h)).clamp(min=1e-6),
        }
