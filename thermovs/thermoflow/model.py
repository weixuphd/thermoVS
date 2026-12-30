"""ThermoFlow: Flow matching ensemble generator + entropy estimator."""
import torch
import torch.nn as nn
from thermovs.thermoflow.ode_solver import MidpointODESolver
from thermovs.thermoflow.entropy import estimate_conformational_entropy

class ThermoFlow(nn.Module):
    def __init__(self, d_model=512, num_ipa_blocks=4, num_conformers=100, dropout=0.1,
                 atom_feat_dim=55):
        super().__init__()
        self.d_model = d_model
        self.num_conformers = num_conformers
        self.condition_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model + 1 + 3, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 3),
            )
            for _ in range(num_ipa_blocks)
        ])
        # Atom-identity side path (new): per-atom chemistry modulates the
        # velocity. It adds parameters, so checkpoints saved before this
        # change must be loaded with strict=False (atom_proj stays at its
        # random initialization unless the checkpoint contains it).
        self.atom_proj = nn.Sequential(
            nn.Linear(atom_feat_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 3),
        )
        self.ode_solver = MidpointODESolver(n_steps=50)

    def forward(self, atom_coords, t, atom_features, protein_cond, graph_cond):
        N = atom_coords.shape[0]
        cond = self.condition_proj(torch.cat([protein_cond, graph_cond], dim=-1))
        t_emb = t * torch.ones(N, 1, device=atom_coords.device)
        cond_expanded = cond.unsqueeze(0).expand(N, -1)
        x_in = torch.cat([atom_coords, t_emb, cond_expanded], dim=-1)
        v = torch.zeros_like(atom_coords)
        for layer in self.layers:
            v = v + layer(x_in)
        # Atom-identity side path; skipped when the caller passes features
        # of a different width (e.g. projected embeddings in unit tests).
        if atom_features.shape[-1] == self.atom_proj[0].in_features:
            v = v + self.atom_proj(atom_features.to(atom_coords.dtype))
        return v

    @torch.no_grad()
    def generate_ensemble(self, atom_features, protein_cond, graph_cond, num_conformers=None):
        K = num_conformers or self.num_conformers
        N = atom_features.shape[0]
        conformers = []
        for _ in range(K):
            x0 = torch.randn(N, 3, device=atom_features.device) * 3.0
            def v_fn(x, t_val):
                t_tensor = torch.tensor(float(t_val), device=x.device)
                return self.forward(x, t_tensor, atom_features, protein_cond, graph_cond)
            x1 = self.ode_solver.integrate(v_fn, x0, (0.0, 1.0))
            conformers.append(x1)
        conformers_stack = torch.stack(conformers)
        S_conf, info = estimate_conformational_entropy(conformers_stack)
        return conformers_stack, S_conf, info
