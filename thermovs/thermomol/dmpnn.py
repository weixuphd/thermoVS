"""Enhanced Directed Message Passing Neural Network (ChemProp-style).

Key differences from standard MPNN:
- Bond-directed messages (a→b vs b→a are different edges)
- Separate edge hidden states updated iteratively
- Atom states derived from aggregated incoming edge states
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DMPNNEncoder(nn.Module):
    """Directed MPNN producing atom and molecule representations.

    Architecture:
    1. Project atom and bond features to hidden_size
    2. For depth iterations:
       a. Compute messages from [src_atom, dst_atom, bond_hidden]
       b. Aggregate incoming messages per atom (scatter_sum)
       c. Update atom states via GRU
       d. Update bond states residually
    3. Readout: mean-pool atom states per molecule
    """

    def __init__(
        self,
        hidden_size: int = 512,
        depth: int = 5,
        bias: bool = False,
        dropout: float = 0.1,
        activation: str = "relu",
        atom_feat_dim: int = 55,
        bond_feat_dim: int = 13,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.depth = depth

        # Initial projections
        self.atom_init = nn.Linear(atom_feat_dim, hidden_size, bias=bias)
        self.bond_init = nn.Linear(bond_feat_dim, hidden_size, bias=bias)

        act_fn = nn.ReLU if activation == "relu" else nn.GELU

        # Message functions: [h_src, h_dst, h_bond] → message
        self.message_fns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size * 3, hidden_size, bias=bias),
                act_fn(),
                nn.Dropout(dropout),
            )
            for _ in range(depth)
        ])

        # Atom state updates
        self.atom_updates = nn.ModuleList([
            nn.GRUCell(hidden_size, hidden_size, bias=bias)
            for _ in range(depth)
        ])

        # Edge state updates (residual MLP)
        self.bond_updates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size, bias=bias),
                act_fn(),
                nn.Dropout(dropout),
            )
            for _ in range(depth)
        ])

        self.dropout = nn.Dropout(dropout)

    def forward(self, atom_features, bond_features, edge_index, batch_idx, atom_mask=None):
        """Forward pass.

        Args:
            atom_features: (total_atoms, atom_feat_dim)
            bond_features: (num_edges, bond_feat_dim)
            edge_index: (2, num_edges) with [src, dst]
            batch_idx: (total_atoms,) per-atom molecule index
            atom_mask: optional (batch, max_atoms) mask — not used in current impl

        Returns:
            h_atom: (total_atoms, hidden_size)
            h_mol: (batch_size, hidden_size) mean-pooled per molecule
        """
        # Initialize states
        h_atom = self.atom_init(atom_features)
        h_bond = self.bond_init(bond_features)

        src, dst = edge_index[0], edge_index[1]
        num_atoms = h_atom.shape[0]

        for layer_idx in range(self.depth):
            # --- Message computation ---
            msg_input = torch.cat([h_atom[src], h_atom[dst], h_bond], dim=-1)
            messages = self.message_fns[layer_idx](msg_input)

            # --- Atom update: aggregate incoming messages ---
            # For each atom j, sum messages from all edges where j is the destination
            h_atom_msg = torch.zeros(num_atoms, self.hidden_size, device=h_atom.device)
            h_atom_msg.scatter_add_(0, dst.unsqueeze(-1).expand(-1, self.hidden_size), messages)

            h_atom = self.atom_updates[layer_idx](h_atom_msg, h_atom)
            h_atom = self.dropout(h_atom)

            # --- Bond update: residual ---
            h_bond = h_bond + self.bond_updates[layer_idx](messages)
            h_bond = self.dropout(h_bond)

        # Molecular readout: mean pooling
        num_molecules = batch_idx.max().item() + 1
        h_mol = torch.zeros(num_molecules, self.hidden_size, device=h_atom.device)
        h_mol.scatter_add_(0, batch_idx.unsqueeze(-1).expand(-1, self.hidden_size), h_atom)
        # Count atoms per molecule for mean
        atom_counts = torch.zeros(num_molecules, device=h_atom.device)
        atom_counts.scatter_add_(0, batch_idx, torch.ones(num_atoms, device=h_atom.device))
        h_mol = h_mol / atom_counts.unsqueeze(-1).clamp(min=1)

        return h_atom, h_mol
