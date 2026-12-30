"""MoCo-v2 style cross-modal contrastive alignment between 2D and 3D representations."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAligner(nn.Module):
    """Projection heads mapping 2D and 3D representations to a shared contrastive space."""

    def __init__(self, d_in: int = 512, d_proj: int = 256):
        super().__init__()
        self.proj_2d = nn.Sequential(
            nn.Linear(d_in, d_in),
            nn.ReLU(),
            nn.Linear(d_in, d_proj),
        )
        self.proj_3d = nn.Sequential(
            nn.Linear(d_in, d_in),
            nn.ReLU(),
            nn.Linear(d_in, d_proj),
        )

    def forward(self, h_2d, h_3d):
        """Project and L2-normalize both modalities.

        Args:
            h_2d: (B, d_in) 2D representations
            h_3d: (B, d_in) 3D representations

        Returns:
            z_2d, z_3d: (B, d_proj) normalized projections
        """
        z_2d = F.normalize(self.proj_2d(h_2d), dim=-1)
        z_3d = F.normalize(self.proj_3d(h_3d), dim=-1)
        return z_2d, z_3d


class MoCoContrastiveLoss(nn.Module):
    """InfoNCE contrastive loss with momentum queue for negative samples.

    For molecule i, the positive pair is (z_i^2d, z_i^3d).
    Negatives come from a momentum-maintained queue (FIFO).

    L = -log(exp(sim(z_i^2d, z_i^3d) / tau) / Sigma_j exp(sim(z_i^2d, z_j) / tau))
    where j runs over {z_i^3d} U queue_3d.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_2d, z_3d, queue_2d, queue_3d):
        """Compute symmetric InfoNCE loss.

        Args:
            z_2d: (B, D) 2D projections (normalized)
            z_3d: (B, D) 3D projections (normalized)
            queue_2d: (Q, D) momentum queue for 2D
            queue_3d: (Q, D) momentum queue for 3D

        Returns:
            loss: scalar, mean of 2D->3D and 3D->2D losses
        """
        B = z_2d.shape[0]

        # Positive similarities: z_i^2d . z_i^3d / tau
        pos_sim = (z_2d * z_3d).sum(dim=-1) / self.temperature  # (B,)

        # Negative similarities: z_i^2d . queue_3d_j / tau
        neg_sim = z_2d @ queue_3d.T / self.temperature  # (B, Q)

        # Combine: [positive, queue_negatives]
        logits = torch.cat([pos_sim.unsqueeze(-1), neg_sim], dim=-1)  # (B, 1+Q)
        labels = torch.zeros(B, dtype=torch.long, device=z_2d.device)
        loss_2d_to_3d = F.cross_entropy(logits, labels)

        # Symmetric: 3D -> 2D
        pos_sim_3d = (z_3d * z_2d).sum(dim=-1) / self.temperature
        neg_sim_3d = z_3d @ queue_2d.T / self.temperature
        logits_3d = torch.cat([pos_sim_3d.unsqueeze(-1), neg_sim_3d], dim=-1)
        loss_3d_to_2d = F.cross_entropy(logits_3d, labels)

        return (loss_2d_to_3d + loss_3d_to_2d) / 2


def dequeue_and_enqueue(queue, new_items):
    """FIFO queue update.

    Args:
        queue: (Q, D) existing queue
        new_items: (B, D) items to add

    Returns:
        updated queue
    """
    Q = queue.shape[0]
    B = new_items.shape[0]
    if B >= Q:
        return new_items[-Q:].clone()
    out = torch.cat([queue[B:], new_items], dim=0)
    return out
