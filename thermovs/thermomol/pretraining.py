"""3-task pretraining loss for ThermoMol."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from thermovs.thermomol.contrastive import MoCoContrastiveLoss, dequeue_and_enqueue


class PretrainingLoss(nn.Module):
    """Combined pretraining loss: masked atom + contrastive + coord denoise.

    Three tasks:
    1. Masked atom type prediction (on 2D channel)
    2. Cross-modal contrastive alignment (2D ↔ 3D)
    3. Coordinate denoising via ThermoMol.denoise_3d_loss (Uni-Mol style)

    Loss weights default: masked_atom=1.0, contrastive=1.0, coord_denoise=0.5
    """

    def __init__(self, loss_weights=None, denoise_every: int = 1):
        super().__init__()
        self.weights = loss_weights or {
            "masked_atom": 1.0,
            "contrastive": 1.0,
            "coord_denoise": 0.5,
        }
        self.contrastive_loss = MoCoContrastiveLoss(temperature=0.07)
        self.denoise_every = denoise_every
        self._denoise_step = 0

    def forward(self, outputs, batch, model=None):
        """Compute combined pretraining loss.

        Args:
            outputs: dict from ThermoMol.forward(mode="pretrain")
            batch: input batch dict
            model: ThermoMol instance (needed for queue update + momentum)

        Returns:
            dict with "total" and per-task loss values
        """
        losses = {}

        # Task 1: Masked atom type prediction
        if "atom_logits" in outputs and "true_atom_types" in batch and "mask_idx" in batch:
            mask_idx = batch["mask_idx"]  # (B, K)
            flat_targets = batch["true_atom_types"].view(-1)  # (B*K,)

            # Padded entries are -1 sentinels — exclude them from the loss
            flat_atom_idx = mask_idx.view(-1)
            valid = flat_atom_idx >= 0
            flat_atom_idx = flat_atom_idx[valid]
            flat_targets = flat_targets[valid]

            if flat_atom_idx.numel() > 0:
                flat_logits = outputs["atom_logits"][flat_atom_idx]  # (K_valid, vocab)
                losses["masked_atom"] = F.cross_entropy(flat_logits, flat_targets)
            else:
                losses["masked_atom"] = torch.tensor(0.0, device=outputs["atom_logits"].device)

        # Task 2: Cross-modal contrastive alignment
        if "z_2d" in outputs and "z_3d" in outputs and model is not None:
            losses["contrastive"] = self.contrastive_loss(
                outputs["z_2d"], outputs["z_3d"],
                model.queue_2d, model.queue_3d,
            )
            # Update negative queues with momentum encodings (keys).
            # .data swap avoids in-place version-bump that breaks autograd.
            with torch.no_grad():
                z_2d_m = outputs.get("z_2d_momentum", outputs["z_2d"].detach())
                z_3d_m = outputs.get("z_3d_momentum", outputs["z_3d"].detach())
                model.queue_2d.data = dequeue_and_enqueue(model.queue_2d, z_2d_m)
                model.queue_3d.data = dequeue_and_enqueue(model.queue_3d, z_3d_m)
            # Momentum update encoders
            model._momentum_update()

        # Task 3: 3D coordinate denoising (improves 3D-channel geometry learning)
        if self.weights.get("coord_denoise", 0.0) > 0 and model is not None and "coords" in batch:
            self._denoise_step += 1
            if self._denoise_step % self.denoise_every == 0:
                denoise_loss, _ = model.denoise_3d_loss(batch)
                losses["coord_denoise"] = denoise_loss

        losses["total"] = sum(
            self.weights.get(k, 0.0) * v for k, v in losses.items()
        )
        return losses
