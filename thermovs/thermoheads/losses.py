"""Multi-task loss with physics consistency constraint."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ThermoMultiTaskLoss(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        self.weights = weights or {
            "dG": 1.0,
            "dH": 0.3,
            "TdS": 0.3,
            "physics": 0.5,
            "selectivity": 0.2,
            "toxicity": 0.1,
            "uncertainty": 0.05,
        }
        self.reg = nn.HuberLoss(delta=1.0)

    def forward(self, preds, targets, mask=None):
        """Compute multi-task loss with optional per-sample label masks.

        Args:
            preds: dict of (B,) or (B,1) prediction tensors
            targets: dict of (B,) target tensors (missing keys = unsupervised)
            mask: optional dict key -> (B,) bool tensor; False entries are
                excluded from that head's regression loss (partial labels
                for joint PDBBind-dG + PLBD-triplet training). Physics and
                uncertainty terms always apply densely.
        """
        losses = {}
        for k in ["dG", "dH", "TdS"]:
            if k in targets and targets[k] is not None:
                p = preds[k].reshape(-1)
                t = targets[k].reshape(-1)
                if mask is not None and k in mask and mask[k] is not None:
                    m = mask[k].reshape(-1).bool()
                    if m.any():
                        losses[k] = self.reg(p[m], t[m])
                    else:
                        losses[k] = torch.zeros((), device=p.device)
                else:
                    losses[k] = self.reg(p, t)
        if all(k in preds for k in ["dG", "dH", "TdS"]):
            losses["physics"] = F.mse_loss(
                preds["dG"].reshape(-1),
                preds["dH"].reshape(-1) - preds["TdS"].reshape(-1),
            )
        if "selectivity" in targets and targets["selectivity"] is not None:
            losses["selectivity"] = self.reg(
                preds["selectivity"].reshape(-1),
                targets["selectivity"].reshape(-1),
            )
        if "toxicity" in targets and targets["toxicity"] is not None:
            losses["toxicity"] = F.binary_cross_entropy_with_logits(
                preds["toxicity_logits"], targets["toxicity"]
            )
        if "dG" in targets and targets["dG"] is not None and "epistemic_var" in preds:
            v = preds["epistemic_var"].reshape(-1)
            dg = preds["dG"].reshape(-1)
            tdg = targets["dG"].reshape(-1)
            if mask is not None and "dG" in mask and mask["dG"] is not None:
                m = mask["dG"].reshape(-1).bool()
                if m.any():
                    losses["uncertainty"] = (
                        0.5 * (torch.log(v[m]) + (tdg[m] - dg[m]) ** 2 / v[m]).mean()
                    )
            else:
                losses["uncertainty"] = (
                    0.5 * (torch.log(v) + (tdg - dg) ** 2 / v).mean()
                )
        losses["total"] = sum(
            self.weights.get(k, 0.0) * v for k, v in losses.items()
        )
        return losses
