"""Training orchestrator with mixed-precision, gradient accumulation, and checkpointing."""
import torch
import torch.nn as nn

# torch.amp.{autocast,GradScaler} (with a device argument) landed in 2.3, but
# the package declares torch>=2.1 and the Docker image ships 2.1. Keep both
# paths so the trainer imports and runs on either.
try:  # pragma: no cover - branch depends on the installed torch
    from torch.amp import autocast as _autocast_impl
    from torch.amp import GradScaler as _GradScaler
    _AMP_TAKES_DEVICE = True
except ImportError:  # pragma: no cover - torch < 2.3
    from torch.cuda.amp import autocast as _autocast_impl
    from torch.cuda.amp import GradScaler as _GradScaler
    _AMP_TAKES_DEVICE = False


def _autocast(device_type: str, enabled: bool):
    if _AMP_TAKES_DEVICE:
        return _autocast_impl(device_type, enabled=enabled)
    return _autocast_impl(enabled=enabled)


def _grad_scaler():
    return _GradScaler("cuda") if _AMP_TAKES_DEVICE else _GradScaler()


class Trainer:
    """Unified trainer supporting mixed precision, gradient accumulation, and gradient clipping."""

    def __init__(
        self,
        model,
        lr: float = 2e-4,
        weight_decay: float = 0.01,
        device: str = "cuda",
        mixed_precision: str = "bf16",
        grad_accum: int = 16,
        grad_clip: float = 1.0,
    ):
        self.model = model.to(device)
        self.device = device
        self.grad_accum = grad_accum
        self.grad_clip = grad_clip
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scaler = _grad_scaler() if mixed_precision == "fp16" else None
        self.use_amp = mixed_precision in ("fp16", "bf16")
        self.global_step = 0

    def train_step(self, batch, loss_fn):
        """Execute a single training step. Returns a dict of scalar loss values."""
        amp_device = "cuda" if str(self.device).startswith("cuda") else "cpu"
        with _autocast(amp_device, enabled=self.use_amp):
            outputs = self.model(batch, mode="pretrain")
            losses = loss_fn(outputs, batch, self.model)
            loss = losses["total"] / self.grad_accum

        if self.scaler:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        self.global_step += 1
        return {k: v.item() for k, v in losses.items()}

    def optimizer_step(self):
        """Apply accumulated gradients after `grad_accum` steps."""
        if self.global_step % self.grad_accum == 0:
            if self.scaler:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.grad_clip
            )
            if self.scaler:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.optimizer.zero_grad()

    def save_checkpoint(self, path: str):
        """Save model, optimizer state, and global step to a checkpoint file."""
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "step": self.global_step,
            },
            path,
        )

    def load_checkpoint(self, path: str):
        """Restore model and optimizer from a checkpoint file."""
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.global_step = ckpt.get("step", 0)
