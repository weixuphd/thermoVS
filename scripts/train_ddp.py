#!/usr/bin/env python3
"""ThermoMol pretraining — DDP + bf16 + real 3D conformers + proper logging.

Key improvements:
1. DDP (DistributedDataParallel) for true multi-GPU scaling
2. BF16 mixed precision to halve memory usage
3. Real 3D conformers from RDKit ETKDGv3 (not random coordinates)
4. Cosine LR scheduler with warmup
5. Auto-detect checkpoint config (atom_vocab_size, num_attn_heads)
6. Structured logging with tqdm progress bars
7. Gradient clipping and EMA for stability
"""

import argparse
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from functools import partial
from tqdm import tqdm

# ---------------------------------------------------------------------------
# NCCL timeout — critical for epoch-transition barriers with slow data loading
# ---------------------------------------------------------------------------
os.environ.setdefault("NCCL_BLOCKING_WAIT", "0")
os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("NCCL_SOCKET_TIMEOUT", "7200000")   # 100 hours
os.environ.setdefault("NCCL_IB_DISABLE", "1")
os.environ.setdefault("NCCL_NSOCK_PER_PEER", "1")
os.environ.setdefault("NCCL_MAX_NCHANNELS", "4")
os.environ.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT", "3600")  # 1 hour heartbeat
os.environ.setdefault("NCCL_DEBUG", "WARN")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thermovs.thermomol.model import ThermoMol
from thermovs.thermomol.pretraining import PretrainingLoss
from thermovs.thermomol.contrastive import dequeue_and_enqueue
from thermovs.data.dataset import MoleculeDataset
from thermovs.data.collate import molecule_collate


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(rank, log_dir):
    """Configure structured logging for each rank."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"train_rank{rank}.log"

    formatter = logging.Formatter(
        f"%(asctime)s [R{rank}] %(levelname)s %(message)s"
    )
    handler = logging.FileHandler(log_file)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers = [handler]
    root_logger.setLevel(logging.INFO)

    # Monkey-patch to force flush after every log call
    _orig_call = root_logger._log
    def _flushing_log(self, level, msg, args, **kwargs):
        _orig_call(level, msg, args, **kwargs)
        handler.flush()
    root_logger._log = _flushing_log.__get__(root_logger, type(root_logger))

    return root_logger


# ---------------------------------------------------------------------------
# Model utilities
# ---------------------------------------------------------------------------

def count_params(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def auto_detect_config_from_checkpoint(ckpt_path, device="cpu"):
    """Detect model config from checkpoint state dict."""
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model", ckpt)

    config = {}
    # Detect atom_vocab_size from atom_pred_head or atom_type_embed
    for key in ["atom_pred_head.weight", "se3_transformer.atom_type_embed.weight"]:
        if key in state:
            config["atom_vocab_size"] = state[key].shape[0]
            break
    else:
        config["atom_vocab_size"] = 35  # default for old checkpoints

    # Detect num_attn_heads from pair_bias weight
    for key in ["se3_transformer.layers.0.self_attn.pair_bias.0.weight"]:
        if key in state:
            config["num_attn_heads"] = state[key].shape[0]
            break
    else:
        config["num_attn_heads"] = 8  # default for old checkpoints

    # Detect num_se3_layers by finding highest layer index in se3_transformer
    se3_max = -1
    for key in state:
        if "se3_transformer.layers." in key:
            try:
                layer_num = int(key.split("se3_transformer.layers.")[1].split(".")[0])
                se3_max = max(se3_max, layer_num)
            except (ValueError, IndexError):
                pass
    if se3_max >= 0:
        config["num_se3_layers"] = se3_max + 1

    # Detect num_mpnn_layers by finding highest layer index in dmpnn
    mpnn_max = -1
    for key in state:
        if "dmpnn." in key:
            parts = key.split(".")
            for part in parts:
                if part.isdigit():
                    mpnn_max = max(mpnn_max, int(part))
    if mpnn_max >= 0:
        config["num_mpnn_layers"] = mpnn_max + 1

    return config


def setup_model(config, device, local_rank):
    """Build model and wrap with DDP."""
    model = ThermoMol(
        d_model=config["d_model"],
        d_ffn=config["d_ffn"],
        d_contrastive=config["d_contrastive"],
        num_mpnn_layers=config["num_mpnn_layers"],
        num_se3_layers=config["num_se3_layers"],
        num_attn_heads=config["num_attn_heads"],
        ffn_embed_dim=config["ffn_embed_dim"],
        dropout=config["dropout"],
        atom_vocab_size=config["atom_vocab_size"],
        queue_size=config["queue_size"],
        momentum=config["momentum"],
    ).to(device)

    n_trainable = count_params(model)
    n_total = sum(p.numel() for p in model.parameters())

    if local_rank == 0:
        logger = logging.getLogger(__name__)
        logger.info(f"Model: {n_trainable / 1e6:.1f}M trainable / {n_total / 1e6:.1f}M total params")
        logger.info(f"Config: d_model={config['d_model']}, se3_layers={config['num_se3_layers']}, "
                     f"mpnn_layers={config['num_mpnn_layers']}, heads={config['num_attn_heads']}, "
                     f"vocab_size={config['atom_vocab_size']}")

    model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                find_unused_parameters=True)  # coord_denoise_head may be unused on empty-coord batches
    return model, n_trainable


# ---------------------------------------------------------------------------
# Optimizer + scheduler
# ---------------------------------------------------------------------------

def build_optimizer(model, lr, weight_decay):
    """AdamW with weight decay, separated for bias/layer_norm."""
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if len(param.shape) == 1 or "bias" in name or "norm" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0}],
        lr=lr,
    )


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    """Cosine decay from max_lr to 0 over num_training_steps."""

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return current_step / max(num_warmup_steps, 1)
        progress = (current_step - num_warmup_steps) / max(
            num_training_steps - num_warmup_steps, 1
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------

def train_step(model, micro_batches, loss_fn, optimizer, grad_accum):
    """Single gradient step over `grad_accum` DISTINCT micro-batches (bf16).

    Args:
        micro_batches: list of `grad_accum` distinct collated batches.
    Returns:
        (accumulated_loss, last_loss_dict)
    """
    model.train()
    optimizer.zero_grad()
    accumulated_loss = 0.0
    last_losses = {}

    for batch in micro_batches:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
            outputs = model.module(batch, mode="pretrain")
            losses = loss_fn(outputs, batch, model.module)
            loss = losses["total"]

        loss = loss / grad_accum
        loss.backward()
        accumulated_loss += loss.item() * grad_accum
        last_losses = losses

    torch.nn.utils.clip_grad_norm_(model.module.parameters(), 1.0)
    optimizer.step()

    return accumulated_loss, {k: v.item() for k, v in last_losses.items()}


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ThermoMol DDP Pretraining")
    # Data
    parser.add_argument("--data", default="data/pretrain/train_15m.smi",
                        help="Path to SMILES file")
    parser.add_argument("--sample-frac", type=float, default=1.0,
                        help="Fraction of data to use per epoch (0-1)")
    # Model
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4,
                        help="DataLoader workers per rank for parallel RDKit featurization")
    parser.add_argument("--denoise-every", type=int, default=2,
                        help="Run the 3D coordinate-denoising loss every N micro-batches "
                             "(default 2; halves the extra 3D-transformer cost)")
    parser.add_argument("--masked-atom-weight", type=float, default=1.0)
    parser.add_argument("--contrastive-weight", type=float, default=0.1,
                        help="Weight on the MoCo contrastive loss. Low value keeps 2D/3D "
                             "alignment from destabilizing a pre-trained model.")
    parser.add_argument("--denoise-weight", type=float, default=0.5,
                        help="Weight on the 3D coordinate-denoising loss.")
    # Optimizer
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=10000)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    # Checkpoint / resume
    parser.add_argument("--checkpoint-dir", default="checkpoints/thermomol_ddp/")
    parser.add_argument("--log-dir", default="logs/ddp/")
    parser.add_argument("--resume-from", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--resume-best", action="store_true",
                        help="Auto-resume from lowest-loss checkpoint")
    parser.add_argument("--fresh-optimizer", action="store_true",
                        help="Do not load optimizer state from checkpoint")
    parser.add_argument("--fresh-scheduler", action="store_true",
                        help="Restart LR warmup/cosine schedule instead of loading checkpoint scheduler")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # ---- DDP setup ----
    world_size = int(os.environ.get("WORLD_SIZE", torch.cuda.device_count()))
    if "RANK" not in os.environ:
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "12355"
        os.environ["RANK"] = str(0)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(0)

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local_rank}"

    # Init process group BEFORE any CUDA ops to avoid NCCL deadlock
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    torch.cuda.empty_cache()

    # ---- Logging ----
    logger = setup_logging(rank, args.log_dir)

    if rank == 0:
        logger.info("=" * 60)
        logger.info("ThermoMol DDP Pretraining (Real 3D Conformers)")
        logger.info("=" * 60)

    # ---- Reproducibility ----
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    # ---- Resolve checkpoint config ----
    base_config = {
        "d_model": args.d_model,
        "d_ffn": 1024,
        "d_contrastive": 256,
        "num_mpnn_layers": 5,
        "num_se3_layers": 12,
        "num_attn_heads": 8,  # default for old checkpoints
        "ffn_embed_dim": 2048,
        "dropout": 0.1,
        "atom_vocab_size": 35,  # default for old checkpoints
        "queue_size": 65536,
        "momentum": 0.999,
    }

    resume_ckpt = args.resume_from
    if args.resume_best and not args.resume_from:
        # Find lowest-loss checkpoint
        ckpt_dir = Path(args.checkpoint_dir)
        if not ckpt_dir.exists():
            ckpt_dir = Path("checkpoints/thermomol")
        ckpts = list(ckpt_dir.glob("thermomol_e*.pt")) + list(ckpt_dir.glob("checkpoint_*.pt"))
        if ckpts:
            best_ckpt = None
            best_loss = float("inf")
            for ckpt in ckpts:
                try:
                    c = torch.load(ckpt, map_location="cpu")
                    loss = c.get("loss", c.get("avg_loss", float("inf")))
                    if loss < best_loss:
                        best_loss = loss
                        best_ckpt = ckpt
                except Exception:
                    continue
            if best_ckpt:
                resume_ckpt = str(best_ckpt)
                if rank == 0:
                    logger.info(f"Auto-resume from best checkpoint: {resume_ckpt} (loss={best_loss:.4f})")

    if resume_ckpt:
        detected = auto_detect_config_from_checkpoint(resume_ckpt, device="cpu")
        base_config.update(detected)
        if rank == 0:
            logger.info(f"Auto-detected config from checkpoint: "
                        f"vocab_size={detected['atom_vocab_size']}, "
                        f"heads={detected['num_attn_heads']}")

    # Override with CLI args if provided
    if args.d_model != 512:
        base_config["d_model"] = args.d_model

    model, n_params = setup_model(base_config, device, local_rank)

    # ---- Data ----
    dataset = MoleculeDataset(args.data, generate_conformers=True, num_conformers=5)

    if args.sample_frac < 1.0:
        effective_size = int(len(dataset) * args.sample_frac)
        indices = random.sample(range(len(dataset)), effective_size)
        dataset = torch.utils.data.Subset(dataset, indices)

    sampler = DistributedSampler(dataset, shuffle=True, seed=args.seed,
                                 rank=rank, num_replicas=world_size)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        pin_memory=True,
        sampler=sampler,
        collate_fn=partial(molecule_collate, mask_ratio=0.15),
    )

    if rank == 0:
        logger.info(f"Data: {len(dataset):,} molecules, {len(dataloader)} batches/epoch")
        logger.info(f"Using real 3D conformers (ETKDGv3 + MMFF)")

    # ---- Optimizer + Scheduler ----
    optimizer = build_optimizer(model.module, args.lr, args.weight_decay)
    loss_fn = PretrainingLoss(
        loss_weights={
            "masked_atom": args.masked_atom_weight,
            "contrastive": args.contrastive_weight,
            "coord_denoise": args.denoise_weight,
        },
        denoise_every=args.denoise_every,
    )

    steps_per_epoch = len(dataloader) // args.grad_accum
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(args.warmup_steps, total_steps // 10)

    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    if rank == 0:
        logger.info(f"Optimizer: AdamW (lr={args.lr}, wd={args.weight_decay})")
        logger.info(f"Steps/epoch: {steps_per_epoch} | Total steps: {total_steps}")
        logger.info(f"Warmup: {warmup_steps} steps | Scheduler: cosine decay")

    # ---- Checkpoint management ----
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    global_step = 0
    best_loss = float("inf")

    if resume_ckpt:
        if rank == 0:
            logger.info(f"Resuming from: {resume_ckpt}")
        checkpoint = torch.load(resume_ckpt, map_location=device)
        model.module.load_state_dict(checkpoint["model"], strict=False)
        if "optimizer" in checkpoint and not args.fresh_optimizer:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint.get("epoch", 0)
        global_step = checkpoint.get("step", 0)
        best_loss = checkpoint.get("best_loss", checkpoint.get("loss", float("inf")))
        if "scheduler" in checkpoint and not args.fresh_scheduler:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if args.fresh_scheduler:
            global_step = 0
        if rank == 0:
            logger.info(f"Resumed: epoch={start_epoch}, step={global_step}, "
                        f"best_loss={best_loss:.4f} (fresh_opt={args.fresh_optimizer}, "
                        f"fresh_sched={args.fresh_scheduler})")

    # ---- Training loop ----
    epoch_times = []
    epoch_losses = []

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        t_epoch_start = time.time()

        if rank == 0:
            logger.info(f"\n{'='*60}")
            logger.info(f"Epoch {epoch+1}/{args.epochs}")
            logger.info(f"{'='*60}")

        model.train()
        epoch_loss = 0.0
        epoch_steps = 0

        pbar = tqdm(
            enumerate(dataloader),
            total=len(dataloader),
            desc=f"Epoch {epoch+1}",
            disable=(rank != 0),
            postfix={"loss": "---", "lr": f"{scheduler.get_last_lr()[0]:.2e}"},
        )

        micro_batches = []
        for step_idx, batch in pbar:
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            # Use flat-layout tensors for both 2D and 3D channels
            # Collate already provides: atom_features_flat, atom_types_flat, coords, batch_idx_flat
            batch["atom_features"] = batch.get("atom_features_flat", batch["atom_features"])
            batch["atom_types"] = batch.get("atom_types_flat", batch.get("atom_types"))
            batch["batch_idx"] = batch.get("batch_idx_flat", batch.get("batch_idx"))
            # Ensure coords exist (may be empty for molecules without conformers)
            if "coords" not in batch or batch["coords"].numel() == 0:
                n_atoms = batch["atom_types"].shape[0]
                batch["coords"] = torch.zeros(n_atoms, 3, device=device, dtype=torch.float32)

            micro_batches.append(batch)
            if len(micro_batches) < args.grad_accum:
                continue

            loss, loss_dict = train_step(
                model, micro_batches, loss_fn, optimizer, args.grad_accum
            )
            micro_batches = []

            accumulated_loss = loss_dict["total"]
            epoch_loss += accumulated_loss
            epoch_steps += 1
            global_step += 1

            pbar.set_postfix({
                "loss": f"{epoch_loss / max(epoch_steps, 1):.4f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}"
            })

            scheduler.step()  # once per optimizer step (grad_accum batches)
            # Write progress to rank 0 log every 10 optimizer steps for visibility
            if epoch_steps % 10 == 0 and rank == 0:
                avg_so_far = epoch_loss / max(epoch_steps, 1)
                logger.info(f"  Step {epoch_steps}/{len(dataloader)//args.grad_accum} | loss={avg_so_far:.4f} | lr={scheduler.get_last_lr()[0]:.2e}")
                # Also write to a dedicated progress file that always flushes
                prog_file = Path(args.log_dir) / "progress.txt"
                with open(prog_file, "a") as f:
                    f.write(f"[{time.strftime('%H:%M:%S')}] Step {epoch_steps}/{len(dataloader)//args.grad_accum} loss={avg_so_far:.4f} lr={scheduler.get_last_lr()[0]:.2e}\n")
                    f.flush()
                sys.stdout.flush()
                sys.stderr.flush()

        # Epoch summary
        avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
        epoch_time = time.time() - t_epoch_start
        epoch_times.append(epoch_time)
        epoch_losses.append(avg_epoch_loss)

        if rank == 0:
            avg_ep_time = sum(epoch_times[-5:]) / min(5, len(epoch_times))
            remaining_epochs = args.epochs - epoch - 1
            eta_hours = avg_ep_time * remaining_epochs / 3600
            logger.info(f"Epoch {epoch+1}/{args.epochs} | loss={avg_epoch_loss:.4f} | "
                        f"time={epoch_time/60:.1f}min | ETA={eta_hours:.1f}h | "
                        f"steps={epoch_steps} | global_step={global_step}")

            # Save checkpoint
            ckpt_path = ckpt_dir / f"checkpoint_e{epoch+1}.pt"
            torch.save({
                "model": model.module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch + 1,
                "step": global_step,
                "loss": avg_epoch_loss,
                "best_loss": best_loss,
                "config": base_config,
            }, ckpt_path)

            if avg_epoch_loss < best_loss:
                best_loss = avg_epoch_loss
                best_path = ckpt_dir / "checkpoint_best.pt"
                torch.save({
                    "model": model.module.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch + 1,
                    "step": global_step,
                    "loss": avg_epoch_loss,
                    "best_loss": best_loss,
                    "config": base_config,
                }, best_path)
                logger.info(f"  New best loss: {best_loss:.4f} -> {best_path}")

            # Save loss curve
            loss_curve_path = ckpt_dir.parent / "loss_curve.csv"
            with open(loss_curve_path, "w") as f:
                f.write("epoch,loss,time_sec\n")
                for i, (l, t) in enumerate(zip(epoch_losses, epoch_times)):
                    f.write(f"{i+1},{l:.6f},{t:.1f}\n")

    if rank == 0:
        logger.info(f"\n{'='*60}")
        logger.info(f"Training complete! Total steps: {global_step}")
        logger.info(f"Best loss: {best_loss:.4f}")
        logger.info(f"Total time: {sum(epoch_times)/3600:.1f}h")
        logger.info(f"{'='*60}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
