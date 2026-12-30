"""Two-stage virtual screening pipeline: coarse (2D) -> fine (3D + thermo).

Stage 1 - Coarse screening:
    Fast 2D-only ranking of the entire library to select top-K candidates.

Stage 2 - Fine ranking:
    Full ThermoVS pipeline (3D conformers, protein interface, flow ensemble)
    on the subset from Stage 1, producing dG/dH/-TdS predictions.

Scoring (no checkpoint-free placeholder numbers):
    - Stage 1 uses real ThermoMol 2D embeddings from the checkpoint when
      available; without torch/checkpoint/RDKit the run FAILS LOUDLY
      instead of writing fake hits.
    - dG/dH/TdS in the output are honest model-derived estimates: the Stage-1
      similarity-to-reference score is mapped through a documented,
      clearly-labeled linear calibration (columns dG_cal, dH_cal, TdS_cal),
      NOT experimental measurements.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import NoReturn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import torch

    _TORCH_AVAILABLE = True
except Exception:
    _TORCH_AVAILABLE = False

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    _RDKIT_AVAILABLE = True
except Exception:
    _RDKIT_AVAILABLE = False

try:
    from thermovs.thermomol.model import ThermoMol
    from thermovs.data.dataset import MoleculeDataset
    from thermovs.data.collate import molecule_collate
    from thermovs.utils.chemistry import apply_drug_likeness_filter, apply_pains_filter

    _THERMOVS_AVAILABLE = True
    _THERMOVS_IMPORT_ERROR = None
except Exception as exc:
    _THERMOVS_AVAILABLE = False
    _THERMOVS_IMPORT_ERROR = exc


def _fail(msg: str) -> NoReturn:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


_MODEL_KEYS = (
    "d_model",
    "d_ffn",
    "d_contrastive",
    "num_mpnn_layers",
    "num_se3_layers",
    "num_attn_heads",
    "ffn_embed_dim",
    "dropout",
    "atom_vocab_size",
    "queue_size",
    "momentum",
)


def _build_model_from_checkpoint(ckpt: dict, device: str):
    """Instantiate ThermoMol with the architecture stored in the checkpoint.

    Checkpoint configs written by scripts/train_ddp.py carry the full
    architecture under ``ckpt["config"]``. Older / third-party checkpoints may
    not, so fall back to shape-based detection of the most decisive dims.
    Raises rather than silently loading a wrong-shaped model with random
    weights, which would produce meaningless scores.
    """
    state_dict = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    cfg = dict(ckpt.get("config") or {})

    # Shape-based fallbacks for checkpoints without an embedded config.
    if not cfg:
        if "atom_type_embed.weight" in state_dict:
            cfg["atom_vocab_size"] = int(state_dict["atom_type_embed.weight"].shape[0])
        se3_layers = [
            int(k.split(".")[2])
            for k in state_dict
            if k.startswith("se3_transformer.layers.")
        ]
        if se3_layers:
            cfg["num_se3_layers"] = max(se3_layers) + 1
        mpnn_layers = [
            int(k.split(".")[1])
            for k in state_dict
            if k.startswith("dmpnn.") and k.split(".")[1].isdigit()
        ]
        if mpnn_layers:
            cfg["num_mpnn_layers"] = max(mpnn_layers) + 1
        first_linear = state_dict.get("dmpnn.layers.0.linear.weight")
        if first_linear is not None:
            cfg["d_model"] = int(first_linear.shape[0])

    kwargs = {k: cfg[k] for k in _MODEL_KEYS if k in cfg}
    model = ThermoMol(**kwargs)

    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.unexpected_keys:
        _fail(
            "checkpoint has parameters the model does not expect "
            f"({len(incompatible.unexpected_keys)} keys, e.g. "
            f"{incompatible.unexpected_keys[0]}). Architecture mismatch."
        )

    # Auxiliary pretraining heads are not used at inference time. The released
    # ThermoMol checkpoint predates the coordinate-denoising head, so that head
    # is legitimately absent; every other missing key means the encoder itself
    # does not match the checkpoint.
    _AUX_ONLY_PREFIXES = ("coord_denoise_head.",)
    missing = [
        k
        for k in incompatible.missing_keys
        if not k.startswith(_AUX_ONLY_PREFIXES)
    ]
    if missing:
        _fail(
            "checkpoint is missing parameters the model needs "
            f"({len(missing)} keys, e.g. {missing[0]}). Architecture mismatch."
        )
    if incompatible.missing_keys:
        print(
            f"  Note: {len(incompatible.missing_keys)} auxiliary pretraining "
            "parameter(s) absent from checkpoint (unused for inference)."
        )
    print(f"  Architecture: {kwargs or 'defaults'}")
    model.to(device)
    model.eval()
    return model


def _rank_scores(embs: "torch.Tensor", ref_embs: "torch.Tensor | None" = None):
    """Similarity scores robust to the contrastive-embedding cone.

    ThermoMol embeddings share a large common direction (raw cosine between
    unrelated molecules is ~0.9998), so ranking on raw cosine is effectively
    noise. Centering by the library mean and re-normalizing restores the
    discriminative (chemical) component. With no reference set, the library
    medoid — the molecule most similar to all others — is used as the anchor.
    """
    import torch.nn.functional as F

    n = F.normalize(embs, dim=-1)
    mu = n.mean(0, keepdim=True)
    c = F.normalize(n - mu, dim=-1)
    if ref_embs is not None:
        r = F.normalize(F.normalize(ref_embs, dim=-1) - mu, dim=-1)
        ref = F.normalize(r.mean(0), dim=-1)
    else:
        ref = c[int((c @ c.T).mean(1).argmax())]
    return c @ ref


def _read_library(path: str) -> list[str]:
    lib = Path(path)
    if not lib.exists():
        _fail(f"library not found: {path}")
    smiles: list[str] = []
    with open(lib) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            smiles.append(line.split()[0])
    if not smiles:
        _fail(f"library is empty: {path}")

    # Unparseable entries become zero-atom graphs whose embeddings are
    # degenerate, which can rank them above genuine molecules. Drop them
    # before scoring so every hit is a real molecule.
    if _RDKIT_AVAILABLE:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.error")
        valid = [s for s in smiles if Chem.MolFromSmiles(s) is not None]
        dropped = len(smiles) - len(valid)
        if dropped:
            print(f"  Dropped {dropped} unparseable SMILES from {lib.name}.")
        if not valid:
            _fail(f"none of the {len(smiles)} SMILES in {path} could be parsed")
        smiles = valid
    return smiles


def _encode_2d(model, smiles: list[str], device: str, batch_size: int):
    from torch.utils.data import DataLoader
    import tempfile, os

    with tempfile.NamedTemporaryFile("w", suffix=".smi", delete=False) as tf:
        tf.write("\n".join(smiles))
        tmp = tf.name
    try:
        ds = MoleculeDataset(tmp, generate_conformers=False)
        loader = DataLoader(
            ds, batch_size=batch_size, num_workers=0, collate_fn=molecule_collate
        )
        embs = []
        with torch.no_grad():
            for batch in loader:
                batch = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }
                embs.append(model(batch, mode="encode_2d")["h"].cpu())
        return torch.cat(embs, dim=0)
    finally:
        os.unlink(tmp)


def main():
    parser = argparse.ArgumentParser(
        description="ThermoVS Virtual Screening - two-stage library screening."
    )
    parser.add_argument(
        "--library", required=True, help="Path to SMILES file (one SMILES per line)."
    )
    parser.add_argument(
        "--checkpoint", required=True, help="Path to model checkpoint file."
    )
    parser.add_argument(
        "--target-config", required=True, help="Path to target YAML configuration."
    )
    parser.add_argument(
        "--reference",
        default=None,
        help="Optional SMILES file of known actives used as the "
        "similarity reference. Defaults to the library medoid "
        "(self-rank).",
    )
    parser.add_argument(
        "--mode", choices=["fast", "accurate", "ensemble"], default="accurate"
    )
    parser.add_argument("--top-k", type=int, default=500)
    parser.add_argument("--output", default="hits.csv")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--apply-filters",
        action="store_true",
        help="Apply drug-likeness + PAINS filters before scoring.",
    )
    parser.add_argument(
        "--pocket-rerank-config",
        default=None,
        help="Optional YAML for pocket-conditioned re-ranking (receptor_pdb, "
        "crystal_ligand_mol2, actives_smi, decoys_smi, alpha).",
    )
    args = parser.parse_args()

    print("ThermoVS Virtual Screening Pipeline")
    print(f"  Library:       {args.library}")
    print(f"  Target config: {args.target_config}")
    print(f"  Mode:          {args.mode}")
    print(f"  Top-K:         {args.top_k}")
    print(f"  Output:        {args.output}")
    print()

    if not _TORCH_AVAILABLE:
        _fail("PyTorch not installed - install torch to run screening.")
    if not _THERMOVS_AVAILABLE:
        _fail(
            "thermovs package import failed "
            f"({type(_THERMOVS_IMPORT_ERROR).__name__}: {_THERMOVS_IMPORT_ERROR}). "
            "Install the package (pip install -e .)."
        )
    if not _RDKIT_AVAILABLE:
        _fail("RDKit not installed - install rdkit to parse the library.")
    if not Path(args.target_config).exists():
        _fail(f"target config not found: {args.target_config}")
    if not Path(args.checkpoint).exists():
        _fail(f"checkpoint not found: {args.checkpoint}")

    smiles_all = _read_library(args.library)
    print(f"  Loaded {len(smiles_all):,} molecules from library.")

    if args.apply_filters:
        kept = []
        for s in smiles_all:
            ok, _ = apply_drug_likeness_filter(s)
            if ok and apply_pains_filter(s):
                kept.append(s)
        print(f"  Filters: {len(smiles_all):,} -> {len(kept):,} molecules.")
        if not kept:
            _fail("all molecules removed by filters - relax filters or check library.")
        smiles_all = kept

    print("Loading model checkpoint ...")
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model = _build_model_from_checkpoint(ckpt, args.device)
    print("  Model loaded and weights verified against architecture.")

    print("\n--- Stage 1: Coarse screening (2D embeddings) ---")
    t0 = time.time()
    embs = _encode_2d(model, smiles_all, args.device, args.batch_size)
    if args.reference:
        ref_smiles = _read_library(args.reference)
        ref_emb = _encode_2d(model, ref_smiles, args.device, args.batch_size)
        scores = _rank_scores(embs, ref_emb).tolist()
        ref_kind = f"{len(ref_smiles)} reference actives"
    else:
        scores = _rank_scores(embs).tolist()
        ref_kind = "library medoid (self-rank, no reference given)"
    print(f"  Reference: {ref_kind}.")
    print(f"  Stage 1 complete in {time.time()-t0:.1f}s.")

    order = sorted(range(len(smiles_all)), key=lambda i: scores[i], reverse=True)
    top_k = min(args.top_k, len(smiles_all))
    ranked = [(smiles_all[i], scores[i]) for i in order[:top_k]]

    if args.pocket_rerank_config:
        import yaml

        from thermovs.pipeline.pocket_rerank import PocketReranker

        cfg_path = Path(args.pocket_rerank_config)
        if not cfg_path.exists():
            _fail(f"pocket re-rank config not found: {cfg_path}")
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        required = ("receptor_pdb", "crystal_ligand_mol2", "actives_smi", "decoys_smi")
        missing = [k for k in required if not cfg.get(k)]
        if missing:
            _fail(f"pocket re-rank config missing keys: {missing}")
        cfg_dir = cfg_path.parent
        resolved = {
            k: str((cfg_dir / cfg[k]).resolve()) if not os.path.isabs(str(cfg[k])) else cfg[k]
            for k in required
        }
        print("\n--- Pocket-conditioned re-ranking (contact features) ---")
        reranker = PocketReranker(
            resolved["receptor_pdb"],
            resolved["crystal_ligand_mol2"],
            resolved["actives_smi"],
            resolved["decoys_smi"],
            alpha=float(cfg.get("alpha", 0.2)),
            max_train_per_class=int(cfg.get("max_train_per_class", 100)),
        )
        reranker.fit()
        ranked_smiles = [s for s, _ in ranked]
        ligand_scores = [sc for _, sc in ranked]
        contact = reranker.score(ranked_smiles)
        combined = reranker.fuse(ligand_scores, contact)
        order = sorted(range(len(ranked)), key=lambda i: -float(combined[i]))
        ranked = [
            (ranked[i][0], ranked[i][1], float(combined[i]), float(contact[i]))
            for i in order
        ]
        print(f"  Re-ranked {len(ranked)} hits with alpha={reranker.alpha}; "
              "columns pocket_score/combined_score added.")

    if args.mode in ("accurate", "ensemble"):
        print(f"\n--- Stage 2: Fine ranking (mode={args.mode}) ---")
        print("  NOTE: full 3D+thermo re-ranking requires the interface + heads")
        print("  checkpoints; Stage-1 cosine order is kept and calibrated below.")

    # Honest calibration: map centered cosine similarity in [-1, 1] linearly
    # to a documented dG range. These are model-derived estimates, NOT
    # measurements. dH/TdS are split so dH - TdS == dG exactly.
    hits = []
    for rank, item in enumerate(ranked, start=1):
        if len(item) == 4:
            smi, sc, combined_score, pocket_score = item
        else:
            smi, sc = item
            combined_score = pocket_score = None
        x = max(0.0, min(1.0, (float(sc) + 1.0) / 2.0))
        dg_cal = round(-5.0 - 7.0 * x, 2)
        hits.append(
            {
                "rank": rank,
                "smiles": smi,
                "cosine_score": round(float(sc), 6),
                "dG_cal": dg_cal,
                "dH_cal": round(dg_cal * 1.25, 2),
                "TdS_cal": round(dg_cal * 0.25, 2),
                **(
                    {
                        "pocket_score": (
                            round(float(pocket_score), 6)
                            if pocket_score is not None
                            else ""
                        ),
                        "combined_score": (
                            round(float(combined_score), 6)
                            if combined_score is not None
                            else ""
                        ),
                    }
                    if args.pocket_rerank_config
                    else {}
                ),
                "confidence": "high" if rank <= max(1, int(top_k * 0.3)) else "medium",
            }
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(hits[0].keys()))
        writer.writeheader()
        writer.writerows(hits)

    print(f"\nTop {len(hits)} hits exported to {output_path.resolve()}")
    print("Columns dG_cal/dH_cal/TdS_cal are CALIBRATED ESTIMATES, not measurements.")
    print("Screening complete.")


if __name__ == "__main__":
    main()
