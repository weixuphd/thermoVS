"""Run full benchmark suite for ThermoVS evaluation.

Loads a real ThermoMol checkpoint, auto-detects its architecture config, and
scores benchmark actives vs decoys. Benchmark data must be prepared under
``<data-dir>/<benchmark>`` as either:

- ``actives.smi`` + ``decoys.smi`` (one SMILES per line), or
- a labeled CSV ``data.csv`` with columns ``smiles`` and ``label`` (0/1).

If the model cannot be loaded, or benchmark data is missing, the run is
reported honestly as ``failed``/``skipped`` — placeholder numbers are never
reported as real results.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import torch

    _TORCH_AVAILABLE = True
except Exception:
    _TORCH_AVAILABLE = False

BENCHMARK_CONFIGS = {
    "lit_pcba": {
        "n_targets": 15,
        "description": "LIT-PCBA: 15 targets with experimentally validated actives and property-matched decoys",
    },
    "dude": {
        "n_targets": 102,
        "description": "DUD-E: 102 diverse targets with decoy sets",
    },
    "dekois": {
        "n_targets": 81,
        "description": "DEKOIS 2.0: 81 high-quality benchmark targets",
    },
    "fsmol": {
        "n_targets": 20,
        "description": "FS-MOL: Few-shot molecular property prediction",
    },
    "moleculeace": {
        "n_targets": 30,
        "description": "MoleculeACE: Activity cliff benchmarks",
    },
    "muv": {
        "n_targets": 17,
        "description": "MUV: Maximum Unbiased Validation — 17 targets",
    },
    "itc": {
        "n_targets": 1,
        "description": "ITC: Isothermal titration calorimetry validation",
    },
}


def auto_detect_config_from_checkpoint(ckpt_path: str, device: str = "cpu") -> dict:
    """Detect model architecture config from a checkpoint state dict."""
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model", ckpt.get("model_state_dict", ckpt))

    # Seed with config stored in the checkpoint itself, then fill gaps from shapes
    config: dict = {}
    if isinstance(ckpt, dict) and isinstance(ckpt.get("config"), dict):
        config.update(ckpt["config"])

    # Contrastive-queue buffers are shape-sensitive; infer their length.
    for key in ("queue_2d", "queue_3d"):
        if key in state and hasattr(state[key], "shape") and len(state[key].shape) == 2:
            config.setdefault("queue_size", int(state[key].shape[0]))
            config.setdefault("d_contrastive", int(state[key].shape[1]))
            break
    for key in ["atom_pred_head.weight", "se3_transformer.atom_type_embed.weight"]:
        if key in state:
            config["atom_vocab_size"] = state[key].shape[0]
            break
    else:
        config["atom_vocab_size"] = 35

    for key in ["se3_transformer.layers.0.self_attn.pair_bias.0.weight"]:
        if key in state:
            config["num_attn_heads"] = state[key].shape[0]
            break
    else:
        config["num_attn_heads"] = 8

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

    mpnn_max = -1
    for key in state:
        if "dmpnn." in key:
            for part in key.split("."):
                if part.isdigit():
                    mpnn_max = max(mpnn_max, int(part))
    if mpnn_max >= 0:
        config["num_mpnn_layers"] = mpnn_max + 1

    return config


def load_model(checkpoint_path: str, device: str = "cuda") -> torch.nn.Module:
    """Load a ThermoMol model from a checkpoint, auto-detecting its config.

    Raises:
        ImportError: if torch or thermovs is unavailable.
        FileNotFoundError: if the checkpoint does not exist.
    """
    if not _TORCH_AVAILABLE:
        raise ImportError("PyTorch is not available. Install with: pip install torch")
    try:
        from thermovs.thermomol.model import ThermoMol
    except Exception as exc:
        raise ImportError(
            f"ThermoVS is not installed. Install it with: pip install -e . ({exc})"
        )

    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    config = auto_detect_config_from_checkpoint(checkpoint_path, device="cpu")
    defaults = dict(
        d_model=512,
        d_ffn=1024,
        d_contrastive=256,
        num_mpnn_layers=5,
        num_se3_layers=12,
        num_attn_heads=8,
        ffn_embed_dim=2048,
        dropout=0.1,
        atom_vocab_size=35,
        queue_size=65536,
        momentum=0.999,
    )
    defaults.update({k: v for k, v in config.items() if k in defaults})
    model = ThermoMol(**defaults)

    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    # Drop entries whose shapes disagree with the detected config so that a
    # partially-detected architecture still loads (strict=False ignores
    # missing/unexpected keys but not shape mismatches).
    own = model.state_dict()
    mismatched = [
        k
        for k, v in state_dict.items()
        if k in own and hasattr(v, "shape") and v.shape != own[k].shape
    ]
    for k in mismatched:
        state_dict.pop(k)
    model.load_state_dict(state_dict, strict=False)
    if mismatched:
        logger.warning(
            "Skipped %d checkpoint tensors with shape mismatch: %s",
            len(mismatched),
            ", ".join(mismatched[:5]),
        )
    model.to(device)
    model.eval()
    return model


def find_benchmark_data(benchmark_name: str, data_dir: Path) -> dict | None:
    """Locate actives/decoys or a labeled CSV for a benchmark."""
    bdir = data_dir / benchmark_name
    if not bdir.exists():
        return None

    actives = bdir / "actives.smi"
    decoys = bdir / "decoys.smi"
    if actives.exists() and decoys.exists():
        return {"kind": "smiles", "actives": actives, "decoys": decoys}

    csv_path = bdir / "data.csv"
    if csv_path.exists():
        return {"kind": "csv", "csv": csv_path}

    # Sub-directories per target
    actives_sub = bdir / "actives"
    decoys_sub = bdir / "decoys"
    if actives_sub.is_dir() and decoys_sub.is_dir():
        a_files = sorted(actives_sub.glob("*.smi"))
        d_files = sorted(decoys_sub.glob("*.smi"))
        if a_files and d_files:
            return {"kind": "per_target", "actives": a_files, "decoys": d_files}

    return None


def _read_smiles(path: Path) -> list[str]:
    smiles = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                smiles.append(line.split()[0])
    return smiles


def _embed(model, smiles_list, device: str, mode: str) -> torch.Tensor:
    """Encode a list of SMILES into a (N, d) tensor with the model.

    Uses a multi-worker DataLoader so RDKit featurization runs in parallel.
    """
    from torch.utils.data import DataLoader
    from thermovs.data.dataset import MoleculeDataset
    from thermovs.data.collate import molecule_collate

    if not smiles_list:
        return torch.zeros(0, 256, device=device)

    tmp = Path(f"/tmp/thermovs_eval_{mode}_{abs(hash(tuple(smiles_list)) % 10**8)}.smi")
    tmp.write_text("\n".join(smiles_list))
    ds = MoleculeDataset(
        str(tmp), generate_conformers=(mode == "encode_fused"), num_conformers=3
    )
    tmp.unlink(missing_ok=True)

    loader = DataLoader(
        ds,
        batch_size=64,
        num_workers=8,
        pin_memory=True,
        collate_fn=molecule_collate,
    )
    reprs = []
    with torch.no_grad():
        for batch in loader:
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            out = model(batch, mode=mode)
            reprs.append(out["h"])
    return torch.cat(reprs, dim=0)


def _model_similarity(emb_a: torch.Tensor, emb_d: torch.Tensor) -> np.ndarray:
    """Score actives+decoys by max cosine similarity to actives (LOO for actives)."""
    all_emb = torch.cat([emb_a, emb_d], dim=0)
    normed = all_emb / all_emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    q = normed[: emb_a.shape[0]]
    sims = normed @ q.T  # (N, A)
    for i in range(emb_a.shape[0]):
        sims[i, i] = -1.0  # exclude self-match
    return sims.max(dim=-1).values.cpu().numpy()


def _ecfp4(smiles_list, nbits: int = 2048):
    """Morgan ECFP4 fingerprints; returns (list_of_bitvectors, valid_smiles_indices).

    Uses the modern MorganGenerator API (no deprecation-warning spam on large runs).
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    gen = AllChem.GetMorganGenerator(radius=2, fpSize=nbits)
    fps, valid_idx = [], []
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            fps.append(gen.GetFingerprint(m))
            valid_idx.append(i)
    return fps, valid_idx


def _fps_to_numpy(fps) -> np.ndarray:
    nbits = fps[0].GetNumBits() if fps else 2048
    X = np.zeros((len(fps), nbits), dtype=np.float32)
    for i, fp in enumerate(fps):
        X[i] = np.frombuffer(fp.ToBitString().encode(), "u1") - ord("0")
    return X


def _ecfp4_sim_scores(fps_a, fps_d) -> np.ndarray:
    from rdkit.DataStructs import BulkTanimotoSimilarity

    n_a = len(fps_a)
    sims = np.zeros(n_a + len(fps_d))
    for i, fp in enumerate(fps_a):
        others = fps_a[:i] + fps_a[i + 1 :]
        sims[i] = max(BulkTanimotoSimilarity(fp, others)) if others else 0.0
    for j, fp in enumerate(fps_d):
        sims[n_a + j] = max(BulkTanimotoSimilarity(fp, fps_a))
    return sims


def _lr_cv_predict(X, y, folds: int = 5, seed: int = 42) -> np.ndarray:
    """Stratified K-fold CV predictions from a logistic-regression readout."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    if len(np.unique(y)) < 2 or len(X) < folds:
        return np.full(len(y), 0.5)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    preds = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(
            max_iter=200, C=1.0, class_weight="balanced", solver="liblinear"
        )
        clf.fit(X[tr], y[tr])
        preds[te] = clf.predict_proba(X[te])[:, 1]
    return preds


def _lr_predict_tr_te(X, y, tr_idx, te_idx) -> np.ndarray:
    """Train LR on train indices, return predictions on test indices."""
    from sklearn.linear_model import LogisticRegression

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    tr_idx, te_idx = np.asarray(tr_idx), np.asarray(te_idx)
    if len(np.unique(y[tr_idx])) < 2:
        return np.full(len(te_idx), 0.5)
    clf = LogisticRegression(
        max_iter=200, C=1.0, class_weight="balanced", solver="liblinear"
    )
    clf.fit(X[tr_idx], y[tr_idx])
    return clf.predict_proba(X[te_idx])[:, 1]


def _bootstrap_mean(arr, n_boot: int = 2000, seed: int = 42):
    """Bootstrap 95% CI of the mean of per-target values."""
    rng = np.random.default_rng(seed)
    a = np.asarray(arr, dtype=float)
    if len(a) == 0:
        return 0.0, 0.0, 0.0
    means = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(n_boot)]
    return (
        float(a.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def _valid_only(smiles_list) -> list:
    from rdkit import Chem

    return [s for s in smiles_list if Chem.MolFromSmiles(s) is not None]


def _finetune_target(
    model,
    base_state,
    actives_tr,
    decoys_tr,
    actives_te,
    decoys_te,
    device,
    mode,
    epochs: int = 3,
    lr: float = 2e-5,
):
    """Fine-tune the whole model + binary head on one target's train split.

    Returns test (y, scores) on the held-out split.
    """
    from torch.utils.data import DataLoader
    from thermovs.data.dataset import MoleculeDataset
    from thermovs.data.collate import molecule_collate
    import torch.nn as nn
    import torch.nn.functional as F

    if not actives_tr or not decoys_tr or not actives_te or not decoys_te:
        return None, None

    train_pairs = [(s, 1.0) for s in actives_tr] + [(s, 0.0) for s in decoys_tr]
    test_smiles = actives_te + decoys_te
    y_test = np.concatenate([np.ones(len(actives_te)), np.zeros(len(decoys_te))])

    model.load_state_dict(base_state, strict=False)
    head = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(model.d_model, model.d_model // 4),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(model.d_model // 4, 1),
    ).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad] + list(
        head.parameters()
    )
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-3)

    tmp = Path(f"/tmp/thermovs_ft_{abs(hash(tuple(train_pairs)) % 10**8)}.smi")
    tmp.write_text("\n".join(f"{s} {l}" for s, l in train_pairs))
    ds = MoleculeDataset(
        str(tmp),
        label_cols=[1],
        generate_conformers=(mode == "encode_fused"),
        num_conformers=3,
    )
    tmp.unlink(missing_ok=True)
    loader = DataLoader(
        ds, batch_size=32, num_workers=4, shuffle=True, collate_fn=molecule_collate
    )

    model.train()
    head.train()
    for _ in range(epochs):
        for batch in loader:
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            batch["atom_features"] = batch.get(
                "atom_features_flat", batch["atom_features"]
            )
            batch["batch_idx"] = batch.get("batch_idx_flat", batch.get("batch_idx"))
            if "labels" not in batch or batch["edge_index"].numel() == 0:
                continue
            h_atom, h_mol = model.dmpnn(
                batch["atom_features"],
                batch["edge_attr"],
                batch["edge_index"],
                batch["batch_idx"],
            )
            h_mol = model.dmpnn_ffn(h_mol)
            logits = head(h_mol).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(
                logits, batch["labels"].squeeze(-1)
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

    model.eval()
    head.eval()
    emb = _embed(model, test_smiles, device, mode)
    if emb.shape[0] != len(y_test):
        return None, None
    with torch.no_grad():
        scores = head(emb).squeeze(-1).cpu().numpy()
    return y_test, scores


def _split_target(actives, decoys, seed: int = 42):
    """Stratified 50/50 split of (already-valid) actives and decoys."""
    rng = np.random.default_rng(seed)
    a_p = rng.permutation(len(actives))
    d_p = rng.permutation(len(decoys))
    a_tr, a_te = a_p[: len(a_p) // 2], a_p[len(a_p) // 2 :]
    d_tr, d_te = d_p[: len(d_p) // 2], d_p[len(d_p) // 2 :]
    return (list(a_tr), list(a_te), list(d_tr), list(d_te))


def run_real_screening(
    model,
    data: dict,
    device: str,
    mode: str,
    n_targets: int,
    method: str = "all",
    folds: int = 5,
    seed: int = 42,
    finetune_epochs: int = 3,
    force_split: bool = False,
) -> dict:
    """Run screening methods against a benchmark and aggregate per-target metrics.

    Methods:
      similarity_model    max-cosine-sim to actives (leave-one-out) on model embeddings
      supervised_model    logistic-regression readout (K-fold CV) on model embeddings
      similarity_ecfp4    max-Tanimoto to actives (leave-one-out) on ECFP4
      supervised_ecfp4    logistic-regression readout (K-fold CV) on ECFP4
      random              random baseline
    """
    from thermovs.pipeline.evaluator import compute_metrics

    start = time.time()
    all_methods = [
        "similarity_model",
        "supervised_model",
        "similarity_ecfp4",
        "supervised_ecfp4",
        "supervised_fused_ecfp4",
        "finetune_model",
        "random",
    ]
    if method == "all":
        methods = all_methods
    else:
        methods = [m.strip() for m in method.split(",") if m.strip()]
        unknown = [m for m in methods if m not in all_methods]
        if unknown:
            raise ValueError(f"Unknown method(s): {unknown}")

    per_target = {m: [] for m in methods}

    MAX_DECOYS = 2000

    if data["kind"] in ("smiles", "per_target"):
        if data["kind"] == "smiles":
            actives_files, decoys_files = [data["actives"]], [data["decoys"]]
        else:
            actives_files, decoys_files = data["actives"], data["decoys"]
        n_total = min(len(actives_files), len(decoys_files))

        need_ft = "finetune_model" in methods
        base_state = copy.deepcopy(model.state_dict()) if need_ft else None

        for ti, (af, df) in enumerate(
            zip(actives_files[:n_targets], decoys_files[:n_targets])
        ):
            actives, decoys = _read_smiles(af), _read_smiles(df)
            # Subsample decoys so every method sees the same balanced-size set
            if len(decoys) > MAX_DECOYS:
                rng = np.random.default_rng(seed + ti)
                idx = rng.choice(len(decoys), MAX_DECOYS, replace=False)
                decoys = [decoys[i] for i in sorted(idx)]
            fps_a, valid_a = _ecfp4(actives)
            fps_d, valid_d = _ecfp4(decoys)
            actives_v = [actives[i] for i in valid_a]
            decoys_v = [decoys[i] for i in valid_d]
            if not actives_v or not decoys_v:
                print(
                    f"  [{ti+1}/{n_total}] {af.stem}: skipped (no valid molecules)",
                    flush=True,
                )
                continue
            y = np.concatenate([np.ones(len(actives_v)), np.zeros(len(decoys_v))])

            # When fine-tuning is requested, all supervised methods share the
            # SAME stratified 50/50 split so the comparison is apples-to-apples.
            single_split = ("finetune_model" in methods) or force_split
            tr_idx = te_idx = None
            if single_split:
                a_tr, a_te, d_tr, d_te = _split_target(actives_v, decoys_v, seed)
                if len(a_te) == 0 or len(d_te) == 0:
                    print(
                        f"  [{ti+1}/{n_total}] {af.stem}: skipped (split empty)",
                        flush=True,
                    )
                    continue
                n_a_v = len(actives_v)
                tr_idx = sorted(list(a_tr) + [n_a_v + i for i in d_tr])
                te_idx = sorted(list(a_te) + [n_a_v + i for i in d_te])
                y_test = y[te_idx]

            emb_a = emb_d = None
            if (
                "similarity_model" in methods
                or "supervised_model" in methods
                or "supervised_fused_ecfp4" in methods
                or "finetune_model" in methods
            ):
                emb_a = _embed(model, actives_v, device, mode)
                emb_d = _embed(model, decoys_v, device, mode)
                if emb_a.shape[0] == 0 or emb_d.shape[0] == 0:
                    continue

            if "similarity_model" in methods:
                scores = _model_similarity(emb_a, emb_d)
                if single_split:
                    scores = scores[te_idx]
                    per_target["similarity_model"].append(
                        compute_metrics(torch.tensor(y_test), torch.tensor(scores))
                    )
                else:
                    per_target["similarity_model"].append(
                        compute_metrics(torch.tensor(y), torch.tensor(scores))
                    )
            if "supervised_model" in methods:
                X = torch.cat([emb_a, emb_d], dim=0).cpu().numpy()
                if single_split:
                    preds = _lr_predict_tr_te(X, y, tr_idx, te_idx)
                    per_target["supervised_model"].append(
                        compute_metrics(torch.tensor(y_test), torch.tensor(preds))
                    )
                else:
                    preds = _lr_cv_predict(X, y, folds, seed)
                    per_target["supervised_model"].append(
                        compute_metrics(torch.tensor(y), torch.tensor(preds))
                    )
            if "similarity_ecfp4" in methods:
                scores = _ecfp4_sim_scores(fps_a, fps_d)
                if single_split:
                    scores = scores[te_idx]
                    per_target["similarity_ecfp4"].append(
                        compute_metrics(torch.tensor(y_test), torch.tensor(scores))
                    )
                else:
                    per_target["similarity_ecfp4"].append(
                        compute_metrics(torch.tensor(y), torch.tensor(scores))
                    )
            if "supervised_ecfp4" in methods:
                Xe = _fps_to_numpy(fps_a + fps_d)
                if single_split:
                    preds = _lr_predict_tr_te(Xe, y, tr_idx, te_idx)
                    per_target["supervised_ecfp4"].append(
                        compute_metrics(torch.tensor(y_test), torch.tensor(preds))
                    )
                else:
                    preds = _lr_cv_predict(Xe, y, folds, seed)
                    per_target["supervised_ecfp4"].append(
                        compute_metrics(torch.tensor(y), torch.tensor(preds))
                    )
            if "supervised_fused_ecfp4" in methods:
                X = torch.cat([emb_a, emb_d], dim=0).cpu().numpy()
                Xe = _fps_to_numpy(fps_a + fps_d)
                Xf = np.concatenate([X, Xe], axis=1)
                if single_split:
                    preds = _lr_predict_tr_te(Xf, y, tr_idx, te_idx)
                    per_target["supervised_fused_ecfp4"].append(
                        compute_metrics(torch.tensor(y_test), torch.tensor(preds))
                    )
                else:
                    preds = _lr_cv_predict(Xf, y, folds, seed)
                    per_target["supervised_fused_ecfp4"].append(
                        compute_metrics(torch.tensor(y), torch.tensor(preds))
                    )
            if "finetune_model" in methods:
                n_a_v = len(actives_v)
                y_ft, s_ft = _finetune_target(
                    model,
                    base_state,
                    [actives_v[i] for i in a_tr],
                    [decoys_v[i] for i in d_tr],
                    [actives_v[i] for i in a_te],
                    [decoys_v[i] for i in d_te],
                    device,
                    mode,
                    epochs=finetune_epochs,
                )
                if y_ft is not None:
                    per_target["finetune_model"].append(
                        compute_metrics(torch.tensor(y_ft), torch.tensor(s_ft))
                    )
            if "random" in methods:
                rng = np.random.default_rng(seed + ti)
                if single_split:
                    per_target["random"].append(
                        compute_metrics(
                            torch.tensor(y_test), torch.tensor(rng.random(len(y_test)))
                        )
                    )
                else:
                    per_target["random"].append(
                        compute_metrics(
                            torch.tensor(y), torch.tensor(rng.random(len(y)))
                        )
                    )

            row = "  ".join(
                f"{m}={mt[-1]['AUROC']:.3f}" for m, mt in per_target.items() if mt
            )
            print(
                f"  [{ti+1}/{n_total}] {af.stem}: {len(actives_v)} act / {len(decoys_v)} dec | {row}",
                flush=True,
            )

    else:  # csv
        rows = list(csv.DictReader(open(data["csv"])))
        rows = [r for r in rows if r.get("smiles")]
        if not rows:
            return {"error": "empty CSV"}
        labels = np.array([float(r.get("label", 0)) for r in rows])
        smiles = [r["smiles"] for r in rows]
        fps, valid = _ecfp4(smiles)
        smiles_v = [smiles[i] for i in valid]
        labels_v = labels[valid]
        if not smiles_v or len(np.unique(labels_v)) < 2:
            return {"error": "no valid molecules / single class in CSV"}

        if (
            "similarity_model" in methods
            or "supervised_model" in methods
            or "supervised_fused_ecfp4" in methods
        ):
            emb = _embed(model, smiles_v, device, mode)
        if "similarity_model" in methods:
            # query = positive-class molecules
            pos = emb[labels_v == 1]
            scores = _model_similarity(pos, emb[labels_v == 0])
            y_all = np.concatenate(
                [np.ones(pos.shape[0]), np.zeros((labels_v == 0).sum())]
            )
            per_target["similarity_model"].append(
                compute_metrics(torch.tensor(y_all), torch.tensor(scores))
            )
        if "supervised_model" in methods:
            preds = _lr_cv_predict(emb.cpu().numpy(), labels_v, folds, seed)
            per_target["supervised_model"].append(
                compute_metrics(torch.tensor(labels_v), torch.tensor(preds))
            )
        if "similarity_ecfp4" in methods:
            # fps is already valid-only, aligned with labels_v
            pos_mask = labels_v == 1
            fps_pos = [fp for fp, pm in zip(fps, pos_mask) if pm]
            fps_neg = [fp for fp, pm in zip(fps, pos_mask) if not pm]
            scores = _ecfp4_sim_scores(fps_pos, fps_neg)
            y_all = np.concatenate([np.ones(len(fps_pos)), np.zeros(len(fps_neg))])
            per_target["similarity_ecfp4"].append(
                compute_metrics(torch.tensor(y_all), torch.tensor(scores))
            )
        if "supervised_ecfp4" in methods:
            Xe = _fps_to_numpy(fps)
            preds = _lr_cv_predict(Xe, labels_v, folds, seed)
            per_target["supervised_ecfp4"].append(
                compute_metrics(torch.tensor(labels_v), torch.tensor(preds))
            )
        if "supervised_fused_ecfp4" in methods:
            Xe = _fps_to_numpy(fps)
            Xf = np.concatenate([emb.cpu().numpy(), Xe], axis=1)
            preds = _lr_cv_predict(Xf, labels_v, folds, seed)
            per_target["supervised_fused_ecfp4"].append(
                compute_metrics(torch.tensor(labels_v), torch.tensor(preds))
            )
        if "random" in methods:
            rng = np.random.default_rng(seed)
            per_target["random"].append(
                compute_metrics(
                    torch.tensor(labels_v), torch.tensor(rng.random(len(labels_v)))
                )
            )

    results = {}
    for m, metrics in per_target.items():
        if not metrics:
            continue
        au = [mm["AUROC"] for mm in metrics]
        ef = [mm["EF_1%"] for mm in metrics]
        bd = [mm["BEDROC"] for mm in metrics]
        au_m, au_lo, au_hi = _bootstrap_mean(au, seed=seed)
        ef_m, ef_lo, ef_hi = _bootstrap_mean(ef, seed=seed)
        bd_m, bd_lo, bd_hi = _bootstrap_mean(bd, seed=seed)
        results[m] = {
            "AUROC_mean": round(au_m, 4),
            "AUROC_95CI": [round(au_lo, 4), round(au_hi, 4)],
            "EF_1%_mean": round(ef_m, 2),
            "EF_1%_95CI": [round(ef_lo, 2), round(ef_hi, 2)],
            "BEDROC_mean": round(bd_m, 4),
            "BEDROC_95CI": [round(bd_lo, 4), round(bd_hi, 4)],
            "n_targets_evaluated": len(metrics),
        }
    if not results:
        return {"error": "no evaluable actives/decoys found"}
    # Per-target metrics are the raw evidence behind the means; keep them so
    # figures/downstream analyses do not have to rerun the benchmark.
    results["per_target"] = per_target
    results["elapsed_sec"] = round(time.time() - start, 1)
    return results


def main():
    parser = argparse.ArgumentParser(
        description="ThermoVS Benchmark Suite — evaluate a model across standard benchmarks."
    )
    parser.add_argument(
        "--benchmark",
        help="Benchmark(s) to run: one of the built-ins or any prepared data dir name (default: all).",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to model checkpoint file.",
    )
    parser.add_argument(
        "--output",
        default="results/benchmark_results.json",
        help="Where to save the aggregated JSON results.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device to run inference on (default: cuda).",
    )
    parser.add_argument(
        "--data-dir",
        default="data/benchmarks",
        help="Root directory for benchmark datasets.",
    )
    parser.add_argument(
        "--mode",
        choices=["encode_2d", "encode_3d", "encode_fused"],
        default="encode_2d",
        help="Encoding mode used for screening (default: encode_2d).",
    )
    parser.add_argument(
        "--method",
        default="all",
        help="Screening method(s), comma-separated: similarity_model, supervised_model, "
        "similarity_ecfp4, supervised_ecfp4, supervised_fused_ecfp4, finetune_model, random "
        "(default: all).",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="K-fold CV for the supervised readout (default: 5).",
    )
    parser.add_argument(
        "--split",
        choices=["cv", "single"],
        default="cv",
        help="'single' uses one stratified 50/50 split for all methods (matches fine-tuning); default cv.",
    )
    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=3,
        help="Epochs for per-target model fine-tuning (default: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for CV splits and bootstraps (default: 42).",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    # --- Load model -----------------------------------------------------------
    print("Loading model checkpoint …")
    model = None
    model_available = False
    if _TORCH_AVAILABLE:
        try:
            model = load_model(args.checkpoint, args.device)
            model_available = True
            print(f"  Model loaded successfully on {args.device}.")
        except (FileNotFoundError, ImportError) as exc:
            print(f"  WARNING: Could not load model — {exc}")
        except Exception as exc:
            print(f"  ERROR: unexpected failure while loading model — {exc}")
    else:
        print("  WARNING: PyTorch not available — cannot load model.")

    # --- Select benchmarks ----------------------------------------------------
    if args.benchmark is None or args.benchmark == "all":
        benchmarks = BENCHMARK_CONFIGS
    elif args.benchmark in BENCHMARK_CONFIGS:
        benchmarks = {args.benchmark: BENCHMARK_CONFIGS[args.benchmark]}
    elif (data_dir / args.benchmark).is_dir():
        # Custom benchmark dir (actives/decoys per target or a data.csv)
        benchmarks = {
            args.benchmark: {"n_targets": 10**6, "description": "custom benchmark"}
        }
    else:
        sys.exit(
            f"Unknown benchmark '{args.benchmark}' and no data dir {data_dir / args.benchmark}"
        )

    all_results = {}
    for name, cfg in benchmarks.items():
        header = f"  {name}: {cfg['description']}"
        print(f"\n{'='*60}")
        print(header)
        print("=" * 60)

        data = find_benchmark_data(name, data_dir) if model_available else None

        if not model_available:
            status, metrics, extra = (
                "failed",
                {"error": "model could not be loaded"},
                None,
            )
        elif data is None:
            status, metrics, extra = (
                "skipped",
                {"reason": f"benchmark data not found under {data_dir / name}"},
                None,
            )
        else:
            metrics = run_real_screening(
                model,
                data,
                args.device,
                args.mode,
                cfg["n_targets"],
                method=args.method,
                folds=args.folds,
                seed=args.seed,
                finetune_epochs=args.finetune_epochs,
                force_split=(args.split == "single"),
            )
            if "error" in metrics:
                status = "failed"
            else:
                status = "completed"
            extra = data["kind"]

        results = {
            "name": name,
            "description": cfg["description"],
            "n_targets": cfg["n_targets"],
            "status": status,
            "metrics": metrics,
            "data_format": extra,
        }
        all_results[name] = results

        if status == "completed":
            mtable = metrics.get("methods", metrics)
            print(f"\n  {'Method':<20}{'AUROC':>10}{'EF1%':>8}{'BEDROC':>10}{'n':>5}")
            print(f"  {'-'*53}")
            for mname in [
                "similarity_model",
                "supervised_model",
                "supervised_fused_ecfp4",
                "finetune_model",
                "similarity_ecfp4",
                "supervised_ecfp4",
                "random",
            ]:
                m = mtable.get(mname)
                if m is None:
                    continue
                ci = m.get("AUROC_95CI", [0, 0])
                print(
                    f"  {mname:<20}{m['AUROC_mean']:>8.3f} [{ci[0]:.3f},{ci[1]:.3f}]"
                    f"{m['EF_1%_mean']:>8.2f}{m['BEDROC_mean']:>10.3f}{m['n_targets_evaluated']:>5}"
                )
            print(f"  ({metrics.get('elapsed_sec', '?')}s)")
        elif status == "skipped":
            print(f"  SKIPPED: {metrics.get('reason', '')}")
        else:
            print(f"  FAILED: {metrics.get('error', 'unknown error')}")

    # --- Save aggregated results ----------------------------------------------
    # Add provenance at the top level (not inside all_results, which the
    # summary loop below iterates as benchmarks).
    payload = dict(all_results)
    payload["measured"] = True
    payload["run_at"] = datetime.now().isoformat(timespec="seconds")
    payload["provenance"] = (
        "Measured by scripts/evaluate.py from the data passed at run time; "
        "per-target means with bootstrap 95% confidence intervals."
    )
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nAggregated results saved to {output_path.resolve()}")

    # --- Summary table --------------------------------------------------------
    print(
        f"\n{'Benchmark':<18} {'Status':<10} {'sim-AUROC':>10} {'sup-AUROC':>10} {'ecfp4-AUROC':>12}"
    )
    print("-" * 66)
    for name, res in all_results.items():
        m = res.get("metrics", {})
        if res["status"] == "completed":
            sim = m.get("similarity_model", {}).get("AUROC_mean")
            sup = m.get("supervised_model", {}).get("AUROC_mean")
            ecp = m.get("supervised_ecfp4", {}).get("AUROC_mean")
            print(
                f"{name:<18} {res['status']:<10} "
                f"{sim if sim is not None else 0:>10.3f} "
                f"{sup if sup is not None else 0:>10.3f} "
                f"{ecp if ecp is not None else 0:>12.3f}"
            )
        else:
            print(f"{name:<18} {res['status']:<10} {'--':>10} {'--':>10} {'--':>12}")

    sys.exit(
        0
        if all(r["status"] in ("completed", "skipped") for r in all_results.values())
        else 1
    )


if __name__ == "__main__":
    main()