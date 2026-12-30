"""Regression tests for the 2026-09-17 bugfix/completion pass."""

import csv
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import pytest
import torch
import yaml


def test_default_yaml_matches_code():
    from thermovs.config import ThermoVSConfig

    cfg = ThermoVSConfig(**yaml.safe_load(open("configs/default.yaml")))
    assert cfg.thermomol.num_attn_heads == 8
    assert cfg.thermomol.atom_vocab_size == 35
    assert cfg.thermointerface.num_rbf == 32


def test_target_template_matches_schema():
    from thermovs.config import TargetConfig

    t = TargetConfig(**yaml.safe_load(open("configs/targets/template.yaml")))
    assert t.name == "my_target"


def test_bemis_murcko_scaffold():
    from thermovs.utils.chemistry import extract_scaffold

    s = extract_scaffold("c1ccccc1CC(=O)N", method="bemis_murcko")
    assert s is not None and len(s) > 0
    with pytest.raises(ValueError):
        extract_scaffold("CCO", method="nope")


def test_export_empty_hits_no_crash(tmp_path):
    from scripts.export_hits import export_csv, export_json, export_report

    export_csv([], tmp_path / "h.csv")
    export_json([], tmp_path / "h.json")
    export_report([], tmp_path / "r.txt")
    assert (tmp_path / "r.txt").exists()


def test_prepare_itc_um_vs_nm():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "prepare_itc", "scripts/prepare_itc.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert abs(mod._float("1.5") - 1.5) < 1e-9
    assert mod._float("bad") is None


def test_screening_pipeline_cosine_ranking():
    from thermovs.pipeline.screener import ScreeningPipeline

    class FakeModel(torch.nn.Module):
        def forward(self, batch, mode="encode_2d"):
            vecs = {
                "CCO": [1.0, 0.0, 0.0],
                "CCN": [0.8, 0.6, 0.0],
                "CCC": [0.0, 0.0, 1.0],
            }
            h = torch.tensor([vecs[s] for s in batch["smiles"]])
            return {"h": h}

    pipe = ScreeningPipeline(FakeModel(), device="cpu")
    ds = [{"smiles": s} for s in ["CCC", "CCN", "CCO"]]
    ranked = pipe.screen(ds, reference_smiles=["CCO"])
    assert [r["smiles"] for r in ranked] == ["CCO", "CCN", "CCC"]
    assert ranked[0]["score"] > ranked[-1]["score"]


def test_screening_pipeline_excludes_invalid_smiles():
    pytest.importorskip("rdkit")
    from thermovs.pipeline.screener import ScreeningPipeline

    class FakeModel(torch.nn.Module):
        def forward(self, batch, mode="encode_2d"):
            vecs = {"CCO": [1.0, 0.0], "CCC": [0.0, 1.0]}
            h = torch.tensor([vecs[s] for s in batch["smiles"]])
            return {"h": h}

    pipe = ScreeningPipeline(FakeModel(), device="cpu")
    ranked = pipe.screen([{"smiles": "CCO"}, {"smiles": "NOT_A_SMILES"}])
    assert [r["smiles"] for r in ranked] == ["CCO"]


def _load_run_screening():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_screening", "scripts/run_screening.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_screening_accepts_checkpoint_without_aux_head(tmp_path):
    pytest.importorskip("torch")
    mod = _load_run_screening()
    from thermovs.thermomol.model import ThermoMol

    cfg = dict(
        d_model=16,
        d_ffn=32,
        num_mpnn_layers=1,
        num_se3_layers=1,
        num_attn_heads=2,
        ffn_embed_dim=32,
        atom_vocab_size=35,
        queue_size=4,
    )
    model = ThermoMol(**cfg)
    state = {
        k: v
        for k, v in model.state_dict().items()
        if not k.startswith("coord_denoise_head.")
    }
    ckpt = {"model": state, "config": cfg}
    loaded = mod._build_model_from_checkpoint(ckpt, "cpu")
    assert isinstance(loaded, ThermoMol)


def test_run_screening_rejects_wrong_architecture(tmp_path):
    mod = _load_run_screening()
    from thermovs.thermomol.model import ThermoMol

    cfg = dict(
        d_model=16,
        d_ffn=32,
        num_mpnn_layers=1,
        num_se3_layers=1,
        num_attn_heads=2,
        ffn_embed_dim=32,
        atom_vocab_size=35,
        queue_size=4,
    )
    state = dict(ThermoMol(**cfg).state_dict())
    # Remove an encoder key: this is a genuine architecture mismatch, not an
    # optional auxiliary head, and must fail loudly.
    state.pop("dmpnn.atom_init.weight")
    with pytest.raises(SystemExit):
        mod._build_model_from_checkpoint({"model": state, "config": cfg}, "cpu")


def test_run_screening_read_library_drops_invalid(tmp_path):
    pytest.importorskip("rdkit")
    mod = _load_run_screening()
    lib = tmp_path / "lib.smi"
    lib.write_text("CCO\nNOT_A_SMILES\nc1ccccc1\n")
    assert mod._read_library(str(lib)) == ["CCO", "c1ccccc1"]


def test_api_targets_and_screening_validation():
    try:
        from fastapi.testclient import TestClient
        from webui.backend.app import create_app
    except ImportError:
        pytest.skip("FastAPI not available")
        return
    import tempfile

    os.environ["THERMOVS_DB_URL"] = f"sqlite:///{tempfile.mkdtemp()}/t.db"
    try:
        c = TestClient(create_app())
    except TypeError as e:
        pytest.skip(f"FastAPI/starlette version mismatch in env: {e}")
        return
    assert c.get("/api/v1/health").status_code == 200
    assert (
        c.post("/api/v1/targets", json={"name": "", "protein_sequence": ""}).status_code
        == 400
    )
    assert c.post("/api/v1/targets", json={"name": "X"}).status_code == 200
    assert c.post("/api/v1/targets", json={"name": "X"}).status_code == 409
    assert c.get("/api/v1/screen/12345").status_code == 404
    assert (
        c.post("/api/v1/screen/start", json={"library_path": "/nope.smi"}).status_code
        == 400
    )


def test_smoke_script_passes():
    import subprocess

    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    r = subprocess.run(
        [sys.executable, "scripts/smoke_test.py", "--device", "cpu"],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "SMOKE PASSED" in r.stdout


def test_packaging_includes_only_thermovs():
    import tomllib

    with open("pyproject.toml", "rb") as f:
        cfg = tomllib.load(f)
    inc = cfg["tool"]["setuptools"]["packages"]["find"]["include"]
    assert inc == ["thermovs*"], inc


def test_losses_no_broadcast():
    import warnings
    from thermovs.thermoheads.losses import ThermoMultiTaskLoss
    from thermovs.thermoheads.heads import ThermodynamicPredictionHeads

    m = ThermodynamicPredictionHeads(d_fused=32, n_toxicity=6)
    m.eval()
    with torch.no_grad():
        preds = m(torch.randn(4, 32))
    t = {"dG": torch.randn(4), "dH": torch.randn(4), "TdS": torch.randn(4)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loss = ThermoMultiTaskLoss()(preds, t)
    assert torch.isfinite(loss["total"])


def test_uncertainty_loss_respects_mask():
    from thermovs.thermoheads.losses import ThermoMultiTaskLoss

    B = 4
    preds = {
        "dG": torch.zeros(B, 1),
        "dH": torch.zeros(B, 1),
        "TdS": torch.zeros(B, 1),
        "selectivity": torch.zeros(B, 1),
        "toxicity_logits": torch.zeros(B, 6),
        "epistemic_var": torch.ones(B, 1),
    }
    targets = {"dG": torch.tensor([0.0, 0.0, 1e6, 1e6])}
    mask = {"dG": torch.tensor([True, True, False, False])}
    loss = ThermoMultiTaskLoss()(preds, targets, mask)
    assert torch.isfinite(loss["total"])
    # The huge masked labels must not enter the NLL.
    assert loss["uncertainty"].item() < 1.0


def test_meta_trainer_accepts_numpy_labels():
    import numpy as np
    import torch.nn as nn
    from thermovs.thermolearn.meta_trainer import MetaTrainer

    trainer = MetaTrainer(nn.Linear(8, 8), nn.Linear(8, 1), n_inner_steps=1)
    emb = torch.randn(6, 8)
    y = np.array([1, 1, 1, 0, 0, 0])
    loss = trainer.meta_train_step((emb, y), (emb, y))
    assert isinstance(loss, float) and np.isfinite(loss)


def test_tta_selects_layernorm_parameters():
    import torch.nn as nn
    from thermovs.thermolearn.tta import TestTimeAdapter

    head = nn.Sequential(nn.Linear(16, 16), nn.LayerNorm(16), nn.Linear(16, 1))
    params = TestTimeAdapter._trainable_params(head)
    assert any(p is head[1].weight for p in params)
    assert any(p is head[1].bias for p in params)


def test_run_screening_honours_d_contrastive(tmp_path):
    mod = _load_run_screening()
    from thermovs.thermomol.model import ThermoMol

    cfg = dict(
        d_model=16,
        d_ffn=32,
        d_contrastive=8,
        num_mpnn_layers=1,
        num_se3_layers=1,
        num_attn_heads=2,
        ffn_embed_dim=32,
        atom_vocab_size=35,
        queue_size=4,
    )
    model = ThermoMol(**cfg)
    loaded = mod._build_model_from_checkpoint(
        {"model": model.state_dict(), "config": cfg}, "cpu"
    )
    assert loaded.d_contrastive == 8


def test_tta_runs_and_restores_grad():
    import torch.nn as nn
    from thermovs.thermolearn.tta import TestTimeAdapter

    head = nn.Sequential(nn.Linear(16, 16), nn.LayerNorm(16), nn.Linear(16, 1))
    out = TestTimeAdapter(head, steps=2, lr=1e-4).adapt(torch.randn(8, 16))
    assert out.shape == (8, 1)
    assert all(p.requires_grad for p in head.parameters())


def test_kabsch_translation_invariant():
    import math
    from thermovs.thermoflow.entropy import compute_rmsd

    torch.manual_seed(0)
    a = torch.randn(8, 3)
    t = math.pi / 3
    R = torch.tensor(
        [
            [math.cos(t), -math.sin(t), 0.0],
            [math.sin(t), math.cos(t), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    b = a @ R.T + torch.tensor([5.0, -3.0, 2.0])
    assert compute_rmsd(a, b) < 1e-4
    assert compute_rmsd(a, a.numpy()) < 1e-4


def test_screener_real_model_ranking():
    from thermovs.thermomol.model import ThermoMol
    from thermovs.pipeline.screener import ScreeningPipeline

    m = ThermoMol(d_model=32, num_mpnn_layers=1, num_se3_layers=1)
    r = ScreeningPipeline(m, device="cpu").screen(
        [{"smiles": "CCC"}, {"smiles": "CCO"}], batch_size=2, reference_smiles=["CCO"]
    )
    assert r[0]["smiles"] == "CCO"


def test_prototypical_scores_normalized():
    from scripts.fewshot_screening import prototypical_scores

    torch.manual_seed(0)
    sup_h = torch.randn(8, 16) * 3.2e4
    sup_y = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    q_h = torch.randn(4, 16) * 3.2e4
    s = prototypical_scores(q_h, sup_h, sup_y)
    assert s.shape == (4,)
    assert bool(torch.isfinite(s).all())


def test_time_split_nonempty():
    from thermovs.data.splits import time_split
    import numpy as np

    for n in [3, 5, 7, 10]:
        tr, va, te = time_split(["CCO"] * n, np.arange(n))
        assert len(tr) + len(va) + len(te) == n
        if n >= 3:
            assert len(tr) > 0 and len(va) > 0 and len(te) > 0


def test_homology_fallback_sane():
    from thermovs.thermopocket.detector import AutoPocketDetector

    d = AutoPocketDetector(top_k=10)
    r = d._homology_transfer(
        "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
    )
    assert r is not None and 0 < len(r) <= 10
    assert d._homology_transfer("") is None
    assert d._homology_transfer("AAAAAAAAAA") is None


def test_external_baseline_detection_does_not_report_fake_success(monkeypatch):
    """A missing baseline must report 'not_installed', never 'ok'."""
    import importlib.util as ilu
    from scripts import run_baselines as rb

    real_find_spec = ilu.find_spec

    def fake_find_spec(name, *a, **kw):
        if name in ("chemprop", "GraphDTA", "EquiCPI", "unimol"):
            return None
        return real_find_spec(name, *a, **kw)

    monkeypatch.setattr(ilu, "find_spec", fake_find_spec)
    for name, cfg in rb.EXTERNAL_BASELINES.items():
        res = rb.check_external_baseline(name, cfg)
        assert res["status"] == "not_installed", (name, res)
        assert res["reason"], name

    # And a genuinely importable module is reported as available (never "ok" —
    # "available" only means the package can be imported, not that a metric is real).
    ok = rb.check_external_baseline(
        "chemprop", dict(rb.EXTERNAL_BASELINES["chemprop"], module="json")
    )
    assert ok["status"] == "available"
    assert ok["metrics"] == {}

def test_pocket_reranker_features_and_fusion():
    import numpy as np

    from thermovs.pipeline.pocket_rerank import PocketReranker, contact_features

    elems = np.array([0, 1, 0], dtype=np.int64)
    coords = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32)
    pock_elem = np.array([0, 0, 1], dtype=np.int64)
    pock_aa = np.array([0, 0, 0], dtype=np.int64)
    pock_coord = np.array([[0, 1, 0], [0, 2, 0], [0, 3, 0]], dtype=np.float32)
    feats = contact_features(elems, coords, pock_elem, pock_aa, pock_coord)
    assert feats.ndim == 1 and np.isfinite(feats).all()

    rr = PocketReranker.__new__(PocketReranker)
    rr.alpha = 0.5
    ligand = np.array([0.1, 0.2, 0.3])
    contact = np.array([0.1, 0.9, 0.2])
    combined = rr.fuse(ligand, contact)
    assert combined.shape == ligand.shape
    # The high contact score lifts item 1 above the lower-ligand item 0.
    assert combined[1] > combined[0]
    # Missing contact scores are neutral, not NaN.
    contact_nan = np.array([0.1, np.nan, 0.2])
    assert np.isfinite(rr.fuse(ligand, contact_nan)).all()


def test_run_screening_help_lists_pocket_rerank():
    import os
    import subprocess

    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    r = subprocess.run(
        [sys.executable, "scripts/run_screening.py", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert r.returncode == 0
    assert "--pocket-rerank-config" in r.stdout

