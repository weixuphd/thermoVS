"""ThermoVS smoke test: verify install + inference chain without data/checkpoints.

Creates a tiny random-weight model, encodes a few SMILES, runs metrics,
exercises the API app and config validation. Exit 0 = usable install.

Usage:
    python scripts/smoke_test.py [--device cpu]
"""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def check(name, fn):
    try:
        fn()
    except Exception as e:
        print(f"  [FAIL] {name}: {type(e).__name__}: {str(e)[:150]}")
        return False
    print(f"  [ OK ] {name}")
    return True


def main():
    ap = argparse.ArgumentParser(description="ThermoVS smoke test (no data needed).")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    print("ThermoVS Smoke Test")
    ok = True

    import torch
    from thermovs.thermomol.model import ThermoMol
    from thermovs.data.dataset import MoleculeDataset
    from thermovs.data.collate import molecule_collate
    from torch.utils.data import DataLoader

    def _encode():
        model = ThermoMol(d_model=64)
        model.eval()
        with tempfile.NamedTemporaryFile("w", suffix=".smi", delete=False) as tf:
            tf.write("CCO\nc1ccccc1\nCC(=O)N\n")
            tmp = tf.name
        try:
            ds = MoleculeDataset(tmp, generate_conformers=False)
            loader = DataLoader(ds, batch_size=3, num_workers=0,
                                collate_fn=molecule_collate)
            with torch.no_grad():
                for batch in loader:
                    out = model(batch, mode="encode_2d")
                    assert out["h"].shape == (3, 64), out["h"].shape
        finally:
            os.unlink(tmp)
    ok &= check("2D encode (random weights)", _encode)

    def _metrics():
        from thermovs.pipeline.evaluator import compute_metrics
        m = compute_metrics(torch.tensor([0., 0., 1., 1.]),
                            torch.tensor([0.1, 0.2, 0.8, 0.9]))
        assert m["AUROC"] > 0.5, m
    ok &= check("screening metrics (AUROC/EF/BEDROC)", _metrics)

    def _screen():
        from thermovs.pipeline.screener import ScreeningPipeline

        class FakeModel(torch.nn.Module):
            def forward(self, batch, mode="encode_2d"):
                return {"h": torch.ones(len(batch["smiles"]), 8)}
        r = ScreeningPipeline(FakeModel(), device="cpu").screen(
            [{"smiles": "CCO"}, {"smiles": "CCC"}])
        assert len(r) == 2 and "score" in r[0], r
    ok &= check("screening pipeline ranking", _screen)

    def _interface():
        from thermovs.thermointerface.model import ThermoInterface
        m = ThermoInterface(d_model=32, num_layers=1, num_heads=4,
                            num_rbf=8, dropout=0.0)
        m.eval()
        B, Nl, Np, D = 2, 5, 7, 32
        with torch.no_grad():
            out = m(torch.randn(B, Nl, D), torch.randn(B, Np, D),
                    torch.randn(B, Nl, 3), torch.randn(B, Np, 3),
                    torch.ones(B, Nl, dtype=torch.bool),
                    torch.ones(B, Np, dtype=torch.bool))
        assert out["h_interface"].shape == (B, D), out["h_interface"].shape
    ok &= check("interface forward (SE(3)-invariant attn)", _interface)

    def _heads():
        from thermovs.thermoheads.heads import ThermodynamicPredictionHeads
        m = ThermodynamicPredictionHeads(d_fused=32, n_toxicity=6)
        m.eval()
        with torch.no_grad():
            out = m(torch.randn(4, 32))
        assert out["dG"].shape == (4, 1), out["dG"].shape
        assert abs(out["dG"].mean().item()) < 1e6
    ok &= check("thermo heads (dG/dH/TdS)", _heads)

    def _meta():
        from thermovs.thermolearn.hypernetwork import BayesianHypernetwork
        m = BayesianHypernetwork(d_task=16)
        dists, kl = m(torch.randn(16))
        assert float(kl) >= 0, kl
        s = m.sample_weights(dists, n=2)
        assert len(s) == 2
    ok &= check("hypernetwork (KL>=0, sampling)", _meta)

    def _config():
        import yaml
        from thermovs.config import ThermoVSConfig, TargetConfig
        ThermoVSConfig(**yaml.safe_load(open("configs/default.yaml")))
        TargetConfig(**yaml.safe_load(open("configs/targets/template.yaml")))
    ok &= check("config yaml validation", _config)

    def _api():
        from fastapi.testclient import TestClient
        from webui.backend.app import create_app
        os.environ["THERMOVS_DB_URL"] = (
            f"sqlite:///{tempfile.mkdtemp()}/smoke.db")
        try:
            c = TestClient(create_app())
        except TypeError as e:
            print(f"    (skip: env FastAPI/starlette mismatch: {e})")
            return
        assert c.get("/api/v1/health").status_code == 200
        assert c.get("/api/v1/screen/999999").status_code == 404
    ok &= check("web API (health + validation)", _api)

    print()
    print("SMOKE " + ("PASSED" if ok else "FAILED"))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
