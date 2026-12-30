"""API endpoint tests."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import pytest


def test_health_endpoint():
    try:
        from fastapi.testclient import TestClient
        from webui.backend.app import create_app
        client = TestClient(create_app())
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
    except ImportError:
        pytest.skip("FastAPI not available")


def _make_bundle(path, d_in=96, d_proj=256, seed=0):
    """Save a {'proj','heads'} bundle exactly as scripts/train_heads.py does."""
    torch = pytest.importorskip("torch")
    from torch import nn
    from thermovs.thermoheads.heads import ThermodynamicPredictionHeads

    torch.manual_seed(seed)
    proj = nn.Sequential(nn.Linear(d_in, d_proj), nn.GELU(), nn.LayerNorm(d_proj))
    heads = ThermodynamicPredictionHeads(d_fused=d_proj)
    torch.save(
        {"proj": proj.state_dict(), "heads": heads.state_dict()}, path
    )
    return proj, heads


def test_predict_head_bundle_applies_projection(tmp_path):
    """The head must be fed proj(normalize(h)), matching train_heads.py."""
    torch = pytest.importorskip("torch")
    from torch.nn import functional as F
    from webui.backend.api import predict as pred

    d_in = 96
    path = str(tmp_path / "bundle.pt")
    proj, heads = _make_bundle(path, d_in=d_in)
    loaded_proj, loaded_head = pred._load_head(path)
    assert loaded_proj is not None

    h = torch.randn(1, d_in)
    proj.eval()
    heads.eval()
    loaded_proj.eval()
    loaded_head.eval()
    # Reference: what training did.
    with torch.no_grad():
        ref = heads(proj(F.normalize(h, dim=-1)))
        got = loaded_head(loaded_proj(F.normalize(h, dim=-1)))
    assert torch.allclose(ref["dG"], got["dG"])
    assert torch.allclose(ref["dH"], got["dH"])


def test_load_head_bare_state_dict(tmp_path):
    """A bare heads state dict still loads (projection is then skipped)."""
    torch = pytest.importorskip("torch")
    from thermovs.thermoheads.heads import ThermodynamicPredictionHeads
    from webui.backend.api import predict as pred

    torch.manual_seed(0)
    heads = ThermodynamicPredictionHeads(d_fused=256)
    path = str(tmp_path / "heads.pt")
    torch.save(heads.state_dict(), path)
    proj, loaded = pred._load_head(path)
    assert proj is None
    assert loaded is not None
    # Inferring d_fused from the first layer must work for a non-256 head too.
    assert int(loaded.dG_head[0].weight.shape[1]) == 256


def test_proj_bundle_reports_matching_dims(tmp_path):
    """proj[0].in_features is the encoder width the endpoint checks against."""
    pytest.importorskip("torch")
    from webui.backend.api import predict as pred

    path = str(tmp_path / "bundle.pt")
    _make_bundle(path, d_in=96, d_proj=256)
    proj, head_mod = pred._load_head(path)
    assert int(proj[0].weight.shape[1]) == 96
    assert int(proj[0].weight.shape[0]) == 256
    # The rebuilt projection must carry the LayerNorm trained in train_heads.
    assert any(isinstance(m, type(proj[2])) for m in proj)


def test_build_proj_rejects_malformed_state():
    pytest.importorskip("torch")
    from webui.backend.api import predict as pred

    with pytest.raises(ValueError):
        pred._build_proj_module({"bogus": 1})
