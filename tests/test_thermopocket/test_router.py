"""Tests for adaptive protein encoding router."""
import pytest
import torch
from thermovs.thermopocket.router import (
    AdaptiveProteinRouter,
    SequenceOnlyEncoder,
    PocketSequenceEncoder,
    FullStructureEncoder,
)


class TestAdaptiveRouter:
    def test_level_1_sequence_only(self):
        router = AdaptiveProteinRouter()
        assert router.assess_info_level(has_structure=False, has_pocket=False) == 1

    def test_level_2_pocket_defined(self):
        router = AdaptiveProteinRouter()
        assert router.assess_info_level(has_structure=False, has_pocket=True) == 2

    def test_level_3_full_structure(self):
        router = AdaptiveProteinRouter()
        assert router.assess_info_level(has_structure=True, has_pocket=True) == 3

    def test_get_level_1_encoder(self):
        router = AdaptiveProteinRouter()
        enc = router.get_encoder(info_level=1)
        assert isinstance(enc, SequenceOnlyEncoder)

    def test_get_level_3_encoder(self):
        router = AdaptiveProteinRouter()
        enc = router.get_encoder(info_level=3)
        assert isinstance(enc, FullStructureEncoder)


class TestSequenceOnlyEncoder:
    def test_output_shape(self):
        enc = SequenceOnlyEncoder(d_out=512)
        out = enc(["MGILPSPGMPALLS", "MVLSPADKTNVKAA"])
        assert out.shape == (2, 512)

    def test_deterministic(self):
        torch.manual_seed(42)
        enc = SequenceOnlyEncoder(d_out=64)
        out1 = enc(["MVLSPADKTNVKAA"])
        torch.manual_seed(42)
        enc2 = SequenceOnlyEncoder(d_out=64)
        out2 = enc2(["MVLSPADKTNVKAA"])
        assert torch.allclose(out1, out2, atol=1e-5)


class TestPocketSequenceEncoder:
    def test_output_shape(self):
        enc = PocketSequenceEncoder(d_out=512)
        out = enc(["MGILPS"], pocket_masks=[torch.ones(6)])
        assert out.shape == (1, 512)

    def test_without_pocket_mask(self):
        enc = PocketSequenceEncoder(d_out=256)
        out = enc(["MGILPS"], pocket_masks=None)
        assert out.shape == (1, 256)


class TestFullStructureEncoder:
    def test_output_shape(self):
        enc = FullStructureEncoder(d_out=256)
        out = enc(
            ["MGILPS"],
            coords=torch.randn(1, 6, 3),
            residue_ids=torch.arange(6),
        )
        assert out.shape == (1, 256)
