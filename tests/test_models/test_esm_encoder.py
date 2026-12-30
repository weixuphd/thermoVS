"""Tests for the ESM-2 wrapper (``thermovs.thermopocket.esm_encoder``).

``fair-esm`` is not required: a minimal fake alphabet/model pair is injected
into ``sys.modules`` so that tokenisation, padding, device handling and
``state_dict`` hygiene can be checked on CPU in milliseconds.
"""

import sys
import types

import pytest
import torch
import torch.nn as nn

from thermovs.thermopocket.esm_encoder import (
    CANONICAL_AA,
    MAX_RESIDUES,
    ESM2Encoder,
)

DIM = 4


class _FakeAlphabet:
    """Mimics ``esm.data.Alphabet`` closely enough for the wrapper."""

    padding_idx = 1
    cls_idx = 0
    eos_idx = 2
    prepend_bos = True
    append_eos = True

    def __init__(self):
        self._id = {}
        # 0 = <cls>, 1 = <pad>, 2 = <eos>; residues start at 3.
        for i, aa in enumerate(sorted(CANONICAL_AA)):
            self._id[aa] = 3 + i
        self._id["X"] = 3 + len(self._id)

    def encode(self, seq):
        # The real alphabet skips whitespace when sentences are joined.
        return [self._id[ch] for ch in seq if not ch.isspace()]


class _FakeESM(nn.Module):
    """Deterministic stand-in: embedding = broadcast token id."""

    num_layers = 1

    def __init__(self):
        super().__init__()
        self.calls = []
        self.seen_devices = []

    def forward(self, tokens, repr_layers=None):
        self.seen_devices.append(tokens.device)
        self.calls.append(tuple(tokens.shape))
        reps = tokens.to(torch.float32).unsqueeze(-1).repeat(1, 1, DIM)
        return {"representations": {self.num_layers: reps}}


@pytest.fixture()
def fake_esm(monkeypatch):
    model, alphabet = _FakeESM(), _FakeAlphabet()
    module = types.ModuleType("esm")
    pretrained = types.ModuleType("esm.pretrained")
    pretrained.load_model_and_alphabet = lambda name: (model, alphabet)
    module.pretrained = pretrained
    monkeypatch.setitem(sys.modules, "esm", module)
    monkeypatch.setitem(sys.modules, "esm.pretrained", pretrained)
    return model, alphabet


@pytest.fixture()
def encoder(fake_esm):
    enc = ESM2Encoder(model_name="esm2_t6_8M_UR50D")
    enc.embed_dim = DIM
    return enc


def test_tokenize_sanitises_and_marks_ends(encoder):
    encoder.load_model()
    seqs, tokens = encoder._tokenize(["ACD", "acd-.*", "U"])
    # punctuation is dropped, unknowns/ambiguity become X
    assert seqs == ["ACD", "ACD", "X"]
    alpha = encoder._alphabet
    allowed = set(alpha.encode(" ".join(sorted(CANONICAL_AA)) + " X"))
    for toks in tokens:
        assert toks[0] == alpha.cls_idx
        assert toks[-1] == alpha.eos_idx
        assert set(toks[1:-1]) <= allowed


def test_tokenize_rejects_empty_after_sanitise(encoder):
    encoder.load_model()
    with pytest.raises(ValueError, match="empty"):
        encoder._tokenize(["---"])


def test_tokenize_rejects_empty_batch(encoder):
    with pytest.raises(ValueError, match="no sequences"):
        encoder._tokenize([])


def test_truncates_to_context_limit(encoder):
    encoder.load_model()
    (seq,) = encoder._tokenize(["A" * (MAX_RESIDUES + 50)])[0]
    assert len(seq) == MAX_RESIDUES


def test_encode_pads_to_max_len_and_never_sends_padding(encoder, fake_esm):
    model, _ = fake_esm
    emb, tokens = encoder.encode(["ACDE", "AC"])
    assert emb.shape == (2, 6, DIM)
    assert tokens.shape == (2, 6)
    # each length is forwarded in its own batch -> no padding token seen
    assert sorted(model.calls) == [(1, 4), (1, 6)]
    # pad positions of the short sequence are zeros, not garbage; row 3 still
    # holds the EOS marker (fake model writes the token id)
    assert torch.equal(emb[1, 4:], torch.zeros_like(emb[1, 4:]))
    assert torch.equal(
        emb[1, 3], torch.full((DIM,), float(tokens[1, 3]), dtype=emb.dtype)
    )
    # embedding equals token id at valid positions (fake model semantics)
    assert torch.equal(emb[0, :, 0], tokens[0].to(torch.float32))


def test_load_model_is_idempotent_and_reuses_instance(encoder, fake_esm):
    model, _ = fake_esm
    encoder.load_model()
    encoder.load_model()
    assert encoder.is_loaded
    assert encoder._esm is model
    assert sum(p.numel() for p in encoder.parameters()) == 0
    # non-persistent anchor keeps state_dict empty -> checkpoints stay small
    assert encoder.state_dict() == {}


def test_train_mode_keeps_frozen_esm_in_eval(encoder, fake_esm):
    model, _ = fake_esm
    encoder.load_model()
    encoder.train()
    assert model.training is False
    encoder.eval()
    assert model.training is False


def test_encode_masked_strips_markers_and_masks_padding(encoder):
    emb, mask = encoder.encode_masked(["ACDE", "AC"])
    assert emb.shape == (2, 4, DIM)
    assert mask.tolist() == [
        [True, True, True, True],
        [True, True, False, False],
    ]
    # rows are residue-aligned: ids 3..n, i.e. offset by one vs encode()
    tokens = encoder.encode(["ACDE"])[1]
    assert torch.equal(emb[0, :, 0], tokens[0, 1:5].to(torch.float32))
