"""ESM-2 integration wrapper.

In production, loads ESM-2 from fair-esm or HuggingFace transformers.
Provides tokenization and embedding extraction.
"""

import torch
import torch.nn as nn

#: Canonical amino acids understood by the ESM-2 alphabet.
CANONICAL_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")

#: ESM-2 context limit is 1024 positions including BOS/EOS.
MAX_RESIDUES = 1022


class ESM2Encoder(nn.Module):
    """Wrapper around ESM-2 for protein sequence embedding.

    Attributes:
        model_name: ESM-2 variant (e.g., "esm2_t33_650M_UR50D")
        embed_dim: output embedding dimension (1280 for 650M model)
    """

    ESM_VARIANTS = {
        "esm2_t6_8M_UR50D": 320,
        "esm2_t12_35M_UR50D": 480,
        "esm2_t30_150M_UR50D": 640,
        "esm2_t33_650M_UR50D": 1280,
        "esm2_t36_3B_UR50D": 2560,
        "esm2_t48_15B_UR50D": 5120,
    }

    def __init__(self, model_name: str = "esm2_t33_650M_UR50D"):
        super().__init__()
        self.model_name = model_name
        self.embed_dim = self.ESM_VARIANTS.get(model_name, 1280)
        # The ESM weights are held in a plain dict so that assigning the
        # nn.Module does not register 650M parameters on this (or any parent)
        # module: they must never appear in ``state_dict()`` or be trained.
        self._esm_holder = {"model": None}
        self._alphabet = None
        self._device = torch.device("cpu")
        self.register_buffer("_anchor", torch.zeros(0), persistent=False)

    # ------------------------------------------------------------------ setup
    @property
    def _esm(self):
        return self._esm_holder["model"]

    @property
    def is_loaded(self) -> bool:
        return self._esm is not None

    @property
    def device(self) -> torch.device:
        return self._device

    def load_model(self, device=None):
        """Lazy-load ESM-2 model (heavy, only when needed)."""
        device = torch.device(device) if device is not None else self._device
        if self._esm is not None:
            if device != self._device:
                self._esm_holder["model"] = self._esm.to(device)
                self._device = device
            return
        try:
            import esm
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "fair-esm not installed. Install with: pip install fair-esm"
            ) from exc
        model, alphabet = esm.pretrained.load_model_and_alphabet(self.model_name)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        self._esm_holder["model"] = model.to(device)
        self._alphabet = alphabet
        self._device = device

    # ESM is frozen and must stay in eval mode even when the parent module is
    # switched to train mode (dropout would otherwise randomise embeddings).
    def train(self, mode: bool = True):
        super().train(mode)
        if self._esm is not None:
            self._esm.eval()
        return self

    # ----------------------------------------------------------- tokenisation
    def _sanitize(self, seq: str) -> str:
        """Uppercase, drop non-alpha characters, map unknowns to ``X``.

        Structures and FASTA files frequently contain ``-``, ``.``, ``*`` or
        selenocysteine ``U``; passing those straight to ``alphabet.encode``
        raises ``KeyError``.
        """
        cleaned = [
            ch if ch in CANONICAL_AA else "X" for ch in str(seq).upper() if ch.isalpha()
        ]
        return "".join(cleaned)[:MAX_RESIDUES]

    def _tokenize(self, sequences):
        """Encode sequences to token ids *with* BOS/EOS markers.

        Some ``fair-esm`` releases set ``prepend_bos``/``append_eos`` on the
        ``Alphabet`` but do not apply them inside ``Alphabet.encode`` (the
        legacy ``BatchConverter`` used to add them). ESM-2 expects ``<cls>``
        at position 0 and ``<eos>`` last, so the markers are added explicitly.
        """
        seqs = [self._sanitize(s) for s in sequences]
        if not seqs:
            raise ValueError("ESM2Encoder.encode received no sequences")
        empty = [i for i, s in enumerate(seqs) if not s]
        if empty:
            raise ValueError(
                f"sequence(s) at index {empty} are empty after sanitisation"
            )

        alphabet = self._alphabet
        bos = getattr(alphabet, "cls_idx", None)
        if bos is None:
            bos = getattr(alphabet, "bos_idx", 0)
        eos = getattr(alphabet, "eos_idx", None)
        if eos is None:
            eos = 2
        prepend_bos = bool(getattr(alphabet, "prepend_bos", True))
        append_eos = bool(getattr(alphabet, "append_eos", True))

        batch_tokens = []
        for seq in seqs:
            toks = list(alphabet.encode(" ".join(seq)))
            if prepend_bos and (not toks or toks[0] != bos):
                toks = [bos] + toks
            if append_eos and (not toks or toks[-1] != eos):
                toks = toks + [eos]
            batch_tokens.append(toks)
        return seqs, batch_tokens

    @torch.no_grad()
    def encode(self, sequences, device=None):
        """Extract per-residue embeddings from ESM-2.

        Sequences are grouped by length and forwarded in equal-length batches
        so that no padding token ever reaches the transformer (fair-esm does
        not mask padding, which would otherwise contaminate representations).

        Args:
            sequences: list of amino acid strings
            device: optional torch device to run the model on

        Returns:
            embeddings: (batch, max_len, embed_dim) *token-level* embeddings,
                including the BOS/EOS markers. Use :meth:`encode_masked` for
                residue-aligned embeddings.
            tokens: (batch, max_len) token indices
        """
        self.load_model(device)
        seqs, batch_tokens = self._tokenize(sequences)

        n = len(batch_tokens)
        max_len = max(len(t) for t in batch_tokens)
        padded = torch.full(
            (n, max_len),
            self._alphabet.padding_idx,
            dtype=torch.long,
            device=self._device,
        )
        out = torch.zeros(
            (n, max_len, self.embed_dim), dtype=torch.float32, device=self._device
        )

        groups: dict[int, list[int]] = {}
        for i, tok in enumerate(batch_tokens):
            groups.setdefault(len(tok), []).append(i)

        for idxs in groups.values():
            toks = torch.tensor(
                [batch_tokens[i] for i in idxs], dtype=torch.long, device=self._device
            )
            padded[idxs, : toks.shape[1]] = toks
            reps = self._esm(toks, repr_layers=[self._esm.num_layers])[
                "representations"
            ][self._esm.num_layers]
            out[idxs, : toks.shape[1], :] = reps.to(out.dtype)

        return out, padded

    @torch.no_grad()
    def encode_masked(self, sequences, device=None):
        """Residue-aligned embeddings plus a validity mask.

        The BOS/EOS markers and any padding are removed, so row ``i`` holds
        exactly ``len(sequences[i])`` residue vectors.

        Args:
            sequences: list of amino acid strings
            device: optional torch device to run the model on

        Returns:
            embeddings: (batch, max_residues, embed_dim)
            mask: (batch, max_residues) bool, True for real residues
        """
        emb, _ = self.encode(sequences, device=device)
        lengths = [len(s) for s in (self._sanitize(x) for x in sequences)]
        max_res = max(lengths)
        residues = emb[:, 1 : 1 + max_res, :]
        lengths_t = torch.tensor(lengths, dtype=torch.long, device=emb.device)
        mask = torch.arange(max_res, device=emb.device).unsqueeze(
            0
        ) < lengths_t.unsqueeze(1)
        return residues, mask

    def forward(self, sequences, device=None):  # pragma: no cover - convenience
        return self.encode(sequences, device=device)
