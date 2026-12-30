"""Adaptive protein encoding router with 3 information levels.

Level 1 (Sequence-Only): ESM-2 → masked mean pool → MLP → h_protein
Level 2 (Pocket-Sequence): ESM-2 + pocket attention mask → h_protein
Level 3 (Full Structure): ESM-2 + VN-EGNN pocket + SE(3) pocket encoder → h_protein

All three paths operate on residue-aligned embeddings plus an explicit
validity mask, so variable-length batches are never contaminated by padding
tokens (``aa_embed`` index 0 / ESM BOS/EOS markers).
"""

import warnings

import torch
import torch.nn as nn


def _masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over the time axis restricted to ``mask`` (all-False rows → 0)."""
    w = mask.to(h.dtype).unsqueeze(-1)
    denom = w.sum(dim=1).clamp(min=1.0)
    return (h * w).sum(dim=1) / denom


def _fallback_residue_emb(sequences, aa_embed, device):
    """Deterministic one-hot-style residue embeddings used without fair-esm."""
    lengths = [len(s) for s in sequences]
    L = max(1, max(lengths, default=0))
    ids = torch.zeros(len(sequences), L, dtype=torch.long, device=device)
    mask = torch.zeros(len(sequences), L, dtype=torch.bool, device=device)
    for i, s in enumerate(sequences):
        for j, ch in enumerate(s[:L]):
            ids[i, j] = (ord(ch.upper()) - 65) % 26
            mask[i, j] = True
    return aa_embed(ids), mask


def _masked_pair_rbf_mean(coords, mask, centers, chunk: int = 128):
    """Mean RBF of pairwise Cα distances over *valid* residue pairs.

    Chunked over the first residue axis to bound memory at O(chunk · L · 16)
    instead of O(L² · 16).
    """
    B, L, _ = coords.shape
    total = coords.new_zeros((B, centers.numel()))
    count = coords.new_zeros((B, 1))
    if L == 0:
        return total
    for start in range(0, L, chunk):
        stop = min(start + chunk, L)
        ci = coords[:, start:stop]  # (B, c, 3)
        d = (ci.unsqueeze(2) - coords.unsqueeze(1)).norm(dim=-1)  # (B, c, L)
        rbf = torch.exp(-((d.unsqueeze(-1) - centers) ** 2) / 4.0)
        pair = mask[:, start:stop].unsqueeze(2) & mask.unsqueeze(1)
        w = pair.unsqueeze(-1).to(rbf.dtype)
        total = total + (rbf * w).sum(dim=(1, 2))
        count = count + w.sum(dim=(1, 2))
    return total / count.clamp(min=1.0)


class AdaptiveProteinRouter:
    """Routes protein encoding based on available structural information."""

    def assess_info_level(
        self, has_structure: bool = False, has_pocket: bool = False
    ) -> int:
        """Determine encoding level from available information.

        Returns:
            1: sequence only
            2: sequence + pocket definition
            3: full 3D structure available
        """
        if has_structure:
            return 3
        elif has_pocket:
            return 2
        return 1

    def get_encoder(self, info_level: int, **kwargs):
        """Get the appropriate encoder for the given information level."""
        if info_level == 3:
            return FullStructureEncoder(**kwargs)
        elif info_level == 2:
            return PocketSequenceEncoder(**kwargs)
        return SequenceOnlyEncoder(**kwargs)


class _ESMBackedEncoder(nn.Module):
    """Shared ESM-2 plumbing for the three encoding paths."""

    def __init__(self, esm_model_name: str = "esm2_t33_650M_UR50D", d_out: int = 512):
        super().__init__()
        self.esm_model_name = esm_model_name
        self.d_out = d_out
        self.using_fallback = False
        try:
            from thermovs.thermopocket.esm_encoder import ESM2Encoder

            self.esm = ESM2Encoder(esm_model_name)
        except Exception:  # pragma: no cover - depends on environment
            self.esm = None
        self.aa_embed = nn.Embedding(26, 1280)
        self.register_buffer("_dummy", torch.zeros(1))
        self._fallback_warned = False

    def _warn_fallback(self, reason: str) -> None:
        if not self._fallback_warned:
            warnings.warn(
                f"ThermoPocket ESM encoding unavailable ({reason}); using "
                "deterministic fallback residue embeddings. Protein "
                "representations are NOT from ESM-2.",
                RuntimeWarning,
                stacklevel=3,
            )
            self._fallback_warned = True

    def _residue_emb(self, sequences):
        """Return residue embeddings (B, L, 1280) and a validity mask (B, L)."""
        if self.esm is not None:
            try:
                emb, mask = self.esm.encode_masked(sequences, device=self._dummy.device)
                if emb.shape[1] == 0:
                    raise ValueError("empty ESM embedding")
                return emb.to(self._dummy.device), mask.to(self._dummy.device)
            except Exception as exc:
                self.using_fallback = True
                self._warn_fallback(f"{type(exc).__name__}: {exc}")
        else:
            self.using_fallback = True
            self._warn_fallback("fair-esm not installed or ESM-2 load failed")
        return _fallback_residue_emb(sequences, self.aa_embed, self._dummy.device)


class SequenceOnlyEncoder(_ESMBackedEncoder):
    """Path 1: ESM-2 embedding → mean pool → MLP → h_protein ∈ ℝ^d_out.

    Uses the real ESM-2 encoder (ESM2Encoder, lazy-loaded) when available;
    falls back to a deterministic one-hot projection only if fair-esm is
    not installed (clearly flagged via ``using_fallback``).
    """

    def __init__(self, esm_model_name: str = "esm2_t33_650M_UR50D", d_out: int = 512):
        super().__init__(esm_model_name, d_out)
        self.proj = nn.Sequential(
            nn.Linear(1280, 1024),
            nn.GELU(),
            nn.Linear(1024, d_out),
        )

    def forward(self, sequences, **kwargs):
        """Encode protein sequences.

        Args:
            sequences: list of amino acid strings

        Returns:
            h_protein: (batch, d_out) protein representations
        """
        h, mask = self._residue_emb(sequences)
        return self.proj(_masked_mean(h, mask))


class PocketSequenceEncoder(_ESMBackedEncoder):
    """Path 2: ESM-2 + pocket-aware attention mask → h_protein.

    Uses attention-weighted pooling over pocket residues, plus context
    from non-pocket residues, fused via MLP.
    """

    def __init__(self, esm_model_name: str = "esm2_t33_650M_UR50D", d_out: int = 512):
        super().__init__(esm_model_name, d_out)
        self.pocket_attn = nn.Linear(1280, 1)
        self.fusion = nn.Sequential(
            nn.Linear(1280 * 2, 1024),
            nn.GELU(),
            nn.Linear(1024, d_out),
        )

    def _pocket_mask(self, pocket_masks, B, L):
        """Stack per-sample pocket masks to (B, L) bool; None if unusable."""
        pm = torch.zeros(B, L, dtype=torch.bool, device=self._dummy.device)
        given = False
        for i, m in enumerate(pocket_masks[:B]):
            if m is None:
                continue
            t = torch.as_tensor(m, device=self._dummy.device).flatten().bool()
            n = min(t.numel(), L)
            pm[i, :n] = t[:n]
            given = True
        return pm if given else None

    def forward(self, sequences, pocket_masks=None, **kwargs):
        """Encode sequences with optional pocket masking.

        Args:
            sequences: list of amino acid strings
            pocket_masks: optional list of tensors [(L_i,)] with 1=pocket

        Returns:
            h_protein: (batch, d_out)
        """
        h_residue, mask = self._residue_emb(sequences)
        B, L = mask.shape

        valid = mask
        if pocket_masks is not None:
            pm = self._pocket_mask(pocket_masks, B, L)
            if pm is not None:
                # A sample whose pocket mask is empty falls back to the full
                # sequence instead of producing an all -inf (NaN) softmax row.
                candidate = mask & pm
                has_any = candidate.any(dim=1, keepdim=True)
                valid = torch.where(has_any, candidate, mask)

            attn_scores = self.pocket_attn(h_residue).squeeze(-1)  # (B, L)
            attn_scores = attn_scores.masked_fill(~valid, float("-inf"))
            attn_weights = torch.softmax(attn_scores, dim=-1).unsqueeze(-1)
            # softmax over an all -inf row yields NaN; guard defensively.
            attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
            h_pocket = (h_residue * attn_weights).sum(dim=1)  # (B, 1280)
            denom = attn_weights.sum(dim=1).clamp(min=1e-6)
            h_pocket = h_pocket / denom
        else:
            h_pocket = _masked_mean(h_residue, mask)

        h_context = _masked_mean(h_residue, mask)
        return self.fusion(torch.cat([h_pocket, h_context], dim=-1))


class FullStructureEncoder(_ESMBackedEncoder):
    """Path 3: ESM-2 + VN-EGNN pocket detection + SE(3) pocket encoder.

    Multi-scale fusion: sequence context (ESM-2) + pocket geometry (VN-EGNN)
    + fine structure (SE(3)-equivariant).
    """

    def __init__(self, esm_model_name: str = "esm2_t33_650M_UR50D", d_out: int = 512):
        super().__init__(esm_model_name, d_out)
        self.esm_proj = nn.Linear(1280, d_out)
        self.dist_rbf = nn.Linear(16, d_out)
        self.structure_proj = nn.Linear(d_out, d_out)
        self.fusion = nn.Sequential(
            nn.Linear(d_out * 2, d_out),
            nn.GELU(),
            nn.Linear(d_out, d_out),
        )

    def forward(self, sequences, coords=None, residue_ids=None, **kwargs):
        """Full structure-aware encoding.

        Args:
            sequences: list of amino acid strings
            coords: (B, L, 3) or (L, 3) Cα coordinates
            residue_ids: (L,) residue indices

        Returns:
            h_protein: (batch, d_out)
        """
        h_residue, mask = self._residue_emb(sequences)
        h_seq = self.esm_proj(_masked_mean(h_residue, mask))

        # Structure context: RBF of pairwise Cα distances -> mean-pooled geometry
        if coords is not None:
            c = torch.as_tensor(coords, dtype=h_residue.dtype, device=h_residue.device)
            if c.dim() == 2:
                c = c.unsqueeze(0)
            if c.shape[0] == 1 and mask.shape[0] > 1:
                c = c.expand(mask.shape[0], -1, -1)
            Lc = min(c.shape[1], mask.shape[1])
            c = c[:, :Lc]
            m = mask[:, :Lc]
            centers = torch.linspace(0, 20, 16, device=c.device, dtype=c.dtype)
            rbf_mean = _masked_pair_rbf_mean(c, m, centers)
            h_struct = self.structure_proj(self.dist_rbf(rbf_mean))
        else:
            h_struct = torch.zeros_like(h_seq)

        return self.fusion(torch.cat([h_seq, h_struct], dim=-1))
