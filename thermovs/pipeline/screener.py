"""Virtual screening pipeline for ranking compound libraries."""
import torch
import torch.nn.functional as F


class ScreeningPipeline:
    """High-throughput virtual screening using a pre-trained ThermoMol model.

    Encodes molecules with the 2D channel and ranks them by centered cosine
    similarity to a reference (mean of known actives, or the library medoid
    when no reference is given). Embeddings are centered by the library mean
    first, because contrastive embeddings share a large common direction that
    otherwise makes every raw cosine ≈ 1. Ranking by raw embedding norm is
    meaningless and is NOT used. Unparseable SMILES are excluded.

    Input is a list of ``{"smiles": ...}`` dicts, featurized on the fly via
    RDKit (requires ``MoleculeDataset`` + ``molecule_collate``).
    """

    def __init__(self, model, device: str = "cuda"):
        self.model = model.to(device)
        self.device = device

    def _to_batch(self, smiles_list, batch_size):
        from torch.utils.data import DataLoader
        from thermovs.data.dataset import MoleculeDataset
        from thermovs.data.collate import molecule_collate
        import tempfile, os
        with tempfile.NamedTemporaryFile("w", suffix=".smi", delete=False) as tf:
            tf.write("\n".join(smiles_list))
            tmp = tf.name
        try:
            ds = MoleculeDataset(tmp, generate_conformers=False)
            loader = DataLoader(ds, batch_size=batch_size, num_workers=0,
                                collate_fn=molecule_collate)
            for batch in loader:
                yield {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                       for k, v in batch.items()}
        finally:
            os.unlink(tmp)

    @staticmethod
    def _valid_smiles(smiles_list):
        """Drop entries RDKit cannot parse.

        An unparseable SMILES becomes a zero-atom graph whose embedding is
        degenerate; leaving it in the library can rank it above real
        molecules.
        """
        try:
            from rdkit import Chem, RDLogger
        except ImportError:
            return list(smiles_list)
        RDLogger.DisableLog("rdApp.error")
        return [s for s in smiles_list if Chem.MolFromSmiles(s) is not None]

    @torch.no_grad()
    def _embed(self, smiles_list, batch_size):
        smiles_list = self._valid_smiles(smiles_list)
        if not smiles_list:
            return [], None
        embs = []
        for batch in self._to_batch(smiles_list, batch_size):
            embs.append(self.model(batch, mode="encode_2d")["h"])
        h = torch.cat(embs, dim=0)
        return smiles_list, h / h.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    @torch.no_grad()
    def screen(self, dataset, batch_size: int = 256, top_k: int = 500,
               reference_smiles: list | None = None):
        """Screen a dataset and return the top-k ranked molecules.

        Args:
            dataset: list of ``{\"smiles\": ...}`` dicts
            batch_size: number of molecules per forward pass
            top_k: number of top-scoring molecules to return
            reference_smiles: optional known actives anchoring the ranking;
                defaults to the library medoid (self-rank)

        Returns:
            list of dicts with keys "smiles" and "score", sorted descending.
            Unparseable SMILES are excluded.
        """
        self.model.eval()
        all_smiles = [d["smiles"] for d in dataset]
        all_smiles, normed = self._embed(all_smiles, batch_size)
        if not all_smiles:
            return []
        # Contrastive embeddings share a large common direction (raw cosine
        # between unrelated molecules is ~0.9998). Center by the library mean
        # before ranking, or every score is effectively 1.0.
        mu = normed.mean(0, keepdim=True)
        centered = F.normalize(normed - mu, dim=-1)
        if reference_smiles:
            ref_smiles, ref_emb = self._embed(list(reference_smiles), batch_size)
            if not ref_smiles:
                raise ValueError("no valid reference SMILES")
            ref = F.normalize(F.normalize(ref_emb - mu, dim=-1).mean(0), dim=-1)
        else:
            ref = centered[int((centered @ centered.T).mean(1).argmax())]
        scores = (centered @ ref).tolist()
        results = [{"smiles": s, "score": float(sc)}
                   for s, sc in zip(all_smiles, scores)]
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
