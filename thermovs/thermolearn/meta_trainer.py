"""Meta-training loop: first-order MAML over task-labeled support/query sets."""

import torch
import torch.nn.functional as F


class MetaTrainer:
    """First-order MAML (FOMAML) for few-shot screening heads.

    Each task provides labeled support/query splits; the inner loop adapts the
    head on the support set, the outer loop updates the shared encoder *and*
    the head initialization on the query loss.

    ``model`` is a shared encoder. It may either expose ``encode(batch)`` or be
    callable as ``model(batch, mode="encode_fused")`` (the ``ThermoMol``
    interface); in both cases the returned value may be a tensor or a dict
    with an ``"h"`` key. ``head`` maps embeddings to logits.

    Batches may be given either as ``(embeddings, labels)`` tuples or as
    dicts carrying the encoder inputs plus a ``"labels"``/``"y"`` entry.
    """

    def __init__(
        self,
        model,
        head,
        inner_lr=0.01,
        outer_lr=0.001,
        n_inner_steps=5,
        grad_clip=None,
    ):
        self.model = model
        self.head = head
        self.inner_lr = inner_lr
        self.n_inner_steps = n_inner_steps
        self.grad_clip = grad_clip
        params = list(model.parameters()) + list(head.parameters())
        self.optimizer = torch.optim.Adam(params, lr=outer_lr)

    # ------------------------------------------------------------------ utils
    def _embed(self, batch):
        """Map a batch (or precomputed embeddings) to (N, d) embeddings."""
        if isinstance(batch, torch.Tensor):
            return batch
        if hasattr(self.model, "encode"):
            out = self.model.encode(batch)
        else:
            out = self.model(batch, mode="encode_fused")
        if isinstance(out, dict):
            out = out["h"]
        return out

    def _split(self, batch):
        """Return (embeddings, labels) for a support/query split."""
        if isinstance(batch, dict):
            labels = batch.get("labels", batch.get("y"))
            if labels is None:
                raise KeyError("MetaTrainer batch dicts need a 'labels' or 'y' entry")
            return self._embed(batch), labels
        emb, labels = batch
        return self._embed(emb), labels

    @staticmethod
    def _head_forward(head, fast_params, emb):
        return torch.func.functional_call(head, fast_params, (emb,))

    @staticmethod
    def _as_labels(labels, device):
        """Accept tensors, numpy arrays or lists; return (N,) float tensor."""
        if torch.is_tensor(labels):
            return labels.to(device=device, dtype=torch.float32).reshape(-1)
        return torch.as_tensor(
            labels, dtype=torch.float32, device=device
        ).reshape(-1)

    # -------------------------------------------------------------- meta step
    def meta_train_step(self, support, query):
        """One FOMAML step.

        Args:
            support: support split, ``(emb_supp, y_supp)`` or a labeled batch
            query: query split, ``(emb_query, y_query)`` or a labeled batch

        Returns:
            query (meta) loss value as a float.
        """
        emb_s, y_s = self._split(support)
        emb_q, y_q = self._split(query)
        y_s = self._as_labels(y_s, emb_s.device)
        y_q = self._as_labels(y_q, emb_q.device)

        self.optimizer.zero_grad(set_to_none=True)

        # Inner loop on copied (functional) head weights so that the query
        # loss stays connected to the head initialization and to the encoder.
        param_names = list(dict(self.head.named_parameters()))
        fast = {name: p for name, p in self.head.named_parameters()}
        for _ in range(self.n_inner_steps):
            logits = self._head_forward(self.head, fast, emb_s).reshape(-1)
            inner_loss = F.binary_cross_entropy_with_logits(logits, y_s)
            grads = torch.autograd.grad(
                inner_loss,
                [fast[n] for n in param_names],
                create_graph=False,
                allow_unused=True,
            )
            # First-order approximation: the inner gradient is treated as a
            # constant, but the adapted weights stay linked to the initial
            # parameters through the ``w - lr * g`` identity path.
            fast = {
                name: w
                - self.inner_lr * (torch.zeros_like(w) if g is None else g.detach())
                for name, w, g in zip(
                    param_names, (fast[n] for n in param_names), grads
                )
            }

        logits_q = self._head_forward(self.head, fast, emb_q).reshape(-1)
        meta_loss = F.binary_cross_entropy_with_logits(logits_q, y_q)

        meta_loss.backward()
        if self.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(
                list(self.model.parameters()) + list(self.head.parameters()),
                self.grad_clip,
            )
        self.optimizer.step()
        return meta_loss.item()
