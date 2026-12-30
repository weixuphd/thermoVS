"""Test-time adaptation for virtual screening (TENT-style entropy minimization)."""
import torch


class TestTimeAdapter:
    """Adapt a prediction head's normalization layers at test time.

    Maximizes the spread of head outputs (equivalently minimizes the
    entropy of a peaked-vs-flat decision) by updating only norm/bias
    parameters. All requires_grad flags are restored afterwards.
    """

    def __init__(self, model, steps=50, lr=1e-4):
        self.model = model
        self.steps = steps
        self.lr = lr

    @staticmethod
    def _trainable_params(model):
        """Norm-layer parameters plus every bias, deduplicated.

        Filtering by the substring ``"norm"`` misses LayerNorm parameters in
        ``nn.Sequential`` (their names are ``"1.weight"``/``"1.bias"``), so
        select by module type instead.
        """
        norm_types = (
            torch.nn.LayerNorm,
            torch.nn.BatchNorm1d,
            torch.nn.BatchNorm2d,
            torch.nn.GroupNorm,
        )
        params, seen = [], set()
        for module in model.modules():
            if isinstance(module, norm_types):
                for p in module.parameters():
                    if id(p) not in seen:
                        params.append(p)
                        seen.add(id(p))
        for name, p in model.named_parameters():
            if name.endswith("bias") and id(p) not in seen:
                params.append(p)
                seen.add(id(p))
        return params

    def adapt(self, embeddings, target_info=None):
        """Adapt the head on a batch of embeddings.

        Args:
            embeddings: (N, d) tensor of molecule embeddings
            target_info: unused, reserved for target-conditional adaptation

        Returns:
            adapted head outputs, or plain forward outputs if the head
            has no norm/bias parameters.
        """
        trainable = self._trainable_params(self.model)
        self.model.train()
        with torch.no_grad():
            out = self.model(embeddings)
        if not trainable:
            self.model.eval()
            return out
        prev_state = [p.requires_grad for p in self.model.parameters()]
        try:
            for p in self.model.parameters():
                p.requires_grad = False
            for p in trainable:
                p.requires_grad = True
            opt = torch.optim.Adam(trainable, lr=self.lr)
            h = embeddings
            for _ in range(self.steps):
                opt.zero_grad()
                out = self.model(h)
                loss = -out.std(dim=0).mean()
                loss.backward()
                opt.step()
            self.model.eval()
            with torch.no_grad():
                return self.model(h)
        finally:
            for p, req in zip(self.model.parameters(), prev_state):
                p.requires_grad = req
