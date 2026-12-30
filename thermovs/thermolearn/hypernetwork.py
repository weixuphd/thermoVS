"""Bayesian hypernetwork for few-shot weight generation."""
import torch
import torch.nn as nn
import numpy as np


class BayesianHypernetwork(nn.Module):
    def __init__(self, d_task=128):
        super().__init__()
        self.d_task = d_task
        # Generated head params: linear probe 512->1 (small, learnable mapping
        # from task embedding -> classifier; the former 3-layer 197K-param head
        # was underdetermined and collapsed to a constant output).
        head_shapes = [(1, 512), (1,)]
        n_params = sum(int(np.prod(s)) for s in head_shapes)
        self.weight_gen = nn.Sequential(
            nn.Linear(d_task, d_task * 2),
            nn.GELU(),
            nn.Linear(d_task * 2, n_params * 2),
        )
        self.n_params = n_params

    def forward(self, z_task):
        out = self.weight_gen(z_task)
        mu = out[: self.n_params]
        logvar = out[self.n_params :]
        dists = {"dG_head": (mu, logvar)}
        # ELBO KL for q(z)=N(z, I) vs prior N(0, I): 0.5*||z||^2  (non-negative)
        kl = 0.5 * z_task.pow(2).sum()
        return dists, kl

    def sample_weights(self, dists, n=10):
        samples = []
        for _ in range(n):
            s = {}
            for name, (mu, logvar) in dists.items():
                s[name] = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
            samples.append(s)
        return samples
