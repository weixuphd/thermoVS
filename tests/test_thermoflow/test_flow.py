"""Tests for ThermoFlow flow matching and entropy estimation."""
import torch
import pytest
import numpy as np
from thermovs.thermoflow.ode_solver import MidpointODESolver
from thermovs.thermoflow.entropy import estimate_conformational_entropy
from thermovs.thermoflow.model import ThermoFlow


class TestODESolver:
    def test_constant_velocity(self):
        solver = MidpointODESolver(n_steps=20)
        def v_const(x, t):
            return torch.ones_like(x)
        x0 = torch.zeros(5, 3)
        x1 = solver.integrate(v_const, x0, (0.0, 1.0))
        assert x1.shape == (5, 3)
        assert torch.allclose(x1, torch.ones(5, 3), atol=1e-4)

    def test_zero_velocity(self):
        solver = MidpointODESolver(n_steps=10)
        x0 = torch.randn(5, 3)
        x1 = solver.integrate(lambda x, t: torch.zeros_like(x), x0, (0.0, 1.0))
        assert torch.allclose(x1, x0, atol=1e-6)

    def test_linear_trajectory(self):
        solver = MidpointODESolver(n_steps=200)
        target = torch.tensor([[1.0, 2.0, 3.0]]).expand(5, 3)
        def v_to_target(x, t):
            # Scaled velocity to ensure convergence to target within t_span
            return (target - x) * 10.0
        x0 = torch.randn(5, 3)
        x1 = solver.integrate(v_to_target, x0, (0.0, 1.0))
        assert torch.allclose(x1, target, atol=0.1)


class TestEntropy:
    def test_identical_conformers_zero_entropy(self):
        conformer = torch.randn(1, 8, 3)
        identical = conformer.expand(50, -1, -1)
        S, info = estimate_conformational_entropy(identical)
        assert S == 0.0
        assert info["n_clusters"] == 1

    def test_diverse_conformers_positive_entropy(self):
        conformers = torch.randn(50, 8, 3) * 3.0
        S, info = estimate_conformational_entropy(conformers)
        assert S > 0
        assert info["n_clusters"] >= 1
        assert "T_delta_S_kcal" in info

    def test_two_cluster_scenario(self):
        # Two SHAPE-distinct clusters (compact vs extended); pure translation
        # alone must NOT split clusters under Kabsch alignment.
        cluster_a = torch.randn(25, 8, 3) * 0.5
        cluster_b = torch.randn(25, 8, 3) * 4.0
        conformers = torch.cat([cluster_a, cluster_b])
        S, info = estimate_conformational_entropy(conformers, rmsd_threshold=2.0)
        assert S > 0
        assert info["n_clusters"] >= 2

    def test_translation_only_stays_one_cluster(self):
        # Same shape rigidly translated: Kabsch-aligned RMSD ~ 0 -> 1 cluster.
        base = torch.randn(25, 8, 3)
        moved = base + 5.0
        S, info = estimate_conformational_entropy(
            torch.cat([base, moved]), rmsd_threshold=2.0)
        assert info["n_clusters"] == 1
        assert S == 0.0

    def test_single_conformer(self):
        conf = torch.randn(1, 8, 3)
        S, info = estimate_conformational_entropy(conf)
        assert S == 0.0


class TestThermoFlow:
    def test_forward_returns_velocity(self):
        model = ThermoFlow(d_model=64, num_ipa_blocks=2)
        x = torch.randn(10, 3)
        t = torch.tensor(0.5)
        features = torch.randn(10, 64)
        p_cond = torch.randn(64)
        g_cond = torch.randn(64)
        v = model(x, t, features, p_cond, g_cond)
        assert v.shape == (10, 3)

    def test_generate_ensemble(self):
        torch.manual_seed(42)
        model = ThermoFlow(d_model=64, num_ipa_blocks=2, num_conformers=10)
        features = torch.randn(6, 64)
        p_cond = torch.randn(64)
        g_cond = torch.randn(64)
        conformers, S_conf, info = model.generate_ensemble(features, p_cond, g_cond)
        assert conformers.shape[0] == 10
        assert conformers.shape[1] == 6
        assert conformers.shape[2] == 3
        assert isinstance(S_conf, float)
        assert S_conf >= 0
