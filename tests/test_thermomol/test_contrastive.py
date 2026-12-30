"""Tests for cross-modal contrastive alignment."""
import torch
import torch.nn.functional as F
from thermovs.thermomol.contrastive import (
    CrossModalAligner,
    MoCoContrastiveLoss,
    dequeue_and_enqueue,
)


class TestCrossModalAligner:
    def test_output_shape(self):
        torch.manual_seed(42)
        aligner = CrossModalAligner(d_in=512, d_proj=256)
        h_2d = torch.randn(8, 512)
        h_3d = torch.randn(8, 512)
        z_2d, z_3d = aligner(h_2d, h_3d)
        assert z_2d.shape == (8, 256)
        assert z_3d.shape == (8, 256)

    def test_outputs_normalized(self):
        torch.manual_seed(42)
        aligner = CrossModalAligner(d_in=512, d_proj=256)
        h_2d = torch.randn(8, 512)
        h_3d = torch.randn(8, 512)
        z_2d, z_3d = aligner(h_2d, h_3d)
        assert torch.allclose(torch.norm(z_2d, dim=-1), torch.ones(8), atol=1e-5)
        assert torch.allclose(torch.norm(z_3d, dim=-1), torch.ones(8), atol=1e-5)


class TestMoCoLoss:
    def test_loss_positive(self):
        torch.manual_seed(42)
        loss_fn = MoCoContrastiveLoss(temperature=0.07)
        z_2d = F.normalize(torch.randn(4, 256), dim=-1)
        z_3d = z_2d.clone()
        queue_2d = F.normalize(torch.randn(100, 256), dim=-1)
        queue_3d = F.normalize(torch.randn(100, 256), dim=-1)
        loss = loss_fn(z_2d, z_3d, queue_2d, queue_3d)
        assert loss.item() > 0
        assert not torch.isnan(loss)

    def test_loss_lower_for_similar(self):
        torch.manual_seed(42)
        loss_fn = MoCoContrastiveLoss(temperature=0.07)
        z_2d = F.normalize(torch.randn(4, 256), dim=-1)

        # Matched 3D (same)
        z_3d_matched = z_2d.clone()
        # Random 3D
        z_3d_random = F.normalize(torch.randn(4, 256), dim=-1)

        queue_2d = F.normalize(torch.randn(100, 256), dim=-1)
        queue_3d = F.normalize(torch.randn(100, 256), dim=-1)

        loss_matched = loss_fn(z_2d, z_3d_matched, queue_2d, queue_3d)
        loss_random = loss_fn(z_2d, z_3d_random, queue_2d, queue_3d)

        assert loss_matched < loss_random


class TestQueue:
    def test_dequeue_and_enqueue(self):
        queue = F.normalize(torch.randn(100, 256), dim=-1)
        new_items = F.normalize(torch.randn(8, 256), dim=-1)
        updated = dequeue_and_enqueue(queue.clone(), new_items)
        assert updated.shape == (100, 256)
        # Last 8 items should be the new items
        assert torch.allclose(updated[-8:], new_items)
