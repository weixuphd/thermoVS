"""Uncertainty + diversity + novelty weighted active learning acquisition."""
import numpy as np
import torch


class ActiveLearningAcquisition:
    def __init__(self, alpha=0.4, beta=0.3, gamma=0.3):
        self.alpha, self.beta, self.gamma = alpha, beta, gamma

    def select_candidates(
        self, pool, known_actives, known_inactives, budget, round_num
    ):
        decay = 0.8 ** (round_num - 1)
        a = self.alpha * decay
        b = self.beta * decay
        g = self.gamma * decay
        N = len(pool)
        u = np.array([p.dG_uncertainty for p in pool])
        u_score = a * (u / (u.max() or 1.0))
        selected, remaining = [], list(range(N))
        all_known = (
            torch.cat([known_actives, known_inactives], dim=0)
            if len(known_actives) > 0 and len(known_inactives) > 0
            else known_actives
        )
        for _ in range(budget):
            if not selected:
                idx = int(np.argmax(u_score[remaining]))
            else:
                scores = []
                for i in remaining:
                    d = min(
                        float(
                            torch.norm(
                                pool[i].h_fused - pool[j].h_fused
                            )
                        )
                        for j in selected
                    )
                    n = (
                        min(
                            float(torch.norm(pool[i].h_fused - k))
                            for k in all_known
                        )
                        if len(all_known) > 0
                        else 0.0
                    )
                    scores.append(
                        float(u_score[i]) + d * b + n * g
                    )
                idx = int(np.argmax(scores))
            selected.append(remaining.pop(idx))
        return selected
