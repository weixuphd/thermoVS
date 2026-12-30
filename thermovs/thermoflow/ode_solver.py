"""Midpoint ODE solver for flow matching inference."""
import torch

class MidpointODESolver:
    def __init__(self, n_steps: int = 50):
        self.n_steps = n_steps

    def integrate(self, velocity_fn, x0, t_span=(0.0, 1.0)):
        t0, t1 = t_span
        dt = (t1 - t0) / self.n_steps
        x = x0.clone()
        t = t0
        for _ in range(self.n_steps):
            k1 = velocity_fn(x, t)
            x_mid = x + 0.5 * dt * k1
            k2 = velocity_fn(x_mid, t + 0.5 * dt)
            x = x + dt * k2
            t = t + dt
        return x
