import math

import torch
from torch import nn


class RecurrentNeuron(nn.Module):
    """Independent damped rotations with a continuous readout for CTM."""

    def __init__(self, width, rotate, gain_alpha=0.0, *, brf=False, spike_trace=False, brf_reset=0.1):
        super().__init__()
        if not 0 <= gain_alpha <= torch.finfo(torch.float32).max:
            raise ValueError("gain_alpha must be finite, nonnegative and representable in float32")
        if brf and (not rotate or gain_alpha):
            raise ValueError("BRF requires rotation and its own refractory feedback")
        if spike_trace and not brf:
            raise ValueError("The spike trace readout requires BRF")
        if not 0 <= brf_reset <= torch.finfo(torch.float32).max:
            raise ValueError("brf_reset must be finite and nonnegative")
        if not brf and brf_reset != 0.1:
            raise ValueError("brf_reset requires BRF")
        self.brf_reset = brf_reset
        self.brf = brf
        self.spike_trace = spike_trace
        self.gain_alpha = gain_alpha
        self.radius_logit = nn.Parameter(torch.full((width,), math.log(0.8 / (0.99 - 0.8))))
        if rotate:
            period = torch.linspace(8.0, 24.0, width)
            self.angle_logit = nn.Parameter(torch.logit(2.0 / period))
        else:
            self.register_parameter("angle_logit", None)

    def initial_state(self, activation):
        zeros = torch.zeros_like(activation)
        return zeros, zeros, zeros if self.brf or self.gain_alpha else None

    def coefficients(self):
        radius = 0.99 * self.radius_logit.sigmoid()
        if self.angle_logit is None:
            return radius, 0.0
        angle = math.pi * self.angle_logit.sigmoid()
        return radius * angle.cos(), radius * angle.sin()

    def forward(self, drive, state, coefficients):
        x, y, history = state
        cosine, sine = coefficients
        if self.brf:
            # Exponential damping preserves the rotation phase and keeps the radius below one.
            damping = torch.exp(-self.brf_reset * history)
            x, y = damping * x, damping * y
        elif history is not None:
            drive = drive / (1.0 + self.gain_alpha * history)
        next_x = cosine * x - sine * y + 0.2 * drive
        next_y = sine * x + cosine * y
        activation = next_x.tanh()
        if self.brf:
            margin = next_x - (0.25 + history)
            spike = (margin >= 0).to(margin.dtype)
            if torch.is_grad_enabled():
                # Hard event with the legacy multi-Gaussian-inspired surrogate gradient.
                offset = margin.detach()
                slope = 1.15 * torch.exp(-2 * offset.square()) - 0.3 * torch.exp(-offset.square() / 18)
                spike = spike + (margin - offset) * slope
            history = 0.9 * history + spike
            if self.spike_trace:
                activation = activation + 0.2 * history.tanh()
        elif history is not None:
            # Read the old history for this tick and accumulate activity for the next.
            history = 0.9 * history + 0.1 * activation.square()
        return activation, (next_x, next_y, history)
