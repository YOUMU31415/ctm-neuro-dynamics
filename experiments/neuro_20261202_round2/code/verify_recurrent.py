"""Check neuron dynamics and the CTM maze interface on CPU or DCU."""
import sys

import torch

from models.ctm import ContinuousThoughtMachine
from models.recurrent_neuron import RecurrentNeuron
from utils.losses import maze_loss


def check_neurons(device):
    drive = torch.ones(2, 4, device=device)
    leak = RecurrentNeuron(4, rotate=False).to(device)
    off = RecurrentNeuron(4, rotate=True).to(device)
    zero = RecurrentNeuron(4, rotate=True, gain_alpha=0.0).to(device)
    gated = RecurrentNeuron(4, rotate=True, gain_alpha=2.0).to(device)
    modules = (leak, off, zero, gated)
    states = [m.initial_state(drive) for m in modules]
    coeffs = [m.coefficients() for m in modules]

    for tick in range(8):
        old_states = states
        activity, states = zip(*(m(drive, state, c) for m, state, c in zip(modules, states, coeffs)))
        torch.testing.assert_close(activity[1], activity[2], atol=0, rtol=0)
        torch.testing.assert_close(states[1], states[2], atol=0, rtol=0)
        assert not states[0][1].count_nonzero()
        assert states[1][2] is None
        assert (states[3][2] >= 0).all()
        if tick == 0:
            torch.testing.assert_close(activity[1], activity[3], atol=0, rtol=0)
            torch.testing.assert_close(states[3][2], 0.1 * activity[3].square())
        if tick == 1:
            old_x, old_y, old_q = old_states[3]
            c, s = coeffs[3]
            torch.testing.assert_close(states[3][0], c * old_x - s * old_y + 0.2 * drive / (1 + 2 * old_q))
            assert (activity[3] < activity[1]).all()
            assert states[1][1].count_nonzero()
    for m, state, c in zip(modules, states, coeffs):
        for _ in range(24):
            _, next_state = m(torch.zeros_like(drive), state, c)
            old_norm_squared = state[0].square() + state[1].square()
            new_norm_squared = next_state[0].square() + next_state[1].square()
            torch.testing.assert_close(new_norm_squared, 0.8 ** 2 * old_norm_squared, atol=1e-8, rtol=1e-5)
            state = next_state
    zeros = torch.zeros_like(drive)
    _, state = gated(zeros, (zeros, zeros, drive), coeffs[3])
    torch.testing.assert_close(state[2], 0.9 * drive)


def check_model(device, dynamics, alpha):
    batch, ticks, width, route = 2, 4, 16, 8
    model = ContinuousThoughtMachine(
        iterations=ticks, d_model=width, d_input=16, heads=2, n_synch_out=8, n_synch_action=4,
        synapse_depth=1, memory_length=4, deep_nlms=True, memory_hidden_dims=8,
        do_layernorm_nlm=False, backbone_type="resnet18-1", positional_embedding_type="none",
        out_dims=route * 5, prediction_reshaper=[route, 5], neuron_select_type="first-last",
        neuron_dynamics=dynamics, gain_alpha=alpha,
    ).to(device)
    x = torch.rand(batch, 3, 15, 15, device=device)
    model.eval()
    with torch.no_grad():
        pred, cert, (out, action), pre, post, attention = model(x, track=True)
        assert pred.shape == (batch, route * 5, ticks)
        assert cert.shape == (batch, 2, ticks)
        assert out.shape == (ticks, batch, 36) and action.shape == (ticks, batch, 10)
        assert pre.shape == post.shape == (ticks, batch, width)
        assert attention.shape[:4] == (ticks, batch, 2, 1)
        changed = x.clone()
        changed[1] = 1 - changed[1]
        changed_pred, changed_cert, changed_out = model(changed)
        torch.testing.assert_close(changed_pred[0], pred[0])
        torch.testing.assert_close(changed_cert[0], cert[0])
        torch.testing.assert_close(changed_out[0], torch.from_numpy(out[-1, 0]).to(device))
        reset_pred, reset_cert, _ = model(x)
        torch.testing.assert_close(reset_pred, pred, atol=0, rtol=0)
        torch.testing.assert_close(reset_cert, cert, atol=0, rtol=0)

    model.train()
    pred, cert, _ = model(x)
    target = torch.randint(0, 5, (batch, route), device=device)
    loss, _, _ = maze_loss(pred.reshape(batch, route, 5, ticks), cert, target)
    assert torch.isfinite(loss)
    loss.backward()
    for p in model.trace_processor.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.count_nonzero()
    print(f"PASS {device} {dynamics} alpha={alpha}: forward, backward, reset, isolation, both sync paths", flush=True)


def check_brf(device):
    brf = RecurrentNeuron(4, rotate=True, brf=True).to(device)
    oscillator = RecurrentNeuron(4, rotate=True).to(device)
    zeros = torch.zeros(2, 4, device=device)
    drive = (zeros + 2).requires_grad_()
    c = brf.coefficients()
    activity, (x, y, q) = brf(drive, brf.initial_state(zeros), c)
    control, _ = oscillator(drive, oscillator.initial_state(zeros), oscillator.coefficients())
    torch.testing.assert_close(activity, control, atol=0, rtol=0)
    torch.testing.assert_close(q, torch.ones_like(q), atol=0, rtol=0)
    assert torch.autograd.grad(q.sum(), drive)[0].abs().min() > 0

    _, (_, _, blocked) = brf(drive, (zeros, zeros, q), c)
    torch.testing.assert_close(blocked, 0.9 * q)
    _, (damped_x, damped_y, decayed_q) = brf(zeros, (x, y, q), c)
    _, (plain_x, plain_y, _) = oscillator(zeros, (x, y, None), oscillator.coefficients())
    torch.testing.assert_close(damped_x, (-0.1 * q).exp() * plain_x)
    torch.testing.assert_close(damped_y, (-0.1 * q).exp() * plain_y)
    torch.testing.assert_close(decayed_q, 0.9 * q)
    trace = RecurrentNeuron(4, rotate=True, brf=True, spike_trace=True).to(device)
    state = brf.initial_state(zeros)
    trace_state = trace.initial_state(zeros)
    for current in (zeros, drive, zeros, drive, zeros):
        activity, state = brf(current, state, c)
        traced, trace_state = trace(current, trace_state, trace.coefficients())
        torch.testing.assert_close(trace_state, state, atol=0, rtol=0)
        torch.testing.assert_close(traced, activity + 0.2 * state[2].tanh(), atol=0, rtol=0)
    for strength in (0.0, 0.025):
        weak = RecurrentNeuron(4, rotate=True, brf=True, brf_reset=strength).to(device)
        _, (weak_x, weak_y, weak_q) = weak(zeros, (x, y, q), weak.coefficients())
        torch.testing.assert_close(weak_x, (-strength * q).exp() * plain_x)
        torch.testing.assert_close(weak_y, (-strength * q).exp() * plain_y)
        torch.testing.assert_close(weak_q, 0.9 * q)
    print(f"PASS {device}: BRF spikes, surrogate gradients, refractory threshold, smooth reset, and spike trace", flush=True)


if __name__ == "__main__":
    device = torch.device(sys.argv[1])
    torch.set_num_threads(2)
    torch.manual_seed(412)
    check_neurons(device)
    check_brf(device)
    print(f"PASS {device}: leak, rotation, decay, zero gate, and delayed gain control", flush=True)
    for dynamics, alpha in (("mlp", 0.0), ("leak", 0.0), ("oscillator", 0.0), ("oscillator", 2.0), ("brf", 0.0), ("brf_trace", 0.0)):
        check_model(device, dynamics, alpha)
