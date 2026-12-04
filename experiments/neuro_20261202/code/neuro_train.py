"""Single-seed benchmarks reusing CTM model, dataset representation and loss."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from models.ctm import ContinuousThoughtMachine
from utils.losses import parity_loss

ROOT = Path(__file__).resolve().parent


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def checkpoint(path, model, optimizer, progress, config):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    progress=progress, config=config, rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state()), temporary)
    temporary.replace(path)


def parity_batch(generator, batch):
    inputs = 2 * torch.randint(2, (batch, 64), generator=generator) - 1
    targets = ((inputs < 0).long().cumsum(1) % 2).long()
    return inputs.float(), targets


@torch.inference_mode()
def evaluate_parity(model, inputs, targets):
    model.eval()
    counts = torch.zeros(64, device="cuda")
    exact = 0
    for start in range(0, len(inputs), 128):
        x, y = inputs[start:start+128].cuda(), targets[start:start+128].cuda()
        pred, cert, _ = model(x)
        choice = pred.reshape(len(x), 64, 2, model.iterations).argmax(2)
        tick = cert[:, 1].argmax(1)
        correct = choice[torch.arange(len(x), device="cuda"), :, tick] == y
        counts += correct.sum(0)
        exact += int(correct.all(1).sum())
    position = (counts / len(inputs)).cpu().tolist()
    return dict(accuracy=sum(position)/64, exact=exact/len(inputs), position=position)


def train_parity(args):
    cfg = dict(iterations=25, d_model=512, d_input=128, heads=4,
               n_synch_out=32, n_synch_action=32, synapse_depth=1,
               memory_length=10, deep_nlms=True, memory_hidden_dims=4,
               do_layernorm_nlm=False, backbone_type="parity_backbone",
               positional_embedding_type="custom-rotational-1d", out_dims=128,
               prediction_reshaper=[64, 2], dropout=0., neuron_select_type="random")
    # Construct/materialize common modules before replacing the neuron to align initial weights.
    model = ContinuousThoughtMachine(**cfg).cuda().eval()
    with torch.no_grad():
        model(torch.ones(1, 64, device="cuda"))
    common_initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                      if not k.startswith("trace_processor.") and k != "start_trace"}
    digest = hashlib.sha256()
    for name, tensor in common_initial.items():
        digest.update(name.encode())
        digest.update(tensor.numpy().tobytes())
    if args.arm != "mlp":
        from models.recurrent_neuron import RecurrentNeuron
        model.trace_processor = RecurrentNeuron(512, rotate=True,
                                               gain_alpha=2. if args.arm == "gain" else 0.,
                                               brf=args.arm == "brf").cuda()
        model.register_parameter("start_trace", None)
    generator = torch.Generator().manual_seed(412)
    validation = parity_batch(torch.Generator().manual_seed(6052), 2048)
    test = parity_batch(torch.Generator().manual_seed(6053), 4096)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.)
    config = dict(task="cumulative_parity64", arm=args.arm, seed=412, steps=args.steps,
                  model=cfg, common_initial_sha256=digest.hexdigest(), batch=64,
                  lr=1e-4, warmup=500, validation_seed=6052, test_seed=6053,
                  selection="validation mean position accuracy", ticks="max certainty")
    save_json(args.out / "config.json", config)
    best = -1.
    started = time.monotonic()
    with (args.out / "progress.jsonl").open("x") as log:
        for step in range(1, args.steps + 1):
            model.train()
            lr_scale = step / 500 if step <= 500 else .5 * (1 + math.cos(math.pi * (step-500) / (args.steps-500)))
            optimizer.param_groups[0]["lr"] = max(1e-7, 1e-4 * lr_scale)
            x, y = parity_batch(generator, 64)
            pred, cert, _ = model(x.cuda())
            loss, _ = parity_loss(pred.reshape(64, 64, 2, 25), cert, y.cuda())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if step <= 2 or step % 1000 == 0:
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step()
            if step == 1 or step % 1000 == 0 or step == args.steps:
                metrics = evaluate_parity(model, *validation)
                row = dict(step=step, loss=float(loss), elapsed=time.monotonic()-started, **metrics)
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps({k: v for k, v in row.items() if k != "position"}), flush=True)
                checkpoint(args.out / "latest.pt", model, optimizer, step, config)
                if metrics["accuracy"] > best:
                    best = metrics["accuracy"]
                    checkpoint(args.out / "best.pt", model, optimizer, step, config)
    final = evaluate_parity(model, *test)
    chosen = torch.load(args.out / "best.pt", weights_only=False, map_location="cuda")
    model.load_state_dict(chosen["model"], strict=True)
    result = dict(final_test=final, best_test=evaluate_parity(model, *test),
                  best_step=chosen["progress"], parameters=sum(p.numel() for p in model.parameters()),
                  elapsed=time.monotonic()-started)
    save_json(args.out / "metrics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["mlp", "oscillator", "brf", "gain"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(412)
    torch.cuda.manual_seed_all(412)
    np.random.seed(412)
    random.seed(412)
    assert args.steps > 500
    train_parity(args)
