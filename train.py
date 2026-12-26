#!/usr/bin/env python3
"""Train the histogram autoencoder and export both predictors for aezip."""
import argparse, ctypes, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D, K, H = 96, 22, 64

def count(path, sizes, limit, stride, cutoff):
    text = np.memmap(path, dtype=np.uint8, mode="r")
    ends = np.array([0, len(text)], dtype=np.uint64)
    if sizes:
        lengths = np.loadtxt(sizes, dtype=np.uint64, ndmin=1)
        ends = np.zeros(len(lengths) + 1, dtype=np.uint64)
        np.cumsum(lengths, out=ends[1:])
    if ends[-1] != len(text) or np.any(ends[1:] <= ends[:-1]):
        raise ValueError("Invalid book boundaries")

    # Pass the mapped text and NumPy output buffers directly to C.
    run = ctypes.CDLL("./count.so").count
    array = np.ctypeslib.ndpointer
    run.argtypes = [array(np.uint8), array(np.uint64)] + [ctypes.c_uint] * 4 + [
        array(np.uint32), array(np.uint64)]
    edges = np.zeros(limit, dtype=np.uint32)
    raw = np.zeros((limit, D), dtype=np.uint64)
    print(f"Counting {len(text):,} bytes", flush=True)
    n = run(text, ends, len(ends) - 1, limit, stride, cutoff, edges, raw)
    if n < 8:
        raise ValueError("Too little text to train on")
    print(f"{n:,} contexts", flush=True)
    return edges[:n], raw[:n]

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(D, 128), nn.SiLU(), nn.Linear(128, 96),
                                    nn.SiLU(), nn.Linear(96, K), nn.Tanh())
        self.expand = nn.Linear(K, H)
        self.read = nn.Linear(H, D)
        self.skip = nn.Linear(K, D, bias=False)

    def codes(self, p, noise=0.):
        x = p.sqrt()
        if noise:
            x = (x + noise * torch.randn_like(x)).clamp_min(0)
        return (self.encode(x) + 1) * 7.5

    def forward(self, p, noise=0.):
        z = self.codes(p, noise)
        # Round to four bits and pass the gradient through the rounding step.
        z = (z + (z.round() - z).detach()) / 7.5 - 1
        return self.read(F.relu(self.expand(z))) + self.skip(z)

def learn(p, weights, steps, batch):
    net = Autoencoder()
    mask = torch.arange(len(p)) % 101 == 7
    validation = p[mask]
    selected = torch.where(~mask)[0]
    with torch.no_grad():
        net.read.bias.copy_(p[0].clamp_min(1e-6).log() * .55)
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.002)
    for step in range(1, steps + 1):
        frac = (step - 1) / steps
        decay = .04 + .96 * math.cos(frac * math.pi / 2) ** 2
        opt.param_groups[0]["lr"] = .004 * min(step / 200., 1.) * decay
        idx = selected[torch.randint(len(selected), (batch,))]
        target = p[idx]
        scores = net(target, .013 * max(0., 1 - frac / .8))
        opt.zero_grad(set_to_none=True)
        loss = -(target * scores.log_softmax(-1)).sum(-1)
        (loss * weights[idx]).mean().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if step in (1, steps) or step % 2048 == 0:
            with torch.no_grad():
                logp = validation.clamp_min(1e-30).log()
                diff = logp - net(validation).log_softmax(-1)
                bits = (validation * diff).sum(-1).mean() / math.log(2)
            print(f"Step {step:5d}   validation KL {bits:.6f} bits", flush=True)
    return net

def pack(values):
    return values[:, ::2] | (values[:, 1::2] << 4)

def ten(counts):
    # Rank the set of ten IDs in 44 bits. Use the other 44 for ten
    # log masses and the mass shared by all remaining characters.
    order = np.argsort(-counts.astype(np.int64), axis=1, kind="stable")
    ids = np.sort(order[:, :10], axis=1)
    top = np.take_along_axis(counts, ids, axis=1)
    total = counts.sum(1, keepdims=True)
    mass = np.column_stack((top, total - top.sum(1, keepdims=True))) / total
    choose = np.array([[math.comb(k, j + 1) for k in range(D)] for j in range(10)],
                      dtype=np.uint64)
    rank = choose[np.arange(10), ids].sum(axis=1)
    relative = -np.log2(np.maximum(1e-14, mass / mass.max(axis=1, keepdims=True)))
    levels = np.rint(relative / .75).clip(0, 15).astype(np.uint8)
    digits = rank[:, None] >> (4 * np.arange(11, dtype=np.uint64))
    return pack(np.column_stack(((digits & 15).astype(np.uint8), levels)))

def matrix(layer):
    return torch.cat((layer.weight.T, layer.bias[None]), 0)

@torch.no_grad()
def export(out, net, raw, edges, support, p, base):
    # Each row holds a three-byte parent, letter, log count and 11-byte code.
    rows = np.empty((len(edges), 16), dtype=np.uint8)
    rows[:, :4] = edges.view(np.uint8).reshape(-1, 4)
    rows[:, 4] = (support.log2() * 4).round().clamp(0, 255).byte().numpy()
    decoder = [matrix(net.expand), matrix(net.read), net.skip.weight.T]
    for name in ("aezip.bin", "ten.bin"):
        path = out / name
        with path.open("wb") as f:
            base.numpy().tofile(f)
            if name == "aezip.bin":
                for tensor in decoder:
                    tensor.numpy().tofile(f)
            for i in range(0, len(edges), 4096):
                sl = slice(i, i + 4096)
                if name == "aezip.bin":
                    rows[sl, 5:] = pack(net.codes(p[sl]).round().byte().numpy())
                else:
                    rows[sl, 5:] = ten(raw[sl])
            rows.tofile(f)
        print(f"{path}   {path.stat().st_size:,} bytes")

def train(args):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(11)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.sizes:
        stride, cutoff, nodes = 96, 5, 995000
    else:
        stride = max(1, math.ceil(args.input.stat().st_size / 32000000))
        cutoff, nodes = 1, 65536
    edges, raw = count(args.input, args.sizes, args.nodes or nodes, stride, cutoff)
    p = torch.from_numpy(raw.astype(np.float32))
    base = (p[0] + .5) / (p[0].sum() + D * .5)
    p.div_(p.sum(-1, keepdim=True))
    support = torch.from_numpy(raw.sum(1).astype(np.float32))
    scale = (support / support.median()).pow(.25).clamp(.5, 5)
    net = learn(p, scale / scale.mean(), args.steps, args.batch)
    torch.save(net.state_dict(), args.out / "net.pt")
    export(args.out, net, raw, edges, support, p, base)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sizes", type=Path)
    parser.add_argument("--nodes", type=int)
    parser.add_argument("--steps", type=int, default=16384)
    parser.add_argument("--batch", type=int, default=2048)
    args = parser.parse_args()
    if args.nodes is not None and not 8 <= args.nodes <= 1 << 24:
        parser.error("Choose between 8 and 16777216 contexts")
    train(args)
