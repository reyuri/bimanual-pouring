"""Why a VLA server should compile the prefix and the denoiser separately.

A flow-matching policy calls its action expert once per denoising step, but images and
language never change inside one request. This reduced model shares the structure of the
deployed π0.5 server: the prefix runs once, each layer stores its keys and values, and
every denoising step only processes the action tokens. Random weights, CPU, no downloads.
"""
import argparse
import time

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    """Prefix and suffix use separate weights and meet inside attention, as in π0.5."""

    def __init__(self, width=128, heads=4):
        super().__init__()
        self.heads = heads
        self.qkv = nn.ModuleDict({k: nn.Linear(width, 3*width, bias=False) for k in ("prefix", "suffix")})
        self.out = nn.ModuleDict({k: nn.Linear(width, width, bias=False) for k in ("prefix", "suffix")})
        self.mlp = nn.ModuleDict({k: nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4*width), nn.GELU(),
                                                   nn.Linear(4*width, width)) for k in ("prefix", "suffix")})
        self.norm = nn.ModuleDict({k: nn.LayerNorm(width) for k in ("prefix", "suffix")})
        self.scale = nn.Linear(width, width)  # adaptive scale from the denoising time

    def heads_of(self, x, part):
        b, n, w = x.shape
        q, k, v = self.qkv[part](self.norm[part](x)).chunk(3, -1)
        return [t.view(b, n, self.heads, w//self.heads).transpose(1, 2) for t in (q, k, v)]

    def finish(self, x, attended, part, time=None):
        attended = self.out[part](attended.transpose(1, 2).flatten(2))
        if time is not None:
            attended = attended * (1 + self.scale(time)[:, None])
        x = x + attended
        return x + self.mlp[part](x)

    def prefix(self, x):
        q, k, v = self.heads_of(x, "prefix")
        return self.finish(x, F.scaled_dot_product_attention(q, k, v), "prefix"), (k, v)

    def suffix(self, x, cache, time):
        q, k, v = self.heads_of(x, "suffix")
        k, v = (torch.cat(pair, 2) for pair in zip(cache, (k, v)))
        return self.finish(x, F.scaled_dot_product_attention(q, k, v), "suffix", time)


class Policy(nn.Module):
    def __init__(self, layers=6, width=128, action_dim=16):
        super().__init__()
        self.blocks = nn.ModuleList(Block(width) for _ in range(layers))
        self.action_in, self.action_out = nn.Linear(action_dim, width), nn.Linear(width, action_dim)
        self.time = nn.Linear(1, width)
        self.calls = dict(prefix=0, suffix=0)

    def encode(self, prefix):
        self.calls["prefix"] += 1
        cache = []
        for block in self.blocks:
            prefix, kv = block.prefix(prefix)
            cache.append(kv)
        return cache

    def velocity(self, actions, cache, t):
        self.calls["suffix"] += 1
        time = self.time(torch.full((len(actions), 1), t, dtype=actions.dtype))
        x = self.action_in(actions)
        for block, kv in zip(self.blocks, cache):
            x = block.suffix(x, kv, time)
        return self.action_out(x)

    def sample(self, prefix, noise, steps, cached=True):
        """Euler integration from t=1 (noise) to t=0 (action)."""
        x, cache = noise, self.encode(prefix) if cached else None
        for i in range(steps):
            kv = cache if cached else self.encode(prefix)
            x = x - self.velocity(x, kv, 1 - i/steps) / steps
        return x


@torch.inference_mode()
def compare(steps, prefix_tokens=256, horizon=20, repeats=5):
    torch.manual_seed(0)
    model = Policy().double().eval()
    prefix, noise = torch.randn(1, prefix_tokens, 128).double(), torch.randn(1, horizon, 16).double()
    result = {}
    for cached in (False, True):
        model.calls.update(prefix=0, suffix=0)
        action = model.sample(prefix, noise, steps, cached)
        calls = dict(model.calls)
        spent = []
        for _ in range(repeats):
            start = time.perf_counter()
            model.sample(prefix, noise, steps, cached)
            spent.append(time.perf_counter() - start)
        result[cached] = action, calls, 1000*sorted(spent)[repeats//2]
    return result


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print("steps  prefix calls   time_ms         max |difference|")
    for steps in (10, 4):
        r = compare(steps)
        gap = (r[True][0] - r[False][0]).abs().max().item()
        print(f"{steps:5}  {r[False][1]['prefix']:2} -> {r[True][1]['prefix']}        "
              f"{r[False][2]:6.1f} -> {r[True][2]:5.1f}   {gap:.1e}")


if __name__ == "__main__":
    main()
