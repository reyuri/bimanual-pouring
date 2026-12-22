"""Count how often a layer runs forward when gradient checkpointing is nested.

Checkpointing trades compute for memory: activations are dropped and rebuilt during the
backward pass. If the whole network is checkpointed and each layer is checkpointed again,
the outer rebuild runs every layer, and each inner rebuild runs it once more.
"""
import argparse

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class Layer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width), nn.GELU(), nn.Linear(2*width, width))
        self.forwards = 0

    def forward(self, x):
        self.forwards += 1
        return x + self.net(x)


class Network(nn.Module):
    def __init__(self, layers=18, width=32, inner=18, outer=False):
        super().__init__()
        self.layers = nn.ModuleList(Layer(width) for _ in range(layers))
        self.norm = nn.LayerNorm(width)  # inside the outer checkpoint, like the final RMSNorm in π0.5
        self.inner, self.outer = inner, outer

    def body(self, x):
        for i, layer in enumerate(self.layers):
            x = checkpoint(layer, x, use_reentrant=False) if i < self.inner else layer(x)
        return self.norm(x)

    def forward(self, x):
        return checkpoint(self.body, x, use_reentrant=False) if self.outer else self.body(x)


def run(inner, outer, micro=32, accumulate=1):
    """One optimizer update over 32 samples. Returns forward counts and the gradient."""
    torch.manual_seed(0)
    net = Network(inner=inner, outer=outer).double()
    data = torch.randn(32, 32, dtype=torch.double)
    for part in data.split(micro):
        (net(part).square().mean() / accumulate).backward()
    gradient = torch.cat([p.grad.flatten() for p in net.parameters()])
    per_sample = [layer.forwards // accumulate for layer in (net.layers[0], net.layers[-1])]
    return per_sample, gradient


CASES = [("outer + 18 layers", 18, True, 32, 1), ("18 layers", 18, False, 32, 1), ("first 14 layers", 14, False, 32, 1),
         ("none, 8 x 4 accumulation", 0, False, 8, 4)]


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    _, reference = run(0, False)
    print("checkpointing              first layer  last layer  gradient gap")
    for name, inner, outer, micro, accumulate in CASES:
        counts, gradient = run(inner, outer, micro, accumulate)
        print(f"{name:26} {counts[0]:5}x {counts[1]:10}x      {(gradient-reference).abs().max().item():.0e}")


if __name__ == "__main__":
    main()
