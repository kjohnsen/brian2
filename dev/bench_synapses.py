"""Steady-state benchmark: synapse-heavy network across codegen targets.

Usage: CXX=g++ CC=gcc-12 .venv/bin/python dev/bench_synapses.py
Set BRIAN_RUST_NO_SPAN=1 to measure the Rust target without span sessions.
"""

import time

import numpy as np
import brian2 as b2
from brian2 import ms

N_PREE = 2000
N_POST = 2000
P = 0.02
RUN_MS = 200


def build(target_name):
    b2.start_scope()
    b2.prefs.codegen.target = target_name
    G = b2.NeuronGroup(
        N_PREE, "dv/dt = (3.0 - v)/(10*ms) : 1",
        threshold="v>1.5", reset="v=0", refractory=5 * ms, method="euler",
    )
    G.v = np.linspace(0, 2, N_PREE)
    H = b2.NeuronGroup(
        N_POST, "dv/dt = (-v)/(10*ms) : 1",
        threshold="v>1.0", reset="v=0", method="euler",
    )
    S = b2.Synapses(
        G, H,
        "dweight/dt = -weight/(20*ms) : 1 (event-driven)",
        on_pre="v_post += weight; weight *= 0.9",
    )
    b2.seed(1)
    S.connect(p=P)
    S.weight = 0.05
    net = b2.Network(G, H, S)
    net.run(10 * ms)  # warmup (Cython compile, JIT compile)
    return net, S


for target_name in ("rust", "numpy", "cython"):
    net, S = build(target_name)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        net.run(RUN_MS * ms)
        times.append(time.perf_counter() - t0)
    print(
        f"{target_name:7s} steady(median of 3) = {np.median(times):.3f}s "
        f"times={[f'{t:.3f}' for t in times]} synapses={len(S)}"
    )
