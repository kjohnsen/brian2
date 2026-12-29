#!/usr/bin/env python
"""Benchmark the Rust runtime target against the Cython and numpy targets.

Measures, per target:
  * first run segment (includes any per-model compilation),
  * second run segment (steady state, compilation cached),
on a deterministic LIF network, and end-to-end wall time of a fresh
subprocess running a small script (the Cython target recompiles there
because the equation embeds a per-invocation constant).

Run from the project root with the project venv activated:
    python dev/bench_rust_target.py
"""

import subprocess
import sys
import time

import numpy as np

import brian2 as b2
from brian2 import ms

N_NEURONS = 10000
SEGMENT = 200 * ms
N_SEGMENTS = 3


def steady_benchmark(target):
    b2.start_scope()
    b2.prefs.codegen.target = target
    G = b2.NeuronGroup(
        N_NEURONS,
        "dv/dt = (-v + 2.0)/(10*ms) : 1",
        threshold="v>1.5",
        reset="v=0",
        refractory=5 * ms,
        method="euler",
    )
    G.v = np.linspace(0, 2, N_NEURONS)
    M = b2.SpikeMonitor(G)
    net = b2.Network(G, M)
    times = []
    for _ in range(N_SEGMENTS):
        t0 = time.perf_counter()
        net.run(SEGMENT)
        times.append(time.perf_counter() - t0)
    print(
        f"{target:7s} first={times[0]:7.3f}s steady(median of rest)="
        f"{np.median(times[1:]):7.3f}s spikes={len(M.i)}"
    )
    return times


SCRIPT = """
import sys, time
import numpy as np
import brian2 as b2
from brian2 import ms
t0 = time.perf_counter()
b2.prefs.codegen.target = sys.argv[1]
thr = float(sys.argv[2])
G = b2.NeuronGroup(2000, "dv/dt = (-v + 2.0)/(10*ms) : 1",
                   threshold=f"v>{thr}", reset="v=0", refractory=5*ms,
                   method="euler")
G.v = np.linspace(0, 2, 2000)
M = b2.SpikeMonitor(G)
b2.Network(G, M).run(200*ms)
print(f"spikes={len(M.i)} wall={time.perf_counter()-t0:.3f}s")
"""


def end_to_end(target, tag):
    start = time.perf_counter()
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT, target, str(tag)],
        capture_output=True,
        text=True,
        check=True,
    )
    wall = time.perf_counter() - start
    print(f"{target:7s} end-to-end (fresh process): {wall:7.3f}s  [{out.stdout.strip()}]")


def big_benchmark(target):
    b2.start_scope()
    b2.prefs.codegen.target = target
    G = b2.NeuronGroup(
        100000,
        "dv/dt = (-v + 2.0)/(10*ms) : 1",
        threshold="v>1.5",
        reset="v=0",
        refractory=5 * ms,
        method="euler",
    )
    G.v = np.linspace(0, 2, 100000)
    M = b2.SpikeMonitor(G)
    net = b2.Network(G, M)
    net.run(20 * ms)  # warm/compile
    t0 = time.perf_counter()
    net.run(20 * ms)
    print(f"{target:7s} steady 20ms N=100000: {time.perf_counter()-t0:7.3f}s spikes={len(M.i)}")


if __name__ == "__main__":
    print(f"steady-state benchmark: N={N_NEURONS}, segments of {SEGMENT} x {N_SEGMENTS}")
    for target in ["rust", "cython", "numpy"]:
        steady_benchmark(target)
    print("\nlarge-N steady-state:")
    for target in ["rust", "cython", "numpy"]:
        big_benchmark(target)
    print("\nend-to-end fresh-process (unique threshold forces Cython recompile):")
    # Same threshold for every target, but unique to this invocation so the
    # Cython target cannot hit its on-disk compile cache.
    thr = 1.5 + (time.time() % 1000) * 1e-6
    for target in ["rust", "cython", "numpy"]:
        end_to_end(target, thr)
