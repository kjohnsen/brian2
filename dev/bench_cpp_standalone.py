#!/usr/bin/env python
"""Head-to-head: multicore cpp_standalone (OpenMP) vs the Rust target.

Builds a canonical 1M-neuron LIF+refractory network (200 ms baked into
the generated binary) with cpp_standalone at a given OpenMP thread
count and times the compiled binary. Compare with:
  .venv/bin/python $TMPDIR/brianrust/par1m.py            (rust, 20ms segs)
  BRIAN_RUST_PARALLEL=1 .venv/bin/python $TMPDIR/brianrust/par1m.py

Usage: CXX=g++ CC=gcc-12 .venv/bin/python dev/bench_cpp_standalone.py OMP_THREADS [N] [T_MS]
"""

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import brian2 as b2

omp = int(sys.argv[1]) if len(sys.argv) > 1 else 1
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
T_MS = float(sys.argv[3]) if len(sys.argv) > 3 else 200.0

proj = Path(f"/tmp/brian_cppstd_omp{omp}_N{N}")
b2.set_device("cpp_standalone", build_on_run=False, directory=str(proj))
if omp > 0:
    b2.prefs.devices.cpp_standalone.openmp_threads = omp

G = b2.NeuronGroup(
    N,
    "dv/dt = (-v + 2.0)/(10*ms) : 1",
    threshold="v>1.5",
    reset="v=0",
    refractory=5 * b2.ms,
    method="euler",
)
G.v = np.linspace(0, 1.4, N)
M = b2.SpikeMonitor(G)
net = b2.Network(G, M)
net.run(T_MS * b2.ms)  # bake duration + generate code (no build yet)

t0 = time.perf_counter()
b2.device.build(directory=str(proj), clean=True, run=False)
print(f"cpp_standalone omp={omp} N={N} build={time.perf_counter() - t0:.1f}s")

binary = proj / "main"
times = []
for _ in range(3):
    t0 = time.perf_counter()
    subprocess.run([str(binary)], check=True, capture_output=True)
    times.append(time.perf_counter() - t0)
print(
    f"cpp_standalone omp={omp} N={N} T={T_MS}ms median={np.median(times):.3f}s "
    f"times={[round(t, 3) for t in times]}"
)
