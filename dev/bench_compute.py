#!/usr/bin/env python
"""Steady-state benchmark: compute-heavy models across codegen targets.

HH: Hodgkin-Huxley neurons (exp-heavy gating variables, Euler).
COBA: HH neurons driven through conductance-based synapses whose
conductances decay by regular (per-timestep) updates over all
synapses, plus on_pre conductance increments.

Usage: CXX=g++ CC=gcc-12 .venv/bin/python dev/bench_compute.py
Set BRIAN_RUST_FMA=1 to measure the Rust target with FMA fusion on.
"""

import time

import numpy as np
import brian2 as b2
from brian2 import Hz, ms, mV

HH_EQS = """
dv/dt = (I - INa - IK - gl*(v-El))/Cm : volt (unless refractory)
INa = gna*m**3*h*(ENa-v) : amp/metre**2
IK = gk*n**4*(EK-v) : amp/metre**2
I : amp/metre**2
gna : siemens/metre**2
gk : siemens/metre**2
dm/dt = alpha_m*(1-m)-beta_m*m : 1
dh/dt = alpha_h*(1-h)-beta_h*h : 1
dn/dt = alpha_n*(1-n)-beta_n*n : 1
alpha_m = 0.1/mV*(VT-v)/(exp((VT-v)/(9*mV))-1)/ms : Hz
beta_m = 4/ms*exp((VT-v)/(18*mV)) : Hz
alpha_h = 0.07/ms*exp((VT-v)/(20*mV)) : Hz
beta_h = 1/(1+exp((VT-v)/(10*mV)))/ms : Hz
alpha_n = 0.01/mV*(VT-v)/(exp((VT-v)/(9*mV))-1)/ms : Hz
beta_n = 0.125/ms*exp((VT-v)/(80*mV)) : Hz
"""

Cm = 1 * b2.uF / b2.cm**2
gl = 0.3 * b2.mS / b2.cm**2
El, ENa, EK, VT = -54.4 * mV, 50 * mV, -77 * mV, -56.2 * mV


def make_hh(N):
    G = b2.NeuronGroup(
        N, HH_EQS, threshold="v>0*mV", reset="v=-65*mV",
        refractory=2 * ms, method="euler",
    )
    G.I = 10 * b2.uA / b2.cm**2
    G.gna = 120 * b2.mS / b2.cm**2
    G.gk = 36 * b2.mS / b2.cm**2
    G.v = -65 * mV
    G.m, G.h, G.n = 0.05, 0.6, 0.32
    return G


def bench_hh(target):
    b2.start_scope()
    b2.prefs.codegen.target = target
    G = make_hh(5000)
    M = b2.SpikeMonitor(G)
    net = b2.Network(G, M)
    net.run(10 * ms)  # compile/warmup segment
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        net.run(100 * ms)
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), len(M.i)


COBA_EQS = """
dv/dt = (-gl*(v-El) - ge*(v-Ee) - gi*(v-Ei))/Cm : volt (unless refractory)
ge : siemens/metre**2
gi : siemens/metre**2
"""


def bench_coba(target):
    # Conductance-based LIF network (Brian2 textbook COBA form):
    # per-timestep conductance decay over all synapses (regular
    # updates) plus on_pre increments; E and I populations.
    b2.start_scope()
    b2.prefs.codegen.target = target
    b2.seed(42)
    N = 5000
    G = b2.NeuronGroup(
        N, COBA_EQS, threshold="v>-50*mV", reset="v=-65*mV",
        refractory=2 * ms, method="euler",
        namespace={"gl": gl, "El": El, "Ee": 0 * mV, "Ei": -90 * mV, "Cm": Cm},
    )
    G.v = -65 * mV
    E = b2.PoissonGroup(N, rates=20 * Hz)
    I = b2.PoissonGroup(N, rates=20 * Hz)
    SE = b2.Synapses(E, G, "dg/dt = -g/(5*ms) : siemens/metre**2\nw : siemens/metre**2",
                     on_pre="ge_post += w")
    SE.connect(p=0.002)  # ~50k synapses
    SE.w = 0.02 * b2.mS / b2.cm**2
    SI = b2.Synapses(I, G, "dg/dt = -g/(10*ms) : siemens/metre**2\nw : siemens/metre**2",
                     on_pre="gi_post += w")
    SI.connect(p=0.002)
    SI.w = 0.02 * b2.mS / b2.cm**2
    M = b2.SpikeMonitor(G)
    net = b2.Network(G, E, I, SE, SI, M)
    net.run(10 * ms)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        net.run(100 * ms)
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), len(M.i), len(SE) + len(SI)


def main():
    for target in ("rust", "cython", "numpy"):
        t, spikes = bench_hh(target)
        print(f"HH   {target:7s} steady={t:.3f}s spikes={spikes}")
    for target in ("rust", "cython", "numpy"):
        t, spikes, nsyn = bench_coba(target)
        print(f"COBA {target:7s} steady={t:.3f}s spikes={spikes} synapses={nsyn}")


if __name__ == "__main__":
    main()
