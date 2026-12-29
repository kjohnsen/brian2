#!/usr/bin/env python
"""Benchmark the Cleo all-optical control tutorial across codegen targets.

Replicates https://cleosim.readthedocs.io/latest/tutorials/all_optical.html
(200 LIF neurons, GCaMP6f imaging scope, vfChrimson opsin, 2P laser driven
by a LatencyIOProcessor at 1 ms sample period, dt = 0.5 ms, 1000 ms run),
minus the plotting cells. Each target is run twice (compile/warmup, then
timed steady-state) with identical seeds; spike trains and fluorescence
traces are compared across targets.

Usage: CXX=g++ CC=gcc-12 .venv/bin/python dev/bench_cleo.py [--fastmath]
"""

import sys
import time

import numpy as np
import brian2.only as b2
import cleo
from cleo import opto, imaging, light
from cleo.ioproc import LatencyIOProcessor


def build_and_run(target, tmax_ms=1000, n_neurons=200):
    b2.start_scope()
    b2.prefs.codegen.target = target
    b2.defaultclock.dt = 0.5 * b2.ms

    rng = np.random.default_rng(18010630)
    cleo.utilities.set_seed(18501224)

    ng = b2.NeuronGroup(
        n_neurons,
        """dv/dt = (-(v - E_L) + Rm*Iopto) / tau_m : volt
        Iopto : amp""",
        threshold="v > -50*mV",
        reset="v=E_L",
        namespace={
            "tau_m": 20 * b2.ms,
            "Rm": 500 * b2.Mohm,
            "E_L": -70 * b2.mV,
        },
    )
    ng.v = -70 * b2.mV
    cleo.coords.assign_coords_rand_rect_prism(ng, [-0.2, 0.2], [-0.2, 0.2], [0, 0.4])
    sim = cleo.CLSimulator(b2.Network(ng))

    scope = imaging.Scope(
        focus_depth=100 * b2.um,
        img_width=500 * b2.um,
        sensor=imaging.gcamp6f(),
    )
    expr_level_gen = lambda n: rng.lognormal(0, 0.2, n)  # noqa: E731
    sim.inject(scope, ng, rho_rel_generator=expr_level_gen)
    sim.inject(
        scope,
        ng,
        focus_depth=200 * b2.um,
        soma_radius=5 * b2.um,
        rho_rel_generator=expr_level_gen,
    )

    i_targets, noise_focus_factor, _ = scope.target_neurons_in_plane(
        ng, focus_depth=300 * b2.um, soma_radius=5 * b2.um
    )
    std_noise = (
        scope.sensor.sigma_noise * noise_focus_factor * rng.normal(1, 0.2, len(i_targets))
    )
    sim.inject(
        scope,
        ng,
        focus_depth=None,
        i_targets=i_targets,
        sigma_noise=std_noise,
        rho_rel_generator=expr_level_gen,
    )
    scope.inject_sensor_for_targets()

    opsin = opto.vfchrimson_4s()
    sim.inject(opsin, ng)

    laser = light.tp_light_from_scope(scope, wavelength=1060 * b2.nmeter, name="laser")
    sim.inject(laser, ng)

    i_all_targets = scope.i_targets_for_neuron_group(ng)
    smon = b2.SpikeMonitor(ng, record=i_all_targets)
    sim.network.add(smon)

    amplitude = 50 * b2.mwatt
    pulse_width = 4 * b2.ms
    t_interpulse = 20 * b2.ms
    num_pulses = np.arange(1, scope.n + 1)
    t_interpulse_arr = t_interpulse * num_pulses

    class IOProc(LatencyIOProcessor):
        def process(self, state_dict, t):
            t_in_cycle = t % t_interpulse
            on = (
                (0 <= t_in_cycle)
                & (t_in_cycle < pulse_width)
                & (t < t_interpulse_arr)
            )
            return {"laser": on * amplitude}, t

    sim.set_io_processor(IOProc(sample_period=1 * b2.ms))
    sim.reset()

    t0 = time.perf_counter()
    sim.run(tmax_ms * b2.ms)
    wall = time.perf_counter() - t0

    dff = np.array(scope.dFF) if scope.dFF is not None else None
    return {
        "wall": wall,
        "spike_i": np.asarray(smon.i),
        "spike_t": np.asarray(smon.t) / b2.ms,
        "dff": dff,
        "n_targets": len(i_all_targets),
    }


def main():
    targets = ["cython", "numpy", "rust"]
    results = {}
    for tgt in targets:
        # warmup (includes codegen compile for cython) then timed run
        build_and_run(tgt)
        r = build_and_run(tgt)
        results[tgt] = r
        print(
            f"{tgt:8s} steady={r['wall']:.3f}s spikes={len(r['spike_i'])} "
            f"targets={r['n_targets']} dFF_shape={None if r['dff'] is None else r['dff'].shape}"
        )

    base = results["cython"]
    for tgt in ("numpy", "rust"):
        r = results[tgt]
        same_spikes = np.array_equal(r["spike_i"], base["spike_i"]) and np.array_equal(
            r["spike_t"], base["spike_t"]
        )
        print(f"{tgt} vs cython: spikes identical={same_spikes} "
              f"(counts {len(r['spike_i'])} vs {len(base['spike_i'])})")
        if r["dff"] is not None and base["dff"] is not None and r["dff"].shape == base["dff"].shape:
            d = np.abs(r["dff"] - base["dff"])
            print(f"{tgt} vs cython: dFF max abs diff={d.max():.3e} identical={np.array_equal(r['dff'], base['dff'])}")


if __name__ == "__main__":
    main()
