"""Tests for the Rust runtime target (`prefs.codegen.target = "rust"`).

The Rust target executes Brian2's operations with a pre-compiled Rust
extension (bytecode VM with an in-process Cranelift JIT); it generates
and compiles no model source files.
These tests pin its contract:

* bit-exact agreement with the Cython target compiled with strict IEEE
  floating point (``-ffp-contract=off``, no ``-ffast-math``);
* only ULP-level differences against Brian2's default Cython build, which
  uses ``-ffast-math`` (FMA contraction etc.);
* seeded stochastic runs draw from the device's shared rand/randn buffers,
  in the same order as the Cython target;
* operations the VM does not support fall back to the numpy target.

Run with:  python -m pytest brian2/tests/test_rust_target.py -v
Requires the extension built by ``dev/build_rust_rt.sh``.
"""

import sys
from contextlib import contextmanager

import numpy as np
import pytest

pytest.importorskip("brian2._rustrt", reason="Rust extension not built")

import brian2 as b2
from brian2 import ms
from brian2.codegen.runtime.numpy_rt.numpy_rt import NumpyCodeObject
from brian2.codegen.runtime.rust_rt.rust_rt import RustCodeObject

STRICT_CYTHON_ARGS = ["-w", "-O3", "-march=native", "-std=c++17", "-ffp-contract=off"]
requires_strict_cython = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="strict-IEEE flags only defined for Linux GCC/Clang here",
)


@contextmanager
def target(name, strict=False):
    old_target = b2.prefs.codegen.target
    old_args = b2.prefs.codegen.cpp.extra_compile_args
    b2.start_scope()
    b2.prefs.codegen.target = name
    if strict:
        b2.prefs.codegen.cpp.extra_compile_args = STRICT_CYTHON_ARGS
    try:
        yield
    finally:
        b2.prefs.codegen.target = old_target
        b2.prefs.codegen.cpp.extra_compile_args = old_args


def lif_model(target_name, strict=False, **group_kwds):
    with target(target_name, strict=strict):
        eqs = group_kwds.pop("eqs", "dv/dt = (-v + 2.0)/(10*ms) : 1")
        G = b2.NeuronGroup(
            100, eqs, threshold="v>1.5", reset="v=0", refractory=5 * ms,
            method=group_kwds.pop("method", "euler"), **group_kwds,
        )
        G.v = np.linspace(0, 2, 100)
        M = b2.SpikeMonitor(G)
        S = b2.StateMonitor(G, "v", record=[0, 50, 99])
        net = b2.Network(G, M, S)
        net.run(100 * ms)
        return (
            np.asarray(M.i), np.asarray(M.t), np.asarray(S.v), np.asarray(S.t),
            type(G.state_updater.codeobj),
        )


def test_rust_target_registered():
    assert RustCodeObject.class_name == "rust"
    assert RustCodeObject.is_available()
    assert RustCodeObject.supports_template("stateupdate")
    assert RustCodeObject.supports_template("synapses")
    assert RustCodeObject.supports_template("synapses_push_spikes")


@requires_strict_cython
def test_deterministic_bit_exact_vs_strict_cython():
    ri, rt, rv, rst, rcls = lif_model("rust")
    ci, ct, cv, cst, _ = lif_model("cython", strict=True)
    assert rcls is RustCodeObject
    assert len(ri) > 0
    assert np.array_equal(ri, ci)
    assert np.array_equal(rt, ct)
    assert np.array_equal(rv, cv)
    assert np.array_equal(rst, cst)


def test_default_cython_agrees_to_ulp():
    # Brian2's default Cython build uses -ffast-math; expect identical
    # spike trains and ULP-level voltage differences, not bit equality.
    ri, rt, rv, _, _ = lif_model("rust")
    ci, ct, cv, _, _ = lif_model("cython")
    assert np.array_equal(ri, ci)
    assert np.array_equal(rt, ct)
    np.testing.assert_allclose(rv, cv, rtol=0, atol=1e-12)


def stochastic_model(target_name, strict=False):
    with target(target_name, strict=strict):
        G = b2.NeuronGroup(
            50,
            "dv/dt = (randn()*2.0 - v/10)/(10*ms) : 1",
            threshold="v > 0.8 and rand() < 0.5",
            reset="v = -0.5",
            method="euler",
        )
        G.v = 0.0
        M = b2.SpikeMonitor(G)
        S = b2.StateMonitor(G, "v", record=[0, 1, 2])
        net = b2.Network(G, M, S)
        b2.seed(42)
        net.run(200 * ms)
        return np.asarray(M.i), np.asarray(M.t), np.asarray(S.v)


@requires_strict_cython
def test_stochastic_seeded_bit_exact_vs_strict_cython():
    ri, rt, rv = stochastic_model("rust")
    ci, ct, cv = stochastic_model("cython", strict=True)
    assert len(ri) > 0  # the rand() threshold path really spiked
    assert np.array_equal(ri, ci)
    assert np.array_equal(rt, ct)
    assert np.array_equal(rv, cv)


@requires_strict_cython
@pytest.mark.parametrize("method", ["rk4", "exponential_euler"])
def test_other_integrators_bit_exact(method):
    eqs = """
    dv/dt = (-v + 0.5*sin(2*pi*t/(20*ms)))/(10*ms) : 1
    dw/dt = (-w + v)/(5*ms) : 1
    """

    def build(target_name, strict=False):
        with target(target_name, strict=strict):
            G = b2.NeuronGroup(
                30, eqs, threshold="v>0.8", reset="v=0; w=0", method=method
            )
            G.v = np.linspace(0, 1, 30)
            G.w = 0.2
            M = b2.SpikeMonitor(G)
            S = b2.StateMonitor(G, ["v", "w"], record=[0, 29])
            b2.Network(G, M, S).run(100 * ms)
            return (
                np.asarray(M.i), np.asarray(M.t),
                np.asarray(S.v), np.asarray(S.w),
            )

    ri, rt, rv, rw = build("rust")
    ci, ct, cv, cw = build("cython", strict=True)
    assert np.array_equal(ri, ci)
    assert np.array_equal(rt, ct)
    assert np.array_equal(rv, cv)
    assert np.array_equal(rw, cw)


@requires_strict_cython
def test_timedarray_bit_exact():
    def build(target_name, strict=False):
        with target(target_name, strict=strict):
            ta1 = b2.TimedArray(np.sin(np.arange(200)) * 0.5 + 0.6, dt=ms)
            ta2 = b2.TimedArray(
                np.tile(np.linspace(0, 1, 40)[:, None], (1, 20)), dt=5 * ms
            )
            eqs = """
            dv/dt = (-v + u1 + u2)/(10*ms) : 1
            u1 = ta1(t) : 1 (constant over dt)
            u2 = ta2(t, i) : 1 (constant over dt)
            """
            G = b2.NeuronGroup(
                20, eqs, threshold="v>1.2", reset="v=0", method="euler"
            )
            G.v = 0.1
            M = b2.SpikeMonitor(G)
            S = b2.StateMonitor(G, "v", record=True)
            b2.Network(G, M, S).run(50 * ms)
            return np.asarray(M.i), np.asarray(M.t), np.asarray(S.v)

    ri, rt, rv = build("rust")
    ci, ct, cv = build("cython", strict=True)
    assert np.array_equal(ri, ci)
    assert np.array_equal(rt, ct)
    assert np.array_equal(rv, cv)


@requires_strict_cython
def test_subgroup_monitor_bit_exact():
    def build(target_name, strict=False):
        with target(target_name, strict=strict):
            eqs = """
            dv/dt = (-v + 0.5*sin(2*pi*t/(20*ms)))/(10*ms) : 1
            dw/dt = (-w + v)/(5*ms) : 1
            """
            G = b2.NeuronGroup(
                30, eqs, threshold="v>0.8", reset="v=0; w=0", method="euler"
            )
            G.v = np.linspace(0, 1, 30)
            G.w = 0.2
            grp = G[5:22]
            M = b2.SpikeMonitor(grp)
            S = b2.StateMonitor(grp, ["v", "w"], record=[0, 16])
            b2.Network(G, grp, M, S).run(100 * ms)
            return (
                np.asarray(M.i), np.asarray(M.t),
                np.asarray(S.v), np.asarray(S.w),
            )

    ri, rt, rv, rw = build("rust")
    ci, ct, cv, cw = build("cython", strict=True)
    assert np.array_equal(ri, ci)
    assert np.array_equal(rt, ct)
    assert np.array_equal(rv, cv)
    assert np.array_equal(rw, cw)


def _poisson_model(target_name):
    with target(target_name):
        G = b2.NeuronGroup(
            20,
            """
            dv/dt = (poisson(10) - v/10)/(10*ms) : 1
            s : 1
            """,
            threshold="v>2",
            reset="v=0",
            method="euler",
        )
        G.v = 0.0
        G.s = 0.0
        M = b2.SpikeMonitor(G)
        # run_regularly abstract code uses the stateupdate template, which
        # the VM does implement
        G.run_regularly("s += 1", dt=10 * ms)
        net = b2.Network(G, M)
        b2.seed(7)
        net.run(100 * ms)
        return (
            np.asarray(M.i), np.asarray(M.t), np.asarray(G.s).copy(),
            type(G.state_updater.codeobj), type(G.thresholder["spike"].codeobj),
        )


def test_unsupported_function_falls_back_per_operation():
    # poisson() is not implemented by the VM: the state updater must fall
    # back to numpy while threshold/reset stay on the VM, giving identical
    # results to the pure numpy target.
    ri, rt, rs, rsu, _ = _poisson_model("rust")
    ni, nt, ns, _, _ = _poisson_model("numpy")
    assert rsu is NumpyCodeObject
    assert np.array_equal(ri, ni)
    assert np.array_equal(rt, nt)
    assert np.array_equal(rs, ns)
    assert np.all(rs == 10)  # run_regularly ticked every 10 ms for 100 ms


@requires_strict_cython
def test_vec2_odd_n_bit_exact_vs_strict_cython():
    # Odd N exercises the vec2 kernel's scalar tail element.
    def build(target_name, strict=False):
        with target(target_name, strict=strict):
            G = b2.NeuronGroup(
                101, "dv/dt = (-v + 2.0)/(10*ms) : 1\nw : 1",
                threshold="v>1.5", reset="v=0", refractory=5 * ms, method="rk4",
            )
            G.v = np.linspace(0, 2, 101)
            M = b2.SpikeMonitor(G)
            S = b2.StateMonitor(G, "v", record=True)
            net = b2.Network(G, M, S)
            net.run(20 * ms)
            return np.asarray(M.i), np.asarray(M.t), np.asarray(S.v)

    ri, rt, rv = build("rust")
    ci, ct, cv = build("cython", strict=True)
    assert len(ri) > 0
    assert np.array_equal(ri, ci)
    assert np.array_equal(rt, ct)
    assert np.array_equal(rv, cv)


def test_vec2_matches_scalar(monkeypatch):
    # Vec2 on/off must be bit-identical (the toggle is read per execute).
    def build():
        with target("rust"):
            G = b2.NeuronGroup(
                1000, "dv/dt = (-v*(v-0.5)*(v-1.0))/(10*ms) : 1\n"
                "dw/dt = (v - w)/(5*ms) : 1",
                threshold="v>1.5", reset="v=0", refractory=5 * ms, method="rk4",
            )
            G.v = np.linspace(0, 2, 1000)
            M = b2.SpikeMonitor(G)
            net = b2.Network(G, M)
            net.run(20 * ms)
            return np.asarray(M.i), np.asarray(M.t), np.asarray(G.v).copy()

    monkeypatch.delenv("BRIAN_RUST_NO_VEC2", raising=False)
    on = build()
    monkeypatch.setenv("BRIAN_RUST_NO_VEC2", "1")
    off = build()
    for a, b in zip(on, off):
        assert np.array_equal(a, b)


@requires_strict_cython
def test_large_n_parallel_bit_exact(monkeypatch):
    # N above the parallel-dispatch threshold: disjoint domain chunks run
    # on worker threads; results must stay bit-identical to Cython.
    monkeypatch.setenv("BRIAN_RUST_PARALLEL", "1")
    def build(target_name, strict=False):
        with target(target_name, strict=strict):
            G = b2.NeuronGroup(
                30000,
                "dv/dt = (-v + 2.0)/(10*ms) : 1",
                threshold="v>1.5",
                reset="v=0",
                refractory=5 * ms,
            )
            G.v = np.linspace(0, 2, 30000)
            M = b2.SpikeMonitor(G)
            S = b2.StateMonitor(G, "v", record=[0, 12345, 29999])
            net = b2.Network(G, M, S)
            net.run(100 * ms)
            return np.asarray(M.i), np.asarray(M.t), np.asarray(S.v)

    ri, rt, rv = build("rust")
    ci, ct, cv = build("cython", strict=True)
    assert len(ri) > 0
    assert np.array_equal(ri, ci)
    assert np.array_equal(rt, ct)
    assert np.array_equal(rv, cv)


@requires_strict_cython
def test_int_mod_and_ceil_floor_semantics():
    # Integer % is Euclidean (((a%b)+b)%b) in the Cython generator, and
    # ceil/floor return float (libm) there — not truncating rem / int.
    def build(target_name, strict=False):
        with target(target_name, strict=strict):
            G = b2.NeuronGroup(
                4,
                """
                dv/dt = -v/(1000*ms) : 1
                k : integer
                m : integer
                x : 1
                y : 1
                """,
                threshold="False",
                method="euler",
            )
            G.v = [-7.5, -1.2, 3.7, 0.0]
            G.run_regularly("k = int(v) % 3", dt=1 * ms)
            G.run_regularly("m = int(v) % -3", dt=1 * ms)
            G.run_regularly("x = ceil(v) + floor(v)", dt=1 * ms)
            G.run_regularly("y = ceil(1e20)", dt=1 * ms)
            net = b2.Network(G)
            net.run(3 * ms)
            return (
                np.asarray(G.k).copy(),
                np.asarray(G.m).copy(),
                np.asarray(G.x).copy(),
                np.asarray(G.y).copy(),
            )

    rk, rm, rx, ry = build("rust")
    ck, cm, cx, cy = build("cython", strict=True)
    assert np.array_equal(rk, ck)
    assert np.array_equal(rm, cm)
    assert np.array_equal(rx, cx)
    assert np.array_equal(ry, cy)
    # int(-7.5) % 3 == 2 (Euclidean; truncating rem would give -1),
    # ceil(1e20) stays 1e20 (no i64 saturation)
    assert rk[0] == 2
    assert rm[0] == -1
    assert ry[0] == 1e20


@requires_strict_cython
def test_timedarray_mutation_between_segments():
    # In-place mutation of a TimedArray's (contiguous float64) values
    # between run segments must be visible to the next segment.
    def build(target_name, strict=False):
        with target(target_name, strict=strict):
            ta = b2.TimedArray(np.zeros(300), dt=ms)
            G = b2.NeuronGroup(
                5,
                "dv/dt = ta(t)/(1*ms) : 1",
                threshold="v>1e9",
                method="euler",
            )
            S = b2.StateMonitor(G, "v", record=True)
            net = b2.Network(G, S)
            net.run(10 * ms)
            ta.values[:] = 1.0
            net.run(10 * ms)
            return np.asarray(S.v)

    rv = build("rust")
    cv = build("cython", strict=True)
    assert np.array_equal(rv, cv)
    assert rv[-1, -1] > rv[-1, 10]  # second segment actually integrated ta==1


def _synapse_model(target_name, strict=False, on_pre=None, seed=None):
    with target(target_name, strict=strict):
        from brian2.devices.device import get_device

        G = b2.NeuronGroup(
            8, "dv/dt = (3.0 - v)/(10*ms) : 1\nw : 1",
            threshold="v>1.5", reset="v=0", refractory=5 * ms, method="euler",
        )
        G.v = np.linspace(0, 2, 8)
        H = b2.NeuronGroup(
            8, "dv/dt = (-v)/(10*ms) : 1",
            threshold="v>0.35", reset="v=0", method="euler",
        )
        S = b2.Synapses(
            G, H,
            "dweight/dt = -weight/(20*ms) : 1 (event-driven)\n"
            "dfacil/dt = -facil/(5*ms) : 1",
            on_pre=on_pre or "v_post += weight; weight *= 0.9; facil = v_pre * 0.5",
            on_post="weight += 0.05",
            delay=0.3 * ms,
        )
        # Two synapses onto the same post neuron from one pre spike
        # exercise accumulation order.
        S.connect(i=[0, 0, 1, 2, 2, 3], j=[1, 1, 2, 3, 4, 0])
        S.weight = np.linspace(0.1, 0.6, len(S))
        MH = b2.SpikeMonitor(H)
        SM = b2.StateMonitor(H, "v", record=True)
        SW = b2.StateMonitor(S, "weight", record=True)
        net = b2.Network(G, H, S, MH, SM, SW)
        if seed is not None:
            b2.seed(seed)
        net.run(100 * ms)
        syn_classes = {
            type(o.codeobj).__name__
            for o in S.contained_objects
            if getattr(o, "codeobj", None) is not None
        }
        span_active = getattr(get_device(), "_rust_span_session", None) is not None
        return (
            np.asarray(MH.i), np.asarray(MH.t), np.asarray(SM.v),
            np.asarray(SW.weight), np.asarray(S.facil).copy(),
            np.asarray(S.weight).copy(), syn_classes, span_active,
        )


@requires_strict_cython
def test_synapses_bit_exact_vs_strict_cython():
    ri, rt, rv, rw, rfac, rwt, rclasses, span_active = _synapse_model("rust")
    ci, ct, cv, cw, cfac, cwt, _, _ = _synapse_model("cython", strict=True)
    assert len(ri) > 0  # post spikes happened (on_post exercised)
    assert "RustCodeObject" in rclasses  # synapse ops did not fall back
    assert span_active  # whole network ran as one Rust span
    assert np.array_equal(ri, ci)
    assert np.array_equal(rt, ct)
    assert np.array_equal(rv, cv)
    assert np.array_equal(rw, cw)
    assert np.array_equal(rfac, cfac)
    assert np.array_equal(rwt, cwt)


@requires_strict_cython
def test_synapses_perop_bit_exact_vs_strict_cython(monkeypatch):
    monkeypatch.setenv("BRIAN_RUST_NO_SPAN", "1")
    ri, rt, rv, rw, rfac, rwt, rclasses, span_active = _synapse_model("rust")
    ci, ct, cv, cw, cfac, cwt, _, _ = _synapse_model("cython", strict=True)
    assert not span_active
    assert "RustCodeObject" in rclasses
    assert np.array_equal(ri, ci)
    assert np.array_equal(rt, ct)
    assert np.array_equal(rv, cv)
    assert np.array_equal(rw, cw)
    assert np.array_equal(rfac, cfac)
    assert np.array_equal(rwt, cwt)


@requires_strict_cython
def test_synapses_stochastic_bit_exact_vs_strict_cython():
    on_pre = "v_post += weight * (rand() < 0.5)"
    ri, rt, rv, *_ = _synapse_model("rust", on_pre=on_pre, seed=42)
    ci, ct, cv, *_ = _synapse_model("cython", strict=True, on_pre=on_pre, seed=42)
    assert len(ri) > 0
    assert np.array_equal(ri, ci)
    assert np.array_equal(rt, ct)
    assert np.array_equal(rv, cv)


@requires_strict_cython
def test_synapses_subgroups_delays_reconnect_bit_exact():
    def build(target_name, strict=False):
        with target(target_name, strict=strict):
            G = b2.NeuronGroup(
                10, "dv/dt = (3.0 - v)/(10*ms) : 1",
                threshold="v>1.5", reset="v=0", method="euler",
            )
            G.v = np.linspace(0, 2, 10)
            H = b2.NeuronGroup(
                10, "dv/dt = (-v)/(10*ms) : 1",
                threshold="v>0.35", reset="v=0", method="euler",
            )
            S = b2.Synapses(G[2:8], H[1:9], "weight : 1", on_pre="v_post += weight")
            S.connect(i=[0, 1, 2], j=[0, 0, 3])
            S.weight = 0.4
            S.delay = np.array([0.1, 0.5, 1.0]) * ms
            MH = b2.SpikeMonitor(H)
            SM = b2.StateMonitor(H, "v", record=True)
            net = b2.Network(G, H, S, MH, SM)
            net.run(30 * ms)
            S.connect(i=[3], j=[5])  # connect between segments
            net.run(30 * ms)
            return np.asarray(MH.i), np.asarray(MH.t), np.asarray(SM.v)

    ri, rt, rv = build("rust")
    ci, ct, cv = build("cython", strict=True)
    assert len(ri) > 0
    assert np.array_equal(ri, ci)
    assert np.array_equal(rt, ct)
    assert np.array_equal(rv, cv)


def test_synapses_unsupported_function_falls_back_to_numpy():
    # poisson() in on_pre is not implemented by the VM: the synapse
    # pathway must fall back to numpy (giving identical results to the
    # pure numpy target) instead of failing.
    on_pre = "v_post += weight * poisson(1.0)"
    ri, rt, rv, _, _, _, rclasses, _ = _synapse_model("rust", on_pre=on_pre, seed=42)
    ni, nt, nv, *_ = _synapse_model("numpy", on_pre=on_pre, seed=42)
    assert "NumpyCodeObject" in rclasses
    assert np.array_equal(ri, ni)
    assert np.array_equal(rt, nt)
    assert np.array_equal(rv, nv)


# -- Milestone 4 (AST->SSA IR) validation models -----------------------------
# These exercise the typed-IR path (which is preferred over the bytecode
# JIT when it compiles); they must agree bit-exactly with strict Cython
# just like the bytecode path does.


def _hh_model(target_name, strict=False):
    with target(target_name, strict=strict):
        Cm = 1 * b2.uF / b2.cm**2
        gl = 0.3 * b2.mS / b2.cm**2
        El, ENa, EK, VT = -54.4 * b2.mV, 50 * b2.mV, -77 * b2.mV, -56.2 * b2.mV
        eqs = """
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
        G = b2.NeuronGroup(
            50, eqs, threshold="v>0*mV", reset="v=-65*mV",
            refractory=2 * ms, method="euler",
        )
        G.I = 10 * b2.uA / b2.cm**2
        G.gna = 120 * b2.mS / b2.cm**2
        G.gk = 36 * b2.mS / b2.cm**2
        G.v = -65 * b2.mV
        G.m, G.h, G.n = 0.05, 0.6, 0.32
        M = b2.SpikeMonitor(G)
        S = b2.StateMonitor(G, "v", record=[0, 25])
        net = b2.Network(G, M, S)
        net.run(100 * ms)
        return np.asarray(M.i), np.asarray(M.t), np.asarray(S.v)


@requires_strict_cython
def test_hodgkin_huxley_bit_exact_vs_strict_cython():
    ri, rt, rv = _hh_model("rust")
    ci, ct, cv = _hh_model("cython", strict=True)
    assert len(ri) > 0  # HH neurons actually spiked
    assert np.array_equal(ri, ci)
    assert np.array_equal(rt, ct)
    assert np.array_equal(rv, cv)


def test_fastmath_exp_close_to_strict(monkeypatch):
    # BRIAN_RUST_FASTMATH=1 swaps the AVX libm exp calls for a
    # polynomial vector exp (~1 ulp, not bit-identical). Results must
    # stay within a few ulp of strict mode, including on refractory
    # (masked-write) state updaters, which exercise the AVX select /
    # bool-pack paths.
    def build():
        with target("rust"):
            xs = np.tile(np.linspace(-30.0, 30.0, 16), 4)
            eqs = """
            dv/dt = -v/(1000*ms) : volt (unless refractory)
            dw/dt = exp(x)*Hz : 1
            x : 1
            """
            G = b2.NeuronGroup(
                len(xs), eqs, threshold="v>1000*mV", reset="v=v",
                refractory=1 * ms, method="euler",
            )
            G.x = xs
            G.v = 0 * b2.mV
            M = b2.SpikeMonitor(G)
            net = b2.Network(G, M)
            net.run(1 * ms)
            return np.asarray(G.w).copy(), len(M.i)

    w_strict, nspk_strict = build()
    monkeypatch.setenv("BRIAN_RUST_FASTMATH", "1")
    w_fast, nspk_fast = build()
    assert nspk_fast == nspk_strict == 0
    rel = np.abs(w_fast - w_strict) / np.maximum(np.abs(w_strict), 1e-300)
    assert rel.max() < 1e-12


def test_partial_span_network_operation(monkeypatch):
    # A network_operation breakpoint must not disable span sessions
    # for the whole network: Rust segments on either side keep
    # spanning, and the callback observes monitor state flushed
    # through the previous tick (identical to per-op execution).
    def build():
        with target("rust"):
            from brian2.devices.device import get_device

            seen = []
            G = b2.NeuronGroup(
                50,
                "dv/dt = (2.0 - v)/(10*ms) : 1",
                threshold="v>1.5",
                reset="v=0",
                refractory=2 * ms,
                method="euler",
            )
            G.v = np.linspace(0, 1.4, 50)
            M = b2.SpikeMonitor(G)
            SM = b2.StateMonitor(G, "v", record=[0, 1, 2])

            @b2.network_operation(dt=1 * ms)
            def probe(t):
                seen.append(
                    (
                        float(t / ms),
                        len(SM.t),
                        int(np.asarray(M.N)),
                        float(G.v[0]),
                    )
                )

            net = b2.Network(G, M, SM, probe)
            net.run(20 * ms)
            engaged = bool(getattr(get_device(), "_rust_span_sessions", None))
            return (
                np.asarray(M.i).copy(),
                np.asarray(M.t).copy(),
                np.asarray(SM.v).copy(),
                seen,
                engaged,
            )

    pi, pt, pv, pseen, engaged = build()
    assert engaged  # partial spans engaged despite the breakpoint
    monkeypatch.setenv("BRIAN_RUST_NO_SPAN", "1")
    ci, ct, cv, cseen, _ = build()
    assert np.array_equal(pi, ci)
    assert np.array_equal(pt, ct)
    assert np.array_equal(pv, cv)
    assert pseen == cseen


def _recurrent_model(target_name, strict=False):
    with target(target_name, strict=strict):
        b2.seed(12345)
        G = b2.NeuronGroup(
            200, "dv/dt = (-v + 1.2)/(10*ms) : 1",
            threshold="v>1", reset="v=0", refractory=2 * ms, method="euler",
        )
        G.v = np.linspace(0.05, 0.95, 200)
        S = b2.Synapses(G, G, "weight : 1", on_pre="v_post += weight")
        # Fixed edge list: Brian2's connect() RNG state is not fully
        # reproducible across sequential in-process builds, which would
        # make the two targets build different networks.
        rs = np.random.RandomState(7)
        src = rs.randint(0, 200, size=1200)
        dst = rs.randint(0, 200, size=1200)
        keep = src != dst
        S.connect(i=src[keep], j=dst[keep])
        S.weight = 0.05
        M = b2.SpikeMonitor(G)
        SM = b2.StateMonitor(G, "v", record=[0, 77, 199])
        net = b2.Network(G, S, M, SM)
        net.run(100 * ms)
        return np.asarray(M.i), np.asarray(M.t), np.asarray(SM.v)


@requires_strict_cython
def test_recurrent_network_bit_exact_vs_strict_cython():
    ri, rt, rv = _recurrent_model("rust")
    ci, ct, cv = _recurrent_model("cython", strict=True)
    assert len(ri) > 0
    assert np.array_equal(ri, ci)
    assert np.array_equal(rt, ct)
    assert np.array_equal(rv, cv)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 17])
@requires_strict_cython
def test_small_n_bit_exact_vs_strict_cython(n):
    def build(target_name, strict=False):
        with target(target_name, strict=strict):
            G = b2.NeuronGroup(
                n, "dv/dt = (-v + 2.0)/(10*ms) : 1",
                threshold="v>1.5", reset="v=0", refractory=5 * ms,
                method="euler",
            )
            G.v = np.linspace(0, 2, n) if n > 1 else np.array([1.9])
            M = b2.SpikeMonitor(G)
            S = b2.StateMonitor(G, "v", record=True)
            net = b2.Network(G, M, S)
            net.run(50 * ms)
            return np.asarray(M.i), np.asarray(M.t), np.asarray(S.v)

    ri, rt, rv = build("rust")
    ci, ct, cv = build("cython", strict=True)
    assert np.array_equal(ri, ci)
    assert np.array_equal(rt, ct)
    assert np.array_equal(rv, cv)
