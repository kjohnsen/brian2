# Rust runtime target for Brian2 — design decisions

This branch (`rust-vm-target`, off upstream `master`) adds a runtime code
generation target named `"rust"`: a pre-compiled Rust bytecode-VM interpreter
for Brian2 operations. Simulations with this target compile **no model code**
— no Cython layer, no standalone project, no `cargo` build per model. The
Rust extension is built once (maturin) when the environment is installed;
after that, `net.run()` translates Brian2's already-scheduled statements to
bytecode (milliseconds) and executes them in Rust.

Decisions below were settled in a grilling session before implementation.
Status: **milestone 1 (neurons-only tracer) complete and verified**;
synapses are milestone 2 (currently handled by per-operation fallback).

## Settled decisions

1. **Goal**: kill both pains — per-model compile time *and* steady-state
   runtime — improving one without materially sacrificing the other. The
   radical form: a pre-compiled Rust engine that interprets the network
   definition, so the Brian2 program itself is never compiled.
2. **Base**: upstream `master` (`brian-team/brian2`), branch
   `rust-vm-target`. The unmerged `cppyy` work (PR #1674 closed, #1769 open)
   served as reference design only — it JIT-compiles generated C++ in memory
   for runtime mode, which is the architectural template; Rust has no
   Cling equivalent, hence the interpreter design instead of codegen.
3. **Seam**: reuse Brian2's Python layer entirely (parsing, integrators,
   scheduling, variable/synapse arrays). The Rust target is a new execution
   backend behind the existing statement abstraction, like the `numpy`
   target. Operation templates (~17) are implemented once in Rust/Python
   glue, not generated per model.
4. **Execution shape**: bytecode VM (not tree-walking, not Cranelift JIT).
   Each statement's expression is translated once per `run()` into a flat
   stack-machine program. Two execution modes share the bytecode:
   a scalar per-element interpreter (fallback, and always for the scalar
   program), and a columnar whole-array mode — each instruction operates on
   entire columns with kind-specialized loops that LLVM autovectorizes
   (the extension is built with `-C target-cpu=native`), with array loads
   fused directly into consuming binary ops/comparisons/calls where
   possible. Columnar mode is ineligible when evaluating all branches
   would change semantics (e.g. `rand()` under `and`/`or`/ternary
   short-circuit evaluation); those programs use the scalar mode.
   Expressions/functions become bytecode; templates are hand-written
   pre-compiled Rust/Python. Cranelift was explicitly deferred unless
   profiling indicts VM dispatch (see benchmark verdict below).
5. **Loop ownership**: Python's `Network.run` timestep loop dispatches per
   operation (v1). This keeps scheduling semantics identical, lets
   Python-side operations (`run_regularly` abstract code, network
   operations) interleave unchanged, and enables per-operation fallback.
6. **Full parity via per-operation fallback**: any operation the VM cannot
   execute (unsupported template, unsupported function such as `poisson()`,
   user Python functions in equations) falls back to the numpy target for
   that operation only. Correctness parity everywhere; Rust speed where the
   VM reaches. Implemented with a small generic hook in
   `create_runner_codeobj` (`fallback_codeobj_class` /
   `supports_template` / `supports_function` attributes on the target
   class), plus a compile-probe fallback inside the Rust code object.
7. **Correctness bar**: bit-reproducible where possible.
   - Deterministic models: **bit-identical to the Cython target compiled
     with strict IEEE floating point** (no `-ffast-math`,
     `-ffp-contract=off`). Verified for Euler, RK4, exponential-Euler.
   - Against Brian2's *default* Cython build (`-O3 -ffast-math
     -march=native`): spike trains identical in all tests so far, voltages
     differ by ≤1 ULP sporadically (207/3000 recorded values in the tracer,
     max 5.6e-17) because the baseline contracts `a*b+c` into FMAs and
     reassociates. This is the same class of variance Brian2 already has
     between its existing targets; replicating GCC's fast-math codegen
     decisions is not robust, so the VM keeps strict IEEE semantics.
   - Stochastic models: seeded runs are **bit-identical to strict Cython**
     because the VM draws from the device's own `rand_buffer`/`randn_buffer`
     with the same refill protocol and draw order. Caveat: if a *fallback*
     (numpy) operation consumes randomness mid-run, the shared stream
     position diverges from an all-Cython run (numpy draws directly).
8. **Parallelism last**: v1 is single-threaded (bit-exactness requires
   deterministic reduction/draw order). A parallel opt-in mode (rayon;
   deterministic segmented reductions for summed variables) is a later
   phase that trades bit-exactness for speed on multi-core machines.
9. **Tracer scope (milestone 1)**: `NeuronGroup` operations only —
   `stateupdate`, `threshold`, `reset`, `statemonitor`, `spikemonitor` —
   with Euler gating, RK4/exponential-Euler supported by construction
   (statements arrive integrator-expanded), core math + `rand`/`randn`,
   and `TimedArray` (1-D and 2-D, including the Cython index formula
   `(int)((t/epsilon + 0.5)/K)`). Subgroups (incl. offsets) work via the
   `var[index_array[domain_value]]` access rule.
10. **Synapses (milestone 2, next)**: homogeneous `Synapses` with
    `on_pre`/`on_post`, summed/shared/constant-over-dt variables, synapse
    state variables, `connect()` arrays, `SpikeGeneratorGroup`,
    `RateMonitor`. Delays and electrical synapses deferred to phase 3
    (not used in the motivating workloads; reachable via fallback).
11. **Environment**: dedicated `.venv` (Python 3.14) in this project;
    Brian2 installed editable; the Rust extension built separately with
    maturin (`dev/build_rust_rt.sh` copies the `.so` into `brian2/`),
    leaving Brian2's `pyproject` build untouched. Existing research envs
    are not modified.

## Benchmark verdict (milestone 1)

`dev/bench_rust_target.py`, this machine (20 cores, single-threaded targets):

|                     | Rust VM | Cython | numpy |
|---------------------|--------:|-------:|------:|
| Steady 200 ms seg. (N=10000) | 0.30 s | 0.11 s | 0.23 s |
| Steady 20 ms seg. (N=100000) | 0.30 s | 0.10 s | 0.21 s |
| Fresh process, small script  | 1.08 s | 3.78 s | 1.06 s |

(within the fresh-process runs: wall time inside the script is 0.19 s for
Rust vs 0.20 s numpy and 2.67 s Cython, of which ~2.6 s is compilation.)

* **Compile-time goal achieved**: zero per-model compilation; fresh-process
  end-to-end beats Cython (which pays ~2.7 s of compilation even for a
  trivial model, ~10 s for typical ones in interactive use).
* **Steady-state**: the original scalar bytecode VM measured 5.10 s on the
  N=10000 row (~45× slower than Cython). The vectorised *columnar* execution
  mode (whole-array passes with kind-specialized loops, source-slot load
  fusion, temp-roundtrip fusion, `-C target-cpu=native`) brought this to
  0.30 s: ~1.3–1.45× slower than numpy steady-state, ~2.7–2.9× slower than
  Cython on neuron-heavy models, and faster than numpy end-to-end. The
  original ≤1.5×-vs-Cython bound is still missed on neuron arithmetic;
  synapse-heavy workloads are memory-bound (gather/scatter), where the
  penalty should be far smaller — milestone 2 must measure this before any
  speed claim on realistic networks.
* Remaining steady-state gaps would need whole-expression fusion (single
  pass per statement) or the deferred Cranelift JIT option (emit machine
  code in-process from the same bytecode; still zero user-visible
  compilation step).

## Milestone: in-process Cranelift JIT (branch `rust-vm-target`)

The scalar/vector bytecode is now also translated, in-process at
`compile_program` time, to native code with Cranelift 0.130 (no files, no
external toolchain, no per-model compilation step visible to the user).
Each program becomes one per-element loop function
`(len, slot_ptrs, ftemps, itemps, domain_ptr, rand_state, mat_ptrs)`; temps
live in per-execute f64/i64 buffers, materialized temps also write cast
values to their scratch arrays per element, and `rand()`/`randn()` call
back into a Rust draw helper that shares the device buffers (same refill
protocol and draw order as the Cython target). Python supplies static
temp-slot types and the domain kind (range / int32 / int64 array) baked
into the compiled code; any unsupported construct (fused columnar ops,
integer `pow`, type-merge mismatch, verifier errors) silently disables
the JIT for that program and execution falls back to columnar/scalar VM.
Float→int conversions use Cranelift's saturating conversions, matching
Rust `as` semantics.

Results (`dev/bench_rust_target.py`, same models as above):

* Parity tests still 10/10 bit-exact vs strict Cython, including the
  seeded stochastic model (draw order preserved through the JIT).
* Steady-state N=10000: 0.236 s (columnar was 0.296 s; numpy 0.221 s;
  Cython 0.113 s). N=100000: 0.189 s, now *faster than numpy* (0.204 s)
  because the JIT loop needs no temporary arrays.
* Stochastic model (randn in stateupdate, short-circuit rand in
  threshold; previously scalar-VM bound): 0.62 s vs 1.97 s for the
  columnar+VM fallback.
* End-to-end fresh process: 0.17 s wall vs numpy 0.20 s, Cython 2.7 s.

The JIT loop is scalar (Cranelift does not autovectorize), so on simple
neuron arithmetic it roughly ties numpy steady-state and remains ~2×
behind Cython; its wins are zero compile time, better large-N scaling,
and short-circuit/random-heavy code paths. Set
`BRIAN_RUST_JIT_DEBUG=1` to log per-program JIT compilation outcomes.
The columnar engine remains as fallback and for future synapse work,
where gather/scatter may favour it.

## Milestone: parallel JIT execution

Vector programs that are provably chunk-safe (no `rand()`/`randn()` calls,
no scalar-array stores, no stores through index arrays) run over disjoint
range-domain chunks on a small spin-then-park thread pool when the domain
has at least 16,384 elements. Each chunk gets its own temp buffers seeded
from the scalar program's outcome, a `pos_offset` JIT parameter shifts
range indices and materialize writes, and results are bit-identical to
sequential execution (a 30k-neuron test pins this against strict Cython).
The pool publishes jobs lock-free via a release/acquire generation
counter — a mutex-based dispatch measured ~300 µs/op of wake-up
serialization, rayon was similar, while the lock-free pool dispatches in
microseconds and stays hot between timesteps. Random programs and
event/index domains stay sequential, preserving draw order exactly.
Python-side run glue also caches per-segment constants (eventspace,
index arrays, group scalars) so they are not refetched every timestep.

Results on this machine (10 physical cores; `-march=native` Cython):

* `dev/bench_rust_target.py`, N=100000/20 ms steady: rust **0.138 s** vs
  numpy 0.207 s vs Cython 0.096 s — parallel JIT beats numpy and closes
  most of the gap to Cython; at 32k–50k neurons (100 ms runs) rust runs
  0.19 s vs numpy 0.30–0.42 s.
* N=10000 steady is overhead-bound (per-timestep Python scheduling plus
  per-operation dispatch is ~0.1 s of the 0.24 s total, shared in kind
  with the other targets): rust 0.244 s vs numpy 0.226 s vs Cython
  0.113 s. Per-core kernels remain scalar (Cranelift has no usable
  >128-bit vectors), so small-network steady state still trails Cython;
  parallelism is what overtakes it as N grows.
* Parity: 11/11 tests bit-exact vs strict Cython, including the new
  large-N parallel case (repeated runs stable).

## Build and run

```sh
python3.14 -m venv .venv
.venv/bin/pip install -e . pytest maturin   # CXX=g++ if your python's
                                            # sysconfig points at a missing g++-N
./dev/build_rust_rt.sh                      # builds brian2/_rustrt*.so
.venv/bin/python -c "import brian2._rustrt" # smoke check
```

Usage is unchanged Brian2, with one pref:

```python
import brian2 as b2
b2.prefs.codegen.target = "rust"
# ... build network as usual; net.run(...) compiles nothing ...
```

Tests: `python -m pytest brian2/tests/test_rust_target.py -v`
(11 tests: bit-exactness vs strict Cython for deterministic, stochastic, parallel,
RK4/exponential-Euler, TimedArray, subgroup cases; ULP agreement vs default
Cython; per-operation fallback). Benchmarks: `python dev/bench_rust_target.py`.
