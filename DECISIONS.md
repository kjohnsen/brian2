# Rust runtime target for Brian2 — design decisions

This branch (`rust-jit-target`, off upstream `master`) adds a runtime code
generation target named `"rust"`: a pre-compiled Rust engine for Brian2
operations. Simulations with this target compile **no model code**
— no Cython layer, no standalone project, no `cargo` build per model. The
Rust extension is built once (maturin) when the environment is installed;
after that, `net.run()` translates Brian2's already-scheduled statements to
bytecode plus a typed SSA IR (milliseconds) and executes them in Rust.

Decisions below were settled in a grilling session before implementation;
milestone sections record where the implementation superseded them.
Status: **milestones 1-4 complete** — Cranelift JIT primary (scalar VM
fallback), Rust-owned span timestep loop, single-pass synapses, F64X2
vec2 kernels, and AST->SSA typed-IR emission with bytecode retained as
fallback. Default execution is single-threaded bit-identical to strict
IEEE Cython; parallelism and FMA contraction are opt-in.

## Settled decisions

1. **Goal**: kill both pains — per-model compile time *and* steady-state
   runtime — improving one without materially sacrificing the other. The
   radical form: a pre-compiled Rust engine that interprets the network
   definition, so the Brian2 program itself is never compiled.
2. **Base**: upstream `master` (`brian-team/brian2`), branch
   `rust-jit-target`. The unmerged `cppyy` work (PR #1674 closed, #1769 open)
   served as reference design only — it JIT-compiles generated C++ in memory
   for runtime mode, which is the architectural template; Rust has no
   Cling equivalent, hence the interpreter design instead of codegen.
   (Superseded in part: in-process Cranelift JIT now provides the
   native-code path without generated source; see the JIT milestone.)
3. **Seam**: reuse Brian2's Python layer entirely (parsing, integrators,
   scheduling, variable/synapse arrays). The Rust target is a new execution
   backend behind the existing statement abstraction, like the `numpy`
   target. Operation templates (~17) are implemented once in Rust/Python
   glue, not generated per model.
4. **Execution shape** (superseded — see milestone sections below):
   originally a bytecode VM with scalar + columnar whole-array modes and
   Cranelift explicitly deferred. Profiling indicted VM dispatch, so the
   shape is now: the same flat stack-machine bytecode translated
   in-process to native code with Cranelift (primary engine), with the
   scalar per-element VM as fallback for programs the JIT translator
   rejects. The columnar whole-array engine was removed — maintaining
   three engines taxed every feature, and the JIT(+optimizations)
   matched or beat it wherever both applied. Expressions/functions
   become bytecode; templates are hand-written pre-compiled
   Rust/Python.
5. **Loop ownership** (superseded — see span milestone): originally
   Python's `Network.run` timestep loop dispatches per operation (v1).
   This keeps scheduling semantics identical, lets Python-side
   operations (`run_regularly` abstract code, network operations)
   interleave unchanged, and enables per-operation fallback. Span
   sessions now let Rust own the loop when every active operation is a
   Rust operation on one clock; any doubt falls back to per-op dispatch.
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
8. **Parallelism last (and opt-in)**: bit-exactness requires
   deterministic reduction/draw order, so default execution is
   single-threaded. A lock-free spin/park pool parallelizes provably
   chunk-safe programs (no random draws, no cross-element stores) over
   range domains, bit-identically; it is available opt-in via
   `BRIAN_RUST_PARALLEL=1` and stays off by default until single-core
   performance and synapses are in shape (see parallel milestone below).
9. **Tracer scope (milestone 1, historical)**: `NeuronGroup` operations only —
   `stateupdate`, `threshold`, `reset`, `statemonitor`, `spikemonitor` —
   with Euler gating, RK4/exponential-Euler supported by construction
   (statements arrive integrator-expanded), core math + `rand`/`randn`,
   and `TimedArray` (1-D and 2-D, including the Cython index formula
   `(int)((t/epsilon + 0.5)/K)`). Subgroups (incl. offsets) work via the
   `var[index_array[domain_value]]` access rule.
10. **Synapses (milestone 2, done — see synapse milestone)**: homogeneous `Synapses` with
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
  N=10000 row (~45× slower than Cython). A vectorised *columnar* mode
  brought this to 0.30 s, and the Cranelift JIT (next section) to
  ~0.21 s single-threaded — at/below numpy steady-state (0.23 s) at both
  benchmark sizes, still ~2× behind Cython (0.11 s) on neuron arithmetic
  because the JIT loop is scalar (Cranelift 0.130 x86 has no usable
  >128-bit vectors; GCC autovectorizes the Cython target to AVX width).
  The original ≤1.5×-vs-Cython bound is still missed single-threaded on
  neuron arithmetic; synapse-heavy workloads are memory-bound
  (gather/scatter), where the penalty should be far smaller —
  milestone 2 must measure this before any speed claim on realistic
  networks.

## Milestone: in-process Cranelift JIT (branch `rust-jit-target`)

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
into the compiled code; any unsupported construct (integer `pow`,
type-merge mismatch, codegen errors) silently disables the JIT for
that program and execution falls back to the scalar VM.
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
  former columnar+VM fallback.
* End-to-end fresh process: 0.17 s wall vs numpy 0.20 s, Cython 2.7 s.

The JIT loop is scalar (Cranelift does not autovectorize), so on simple
neuron arithmetic it roughly ties numpy steady-state and remains ~2×
behind Cython; its wins are zero compile time, better large-N scaling,
and short-circuit/random-heavy code paths. Set
`BRIAN_RUST_JIT_DEBUG=1` to log per-program JIT compilation outcomes.
(The columnar whole-array engine has since been removed; synapses
will use fused single-pass per-synapse JIT loops — sparse irregular
updates with duplicate target indices are strictly worse under
multi-pass whole-column execution.)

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
Workers acknowledge every generation even on unexpected panics (caught
and re-raised as a Python error), so a fault cannot deadlock dispatch.
Parallelism is **opt-in** (`BRIAN_RUST_PARALLEL=1`, off by default)
while single-core performance and synapses are brought up.

Results on this machine (10 physical cores; `-march=native` Cython;
absolute times vary ±20% with CPU frequency scaling):

* `dev/bench_rust_target.py`, N=100000/20 ms steady: rust parallel
  **0.11 s** vs Cython 0.10 s vs numpy 0.21 s — parallel JIT reaches
  Cython parity at large N; single-threaded rust is 0.17 s.
* N=10000 steady (200 ms): rust 0.21 s vs numpy 0.23 s vs Cython
  0.11 s. A per-operation breakdown (single-threaded) shows the
  remaining gap is *not* a uniquely-rust fixed overhead: the tiny-model
  (N=10) floor is now comparable across targets (rust 0.088 s, Cython
  0.083 s, numpy 0.130 s for 200 ms) after moving threshold compaction
  into Rust and caching per-segment constants in the Python glue.
  Rust's remaining N=10000 costs are scalar kernels (~2× behind
  Cython's AVX code) plus monitor Python glue (~0.06 s: per-step
  resize/record calls in `_run_statemonitor`/`_run_spikemonitor`),
  which a future Rust-owned timestep loop would absorb.
* Parity: 13/13 tests bit-exact vs strict Cython, including the
  large-N parallel case (repeated runs stable).

## Architecture cleanup: single-core first

A review of the JIT milestone found the kernels running with Cranelift's
default `opt_level = "none"` — completely unoptimized codegen. Fixed
along with the verifier (now debug-only), slot-pointer hoisting out of
the loop, and Rust-side threshold compaction (eventspace writes,
`not_refractory`/`lastspike` updates; the Python `_cond`/`np.nonzero`
path is gone). Correctness fixes landed with tests: Euclidean integer
`%` matching the Cython generator's `((a%b)+b)%b` (we previously used
truncating rem in all engines), float `ceil`/`floor` matching libm
(we returned i64; the numpy target's int32 cast differs from Cython
here and we follow Cython), RNG refill errors propagating out of JIT
execution instead of silently yielding 0.0, `Py<PyAny>` owners stored
for scalar-array/TimedArray slots and RNG buffers (raw pointers are
no longer kept alive by accident), and TimedArray pointers re-extracted
per execute so in-place value mutations between segments are honoured.
The columnar engine (~1,200 lines) was deleted: two engines remain
(Cranelift JIT primary, scalar VM fallback), and the Python
`columnar=True` compile paths are dormant. Next architectural steps,
in order: own contiguous timestep spans in Rust (`run_steps`, bringing
monitor appends and clock/eventspace handling into Rust), then
single-pass per-synapse JIT loops for milestone 2, then revisit
explicit F64X2 SIMD and default-on parallelism.

## Milestone: Rust-owned timestep spans

When every active operation in a network is a Rust operation on a single
`Clock` with a supported template (stateupdate, threshold, reset,
statemonitor, spikemonitor) and the default `BrianObject.run`, a
`SpanSession` in Rust owns the timestep loop: the first-scheduled Rust
code object ("leader") calls `run_step(tick)` once per step and Rust
executes all participants in schedule order; the other participants
no-op for that tick (proxy-aware leader equality — code objects are
weakref proxies, so identity checks fail). Monitor recordings
accumulate in Rust buffers and flush into the device arrays at segment
end (or when a span is abandoned mid-run). Any eligibility doubt —
multiple clocks, non-Rust or Python operations, unsupported templates —
drops the whole span to per-op dispatch; there is no partial span.
`BRIAN_RUST_NO_SPAN=1` disables spans entirely (bench A/Bs and a user
kill switch). Sessions are built from a `network_before_run` hook on
the `RuntimeDevice` class, prepared lazily so first-segment behaviour
is covered.

One load-bearing detail: compiled programs load domain indices at the
eventspace dtype's stride, so span execution must build its filtered
event buffer in that dtype (i32 eventspaces are the norm). Hardcoding
i64 filtered buffers made the i32-compiled JIT read alternating
low/high halves — correct values at even positions, neuron 0 at odd
ones — while spike counts and times stayed right. Per-op dispatch never
had this bug because it passes the eventspace array itself.

A/B (same model, span on vs `BRIAN_RUST_NO_SPAN=1`, 200 ms segments):
N=100 0.079s vs 0.119s (1.5×), N=1000 0.095s vs 0.152s (1.6×),
N=10000 0.282s vs 0.342s (1.2×). Compute-bound large-N is unchanged, as
expected — spans remove Python dispatch, not arithmetic. All 13 parity
tests pass with spans active; profiling attribution will charge the
whole tick to the leader operation (accepted).

Deferred (decided after milestone 2): a direct AST-to-typed-SSA
Cranelift translator with one shared JIT module, replacing the
bytecode intermediate. Kept on the roadmap because the bytecode layer
still earns its keep for the scalar-VM fallback, the parallel and span
dispatch paths, and debuggability; synapses (milestone 2) come first
on the existing intermediate.

## Milestone 2: synapses as single-pass per-synapse loops

Brian2's runtime synapse machinery is already shaped for us: a
`SpikeQueue` (delays included) hands each timestep the list of ready
synapse ids (`peek()`), and the Cython template executes the
on_pre/on_post body once per synapse in that order. We mirror it
exactly: the "synapses" template compiles through the existing builder
(synapse variables indexed by `_idx`, pre/post variables by two-level
indirection through `_synaptic_pre`/`_synaptic_post` — both engines
already implement that), executes over the peeked i32 id array as the
domain, and calls `advance()` afterwards (also on empty peeks, to keep
delay buckets in step). `+=` on post variables is load-modify-store,
which is bit-exact under the sequential per-synapse order and matches
Cython's addition order. `synapses_push_spikes` is a thin code object
whose before-run block calls `initialise_queue()` and whose run calls
`push_spikes()` on the pathway. Connect-time templates
(`synapses_create_array`/`_create_generator`) stay on the numpy
fallback — one-time setup, not per-step work. Both new templates join
span sessions (queue peek/execute/advance and pathway push are Python
calls from Rust, once per participant per tick); multi-clock synapse
setups remain ineligible and use per-op dispatch.

Also fixed during this milestone: the supported-template numpy
fallback always crashed (`captured.generator` was always None because
`get_array_name` is a staticmethod). `RustCodeGenerator.get_array_name`
is now an instance method so the generator (abstract code +
conditional-write overrides) is captured properly, with statement-based
abstract-code reconstruction as a defensive fallback.

Verified bit-exact vs strict-IEEE Cython (span and per-op): constant
and variable delays, subgroups, event-driven decay inlined at events,
on_post, duplicate-target accumulation order, `v_pre` reads, seeded
rand() in on_pre, and connect() between segments. Unsupported
functions in on_pre (e.g. poisson) fall back per-operation to numpy
with numpy-identical results. Bench (`dev/bench_synapses.py`, 2k+2k
neurons, ~79k synapses, 200 ms): rust 0.149s vs numpy 0.290s vs
cython ~0.13s steady — ~1.9x ahead of numpy synapses, within ~15% of
Cython, with no compile time. Span vs per-op is a wash here (queue
calls dominate dispatch at this event rate).

## Milestone 3: F64X2 vectorized stateupdate kernels

Cranelift 0.130 on x86 accepts F64X2/I64X2 arithmetic, splat, lane
extract/insert, fabs/fmin/fmax and fcvt_from_sint, but not much else:
vector fcmp and vector select have no lowering (they panic inside
Cranelift), fcvt_to_sint on vectors is unsupported, vector srem
panics, and f64x4 is rejected outright. Vector immediates must be
built as splat(scalar iconst) — a bare vector iconst trips a verifier
unreachable. The vec2 translator mode therefore: processes two
elements per iteration over pure-arithmetic bodies with contiguous
f64/i64 accesses (other dtypes via per-lane scalar loads/stores),
scalarizes float compares and selects per lane, inlines timestep()
with lane-scalarized casts, and returns Err (caught, with
catch_unwind as backstop) for everything else — gathers, libcalls
other than sqrt/fabs/timestep, conditional stores/jumps, int
mod/div. Vec2 currently runs only for the stateupdate template: on
the bench models its scalarized threshold compares cost more than
they save. The odd tail element runs on the existing scalar JIT
kernel via pos_offset. BRIAN_RUST_NO_VEC2=1 disables vec2.

Enabling change in the Python builder: vector-mode Compare/BoolOp/
IfExp lowering is now branchless (direct cmp / band / bor / select)
instead of jump-based, except when rand()/randn() appears in a
position short-circuit jumps would skip — there the jump lowering
(and thus Cython-identical draw order) is preserved. Scalar-mode
lowering is unchanged. The VM and both JIT translators learned
Band/Bor/Select (previously columnar-only and unexecutable).

Measured (interleaved A/B, same process): stateupdate-only kernels
gain 1.30x (euler linear), 1.49x (rk4 linear), 1.64x (rk4 cubic,
100k neurons); full rk4+refractory model at 100k gains 15%; the
euler bench model gains 13% at N=10k and loses ~3% at N=100k
(memory-bound, accepted). One expensive lesson: vec2 array offsets
are in elements — multiplying by 2*elem_size double-counted the
lane stride, silently skipping every second pair and writing past
array ends (heap corruption). Covered now by odd-N and on/off
equivalence tests; all 19 parity tests pass with vec2 active.

## Milestone 4: AST->SSA typed IR (dual emission, bytecode retained)

The Python builder now dual-emits a typed tree IR alongside the
bytecode program, sharing one slot table (`compile_expr_ir` /
`compile_statements_ir` in rust_rt.py; `_BuiltProgram.ir_scalar_prog /
ir_vector_prog`). The Rust side decodes it (`IrExpr`/`IrStmt`) and
translates straight to Cranelift SSA on top of the same `Translator`
helpers the bytecode translator uses (`load_slot`, `store_slot`,
`binop_ir`, `cmp_ir`, `select_ir`, `call_ir`, `call_ta_ir`, plus
`neg_ir`/`not_ir` extracted for sharing) — no stack machine exists in
the IR path. Eligibility mirrors the bytecode validation: rand()/randn()
in short-circuit positions, conditional writes, subscripts and unknown
calls make the whole program IR-ineligible and it silently uses the
bytecode paths (best-effort at build time; decode/translate Err or
panic also falls back).

Execution precedence is now: parallel > vec2 > IR > scalar bytecode
JIT > VM, with `BRIAN_RUST_NO_IR=1` as kill switch. IR entry points
live in one shared thread-local `JITModule` that is never freed
(unique function names, `finalize_definitions` per compile), so
`Program` stores raw addresses. Bytecode (VM + JIT) stays as fallback
indefinitely — for debugging and for the coverage the IR builder
declines — and is only demoted once the IR path is proven across the
validation set below plus broader soak. Vec2-from-IR followed
immediately: the IR emitter learned the vec2 Translator mode (step-2
loop, LoadIndex lanes, const splats, call gates mirroring the bytecode
dispatch), and `ir_vector2` is now preferred over the bytecode vec2
kernel, which remains as fallback when IR vec2 declines. A step-size-1
bug in the first IR vec2 build (every index >= 1 integrated twice per
step) was caught by value-pattern probing; the vec2 parity tests now
run in all three modes (default / `BRIAN_RUST_NO_IR=1` /
`BRIAN_RUST_NO_VEC2=1`, 26/26 each), and steady state vs bytecode vec2
is neutral (0.210s vs 0.211s neuron bench), as expected.

Validation: 26/26 parity tests pass with IR on and with
`BRIAN_RUST_NO_IR=1` (bytecode fallback intact). New committed tests
pin Hodgkin-Huxley (50 neurons), a recurrent network (200 neurons,
~1200 fixed synapses) and small-N (1/2/3/5/17) bit-exact vs strict
Cython; a probe over these models compiled IR 70/70 times with zero
bails. Benchmarks vs the bytecode JIT are neutral, as expected (same
Cranelift backend; IR only removes stack-translation work at compile
time): neuron steady 0.199s vs 0.200s IR-off (N=10k x 200ms), large-N
0.158s vs 0.162s, synapses 0.159s (unchanged); fresh-process wall
0.12s vs Cython 2.69s. Finding worth remembering: Brian2's
`connect()` RNG state is not reproducible across sequential
in-process builds (numpy-vs-Cython mismatches identically), so
parity tests must use explicit edge lists.

Refractory handling was a major remaining bench gap (conditional
writes made stateupdate IR-ineligible and bailed vec2 entirely;
interleaved re-measurement below puts the true delta at rust +0.038s
vs Cython +0.015s — an earlier non-interleaved ablation overstated
it as +0.083s). Fixed branchlessly on both paths: the
bytecode vec2 Store/StoreOp cond lowering now selects instead of
Err-ing, and the IR gained `assigncond` (builder emits it only for
draw-free value expressions — a skipped Cython store also skips its
rand() draws, so the select must not change draw order; cond storeops
stay ineligible). Canonical bench: 0.210s -> 0.197s steady (N=10k),
0.168s -> 0.155s (N=100k); 26/26 parity in all modes.

Corrections after external review (the first version of this note
overstated both the refractory attribution and the Cranelift limits):
the initial ablation suffered order effects; interleaved medians at
N=100k x 20ms put the refractory delta at rust +0.038s vs Cython
+0.015s, and the assigncond fix's canonical gain was 0.013s at 100k.
Cranelift 0.130.2 *does* have an `fma` IR op (x64 lowers it to
`vfmadd213sd/pd`) and a `bitselect` op (pblendvb/and-or lowering);
what it will not do is auto-contract mul+add, which would break the
strict-parity contract anyway. Both are now used: vec2 selects go
through mask+bitselect (bit-exact; measured neutral on refractory,
where per-lane bool cond loads dominate over the select itself), and
opt-in `BRIAN_RUST_FMA=1` fuses Add/Sub-of-Mul patterns on the IR
path only (RK4 cubic −2%, euler neutral; validation-model voltage
diffs vs strict ≤2.8e-17 with spike trains unchanged — the strict
parity suite runs with FMA off, the default). F64X4 remains
unsupported ("Unexpected SSA-value type: f64x4", verified), so F64X2
width is still the ceiling. Interleaved gap decomposition at 100k:
stateupdate +0.021s, refractory excess +0.023s, threshold/reset
+0.009s, monitor +0.004s (rust − cython). An LLVM backend could lift
the width/FMA limits but is parked: no compute-bound kernel dominates
the profile, so it would chase the wrong bottleneck today.

## Compute-heavy benchmarks and Brian2-suite soak

`dev/bench_compute.py` adds the two missing model classes. HH
(5000 neurons, exp-heavy gating): rust 0.461s vs Cython 0.240s vs
NumPy 0.350s — rust loses because GCC vectorizes `exp` via libmvec
under `-ffast-math` while Cranelift only emits scalar libcalls (and
has no F64X4); FMA on/off is neutral (0.460s), confirming the cost is
the transcendental calls. COBA (5000 LIF neurons, ~100k E/I
conductance synapses with regular decay): rust 0.372s vs Cython
0.477s vs NumPy 0.761s — rust wins; simple arithmetic loops are its
best case.

Soak: Brian2's own test suite (~800 tests, 30 files) run with
`prefs.codegen.target = "rust"` forced per test (xdist plugin
mimicking `brian2.test()`'s PreferencePlugin). Everything passes
except test_GSL (18 tests; Brian2 itself raises NotImplementedError
for the rust+GSL combination — expected) and the pre-existing
`test_clear_cache` failure in test_codegen. One long test
(`test_spikegenerator_rounding_long`, 305s through the NumPy
fallback) passes given enough time. Bugs found and fixed by the
soak: monkeypatched rand()/randn() were silently ignored (identity
check -> fallback; fallback now also registers missing NumPy
implementations from Python callables, in both `_make_numpy_fallback`
and Brian2's `create_codeobj` fallback switch in codeobject.py —
upstream only auto-registers when the target starts as NumPy);
`record=False` monitors crashed span flush (`KeyError: 'i'`);
`StateMonitor.record_single_timestep()` executed a phantom span step
into an already-flushed session (flush now deactivates the session);
scalar recorded variables (constant delays) recorded uninitialized
scratch garbage (per-row broadcast of the index-0 snapshot for
scalar-program-only recordings); synapse `i`/`j` and linked
variables read wrong elements (`variable_indices` now honored in
slot building: `"0"` -> scalar slot, named index -> `index_slot`,
`_source_` prefix lookup; bare synapse `i`/`j` load through
`_presynaptic_idx`/`_postsynaptic_idx`); and `log1p`/`expm1`/`exprel`
were missing (implemented as ids 22-24, exprel with scipy/Brian2
semantics). Parity suite remains 26/26.

## Bytecode JIT removed (VM retained)

The bytecode Cranelift JIT (`compile_jit_program` + the abstract
interpreter `simulate`) is deleted: -818/+68 lines in
`rust/src/lib.rs`. The typed IR is now the only JIT path; the VM
is the sole fallback for IR-declined programs and for
`BRIAN_RUST_NO_IR=1`. Shared `Translator` helpers (load/store,
binop/cmp/select/call) stay for the IR emitter; bytecode-only
helpers (`simulate`, `SimEntry`, `sim_enqueue`, `ty_of_value`,
`call_result_ty`, `slot_static_ty`, Translator `p_len`/`stack`)
went with it. Parallel execution was rewired from the bytecode
vector JIT onto the IR vector kernel (`vector_parallel_ok` now
requires `ir_vector`; `prog_parallel_ok` still guards
rand-bearing programs), and the vec2 odd tail uses the IR scalar
kernel.

Verified after removal: parity 26/26 in normal, parallel,
`BRIAN_RUST_NO_VEC2=1`, and VM-only modes; at N=100000 all four
tiers produce identical spike trains, and parallel runs 1.9x
faster than serial (1.008s -> 0.529s for 200ms). Full soak
re-run under `target="rust"`: identical to the pre-removal
result (all pass except expected test_GSL x18 and pre-existing
`test_clear_cache`). The Python builder still dual-emits
bytecode because the VM consumes it; if a future cleanup drops
the VM too, the builder collapses to IR-only emission.

## Bet A: hand-emitted AVX2/AVX-512 IR backend

`rust/src/avx.rs` emits straight-line x86-64 machine code for the
typed IR directly (iced-x86 `code_asm`), bypassing Cranelift for
range-domain vector programs in the call-free subset (calls other
than sqrt/abs/clip/ceil/floor/timestep, gathers, TimedArray,
materialized temps, F32/I32 element loads/stores, int div/mod and
float mod decline to the Cranelift vec2 kernel). Runtime cpuid
gates AVX2+FMA (4 lanes) and AVX512F+BW+VL (8 lanes, DQ for
i64 mul/convert); `BRIAN_RUST_NO_AVX=1` disables it and
`BRIAN_RUST_AVX_LANES=4` forces AVX2. Kernels live in a
never-freed executable arena (Linux/Windows; macOS declines for
now) and share the Cranelift kernel ABI and temp-buffer layout
(stride lanes*8, plus scratch slots for bool packing and
LoadIndex). Features: hoisted invariants (constants, scalar
arrays, never-stored temps) in reserved registers with
copy-on-write guards, per-statement load cache, pinned hottest
slot pointer, word-load bool arrays with vpshufb packing, masked
blends (bitwise on AVX-512), saturating timestep convert.
Dispatch prefers AVX for the bulk of a domain, remainder via
vec2/scalar/VM as before; parallel still uses the Cranelift
scalar kernel chunked.

Correctness was the hard part; three bugs found by parity/boundary
probes and fixed: callee-saved registers assigned before being
pushed (corrupted caller state), bool-pack byte stores using
element scale 8 instead of 1 (heap corruption), and imm32
sign-extension in movabs64 poisoning constants whose low half has
the top bit set (0.001 became NaN). Verified: parity 26/26 in
normal/NO_AVX/NO_VEC2/VM-only/parallel modes, bit-identical
values vs the Cranelift path for N=1..9999, soak spot-check clean.
(`BRIAN_RUST_FMA=1` parity failures are pre-existing: FMA changes
rounding by design and the suite asserts bit-exactness vs strict
Cython.)

Performance verdict (100k LIF+refractory, this host): AVX ~= the
Cranelift F64X2 kernel (full ~0.15s both; Cython 0.10s). The loop
is not instruction-width bound at this size, and per-iteration
constant hoisting / load caching / vectorised bool packing moved
it by less than run-to-run noise. So on this host Bet A is
neutral for canonical models, with the expected upside on
AVX2-only machines (256-bit vs Cranelift's 128-bit) and for
refractory-heavy shapes at other sizes. HH is unchanged (exp
declines to scalar libm); see the fast-math exp section below.

## Vectorized thresholder; materialized temps in the AVX emitter

The `threshold` template now passes the same vector gate as
`stateupdate` (Cranelift F64X2 and AVX). Spike-firing models gained
the most: canonical 100k LIF+refractory rust-vs-Cython gap narrowed
from ~0.035s to ~0.015s (20 ms segments; no-spike models already
favored rust). The AVX emitter learned materialized-temp stores
(the threshold template's `_cond` scratch): buffer store plus a
mat-array store via a newly staged `mat_ptrs` register (SysV only;
Windows declines mat programs as before). Supported mat dtypes:
F64/I64/U64/Bool. Parity holds under AVX, NO_AVX (vec2) and
NO_VEC2 (scalar IR) configurations.

## Cleo (all-optical tutorial) benchmark

`dev/bench_cleo.py` replicates the Cleo all-optical tutorial
(200 LIF neurons, GCaMP6f imaging, vfChrimson opsin, 2P laser via
LatencyIOProcessor, dt=0.5 ms, 1000 ms) across targets: spikes
bit-identical across cython/numpy/rust; dFF within 9e-15 of default
Cython (same as NumPy's own deviation). Wall time: rust 14.9s ≈
NumPy 15.1s ≪ Cython 35.4s. At tutorial scale the run is dominated
by Cleo's per-chunk Python work (`Scope.get_state()` →
Brian2 variable-subexpression caching), which is target-independent;
Cython additionally pays per-chunk codegen setup. Span sessions do
not engage under Cleo's chunked io_processor runs. Working well
with Cleo = correct results and no per-chunk recompilation penalty.

## Fast-math vector exp and Pow (opt-in, `BRIAN_RUST_FASTMATH=1`)

Strict mode keeps libm `exp`/`pow` bit-exact (scalar calls via
Cranelift; AVX declines those calls). Under `BRIAN_RUST_FASTMATH=1`
the AVX emitter substitutes a polynomial vector `exp` (range
reduction k·ln2 hi/lo split, degree-13 Horner, 2^k scale from biased
exponent bits; ~0 ulp for x ≥ −1, ≤ ~25 ulp at x = −100, inputs
clamped to [−745, 709.78] so inf/NaN are not preserved) and
constant-integer-exponent `Pow` via repeated multiplication
(≤ ~2 ulp from libm `pow`; strict mode keeps libm pow, whose bits
differ from mul chains even for x²). Results stay deterministic;
stochastic statistics are unchanged at these error levels.

Numbers (this host): HH rust strict 0.459s → fast-math 0.213s,
beating default Cython (0.239s) with identical spike counts. The
canonical gap to Cython (~1.3×) is unaffected (no transcendentals).

Three latent AVX bugs were found and fixed while enabling this
(they were hidden because refractory state updaters previously
panicked in the emitter and silently fell back to Cranelift):
(1) `select_apply` blended with a/b swapped — inverted
masked writes; (2) the bool-pack store used one `vpshufb`, which
cannot gather qword low-bytes across 128-bit lanes — replaced by
`vpmovqb` (AVX-512) / scratch+GP copy (AVX2); (3) several `xr()`
uses with registers ≥ 16 panicked on AVX-512 — now staged via
`alloc_xmm`. Also added the missing AVX `int()` arm (func 16,
saturating clamp + convert, mirroring timestep). AVX compile
panics are now reported under `BRIAN_RUST_JIT_DEBUG=1` instead of
being swallowed silently.

## Partial spans, SU+threshold fusion, parallel AVX

Span sessions are no longer all-or-nothing. `_build_span_sessions`
splits the schedule into maximal contiguous segments of eligible
(main-clock, plain-run, Rust) objects; ineligible objects
(`network_operation` callbacks, other clocks, fallback code
objects) are breakpoints that keep per-op/Python execution. Each
segment gets its own leader-driven `SpanSession`; a schedule
violation abandons only that segment. Segment leaders flush all
segments' monitor buffers (non-terminally) around breakpoint
firing ticks — periods derived from breakpoint clock ratios
(unknown ⇒ every tick) — so callbacks reading monitor arrays see
data through the previous tick (and, for mid-schedule breakpoints,
the current tick), bit-identical to per-op execution (covered by
`test_partial_span_network_operation`).

Adjacent (stateupdate, threshold) pairs for the same group are
fused into one program with a shared slot table (span sessions
only; declines on rand-bearing programs, falls back cleanly).
Measured effect is small (state variables are cache-resident at
benchmark sizes); kept for the traffic saving at large N.

Parallel execution (`BRIAN_RUST_PARALLEL=1`, opt-in) now runs
lane-aligned AVX chunks when an AVX kernel exists (scalar IR
remainder), instead of scalar Cranelift chunks. Scaling is
workload-dependent: HH at 50k neurons (exp-bound) scales 5.4x
(4.01s -> 0.75s, beating Cython's 1.70s); canonical 1M LIF scales
only ~1.5x (0.65s -> 0.46s per 20 ms) — serial compaction/reset
and memory passes cap it. Head-to-head: cpp_standalone with
OpenMP (10 threads) runs canonical 1M/200 ms in 1.9s vs our
parallel ~5s (its generated loops fuse SU+threshold+reset into
one pass with `-ffast-math`); serial standalone (~0.33s/20 ms)
also leads our single-thread strict kernel (~0.65s/20 ms), mostly
on memory passes. Closing that last gap needs reset fusion +
parallel compaction/reset; deferred as high-complexity.

## Parallel compaction/reset and direct emission (2026-12-29)

Expert review corrected the plan: cpp_standalone does NOT fuse
threshold+reset (separate codeobjects; the thresholder appends
directly to the eventspace and stamps lastspike/clears
not_refractory inline, no _cond array). Profile-first sequence
adopted instead: pool passes first, direct emission second,
branch-guarded reset fusion only if reset still exceeds ~5%.

Landed first: **parallel compaction** (pool job kind: chunked scan
with inline nr/lastspike side effects, deterministic in-order
merge — bit-identical eventspace) and **parallel reset**
(index-domain dispatch gated on template_name=="reset" + no-RNG;
`domain_value` now honors pos_offset for I32/I64 domains, a latent
chunking bug). Pool generalized to Kernel/Compact job kinds.
Canonical 1M/20ms parallel: 0.42s -> 0.19s, level with
cpp_standalone omp=10 (~0.19s). Also explained the HH50k
parallel+FASTMATH anomaly (1.043s slower than strict): serial
compaction over the full cond array each step; now 0.32s.

Then **direct spike emission** in the fused AVX kernel (serial
path): the _cond store becomes an in-kernel tzcnt append loop
(vpsllq 63 -> vpmovmskb -> tzcnt/blsr) writing the eventspace plus
nr/lastspike side effects, mirroring standalone's thresholder.
Remainder lanes still materialize _cond and are appended by the
dispatcher. Measured neutral at 1M serial (A1 had already
parallelized the pass it eliminates) but kept: it is the
standalone-shaped design, removes a full-array pass on the serial
path, and the normal kernel still drives parallel/fallback.
Kill switch BRIAN_RUST_NO_DIRECT=1.

Branch-guarded reset fusion: NOT built. Gate measured by
amplification ablation (serial canonical 1M): replacing reset
`v=0` with `sin+cos+exp+log` per spike (2.87M spikes) adds only
~0.04s on 0.68s (~6% at ~50x per-spike work), bounding the real
reset pass at ~0.1% — far below the expert's 5% threshold.
Fusion's disjointness proof (vs synapses readers between
threshold and reset) and guarded-emission complexity are not
justified at that share.

Full Brian2 suite soak under target="rust" + BRIAN_RUST_PARALLEL=1
(xdist -n 8, all 37 test files): clean except pre-existing
test_clear_cache (fails under default target too) and test_GSL
(rust target does not implement the GSL stateupdater; clean
NotImplementedError — documented limitation, passes under
default target). Post-A/B re-benches: synapses rust 0.177s vs
Cython 0.148s; COBA 0.356s vs 0.312s; HH 5k strict 0.535s (exp
libm-bound; FASTMATH ~0.22s); Cleo tutorial unchanged (rust
14.7s ≈ NumPy, spikes bit-identical vs Cython).

Also fixed (found via the env-gated `BRIAN_RUST_DUMP_AVX` kernel
dump hook): the FASTMATH timestep reciprocal divided dt by 1.0
instead of computing 1/dt (vdivsd operand order) — refractory
models silently froze `not_refractory` under FASTMATH.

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
(27 tests: bit-exactness vs strict Cython for deterministic, stochastic, parallel,
RK4/exponential-Euler, TimedArray, subgroup, synapse, Hodgkin-Huxley, recurrent
and small-N cases; ULP agreement vs default Cython; per-operation fallback). Benchmarks: `python dev/bench_rust_target.py`,
`python dev/bench_synapses.py`.

## Expert round 3: methodology, packaging, profiles (2026-12-29)

Corrections accepted and applied:
- Benchmarks equalized: rust parallel pinned at 9 workers + main
  = 10 threads vs standalone omp=10; standalone timed with long
  baked durations (startup amortized <1%) instead of rescaling
  short binaries; math modes labeled (standalone is
  -O3 -ffast-math -march=native by default).
- Release build drops -C target-cpu=native (portable wheels;
  runtime cpuid + host JIT cover SIMD). Cost measured: canonical
  parallel 0.21 -> 0.24s (compaction glue autovec), serial
  unchanged. abi3 wheel collapsing and separate brian2-rustrt
  packaging noted as packaging-milestone work.
- NumPy fallback is now loud (logger.warning once per template)
  instead of silent inside hot loops.
- Session resolution audit: no id()-keyed maps remain; equality
  scan + generation-stamped per-instance cache.

Profiles:
- Cleo (rust): ~67% Brian2-core caching._hashable (Scope
  get_state), target-independent; Rust kernels negligible, no
  fallbacks observed. Multi-step runner would not fix Cleo.
- HH 5k strict: scalar libm exp-bound (ablation: NO_VEC2/FMA
  neutral; FASTMATH poly exp 0.223s beats Cython 0.258s).
  SLEEF u10 declined for strict (not bit-exact vs glibc); our
  AVX poly exp under FASTMATH already covers the opt-in niche.

test_spikegenerator_rounding_long failed once in the full-suite
soak under heavy concurrent load; passes isolated (plugin),
full-file xdist, and at 200k scale — recorded as non-reproducing
flake pending recurrence.

Revised order: (1) temp-register persistence in AVX emitter
(scoped: non-exp-bound models; HH gain expected small),
(2) multi-step Rust loop runner (burst steps between Python
breakpoints; synapses/COBA dispatch), (3) parallel direct
emission polish.

## Three optimizations tried and measured (2026-12-29)

1. **AVX temp-register persistence**: NEUTRAL on canonical
   (0.473 vs 0.475s), COBA (identical), HH (n/a, exp declines
   AVX). Phase-2 store-skipping also neutral, reverted. Phase 1
   kept with legacy-retry guard (kill switch
   BRIAN_RUST_NO_TEMPPERSIST=1).
2. **Multi-step burst runner**: synapses 0.163 -> 0.135s,
   COBA 0.324 -> 0.291s (both now beat Cython), canonical/HH
   neutral. Soundness requires Rust to publish clock
   timestep/t arrays per burst step (Brian2 loop is
   value-driven); gated to single-clock networks, stops before
   breakpoint ticks and at Clock._i_end. Kill switch
   BRIAN_RUST_NO_BURST=1.
3. **Parallel direct emission**: neutral at 1M (0.228 vs 0.226s),
   -14.5% at 5M (0.950 vs 1.111s). Kept.

Known intentional soak delta: test_semantics_floor_division
asserts zero log output; the rust target now warns (once per
template) when falling back to NumPy for unsupported `//`,
tripping catch_logs under the rust-forced soak. Passes under
default target; warning kept deliberately (silent fallback is
worse).
