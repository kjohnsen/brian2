# brian2-rustrt

Precompiled Rust runtime extension (`brian2._rustrt`) for the Brian 2
simulator's `rust` codegen target: in-process JIT-compiled kernels
(custom AVX emitter + Cranelift) with a bytecode-VM fallback, so Brian 2
models run at compiled-code speed with no C/C++ compiler at model-build
time.

Install alongside Brian 2:

```bash
pip install brian2-rustrt
# then in your model:
import brian2
brian2.prefs.codegen.target = "rust"
```

The wheel is an abi3 wheel (CPython ≥3.10); Brian 2 itself currently
requires Python ≥3.13. No compiler is needed on the user's machine.
