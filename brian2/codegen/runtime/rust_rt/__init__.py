"""
Rust runtime implementation.

A bytecode-VM interpreter target: Brian2's parsed statements are translated
once per run to a small stack-machine bytecode and executed by a pre-compiled
Rust extension (``brian2._rustrt``, built with maturin). No model code is
compiled at run time. Operations the VM does not support fall back to the
numpy target on a per-operation basis.

Preferences
--------------------
.. document_brian_prefs:: codegen.runtime.rust
"""

from .rust_rt import *
