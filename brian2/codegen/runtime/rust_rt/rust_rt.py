"""
Module providing `RustCodeObject`, a runtime target executing Brian2
operations with a pre-compiled Rust bytecode VM instead of compiled code.

How it fits into Brian2's architecture: like the numpy and Cython targets,
this is a `CodeObject` class plus a `CodeGenerator`. The generator reuses the
base class's scalar/vector statement split (via `make_statements`) but keeps
the statements as-is instead of rendering them to a target language. A
per-template callable captures those statement lists (instead of rendering a
text template), and the code object compiles them to bytecode for the Rust
extension `brian2._rustrt`. Execution is per operation: the Python timestep
loop owns scheduling (so Python operations such as `run_regularly` keep
working unchanged), and each supported operation calls into Rust once per
timestep.

Fallback: operations whose template or expressions the VM cannot handle are
executed by the numpy target instead (per operation, results unchanged).
"""

import ast
import numbers
import os
import re

import numpy as np

from brian2.core.functions import DEFAULT_FUNCTIONS
from brian2.core.preferences import BrianPreference, prefs
from brian2.core.variables import (
    ArrayVariable,
    AuxiliaryVariable,
    Constant,
    DynamicArrayVariable,
    Subexpression,
)
from brian2.utils.logger import get_logger

from ...codeobject import CodeObject, check_compiler_kwds
from ...generators.base import CodeGenerator
from ...targets import codegen_targets

__all__ = ["RustCodeObject"]

logger = get_logger(__name__)

prefs.register_preferences(
    "codegen.runtime.rust",
    "Rust runtime codegen preferences",
    discard_units=BrianPreference(
        default=False,
        docs="""
        Whether to change the namespace of user-specified functions to remove
        units (unused by the Rust target, registered for consistency).
        """,
    ),
)


class _Unsupported(Exception):
    """Raised when the VM cannot compile an operation; triggers fallback."""


# Function ids shared with the Rust extension (see rust/src/lib.rs).
_FUNC_IDS = {
    name: i
    for i, name in enumerate(
        [
            "exp", "log", "log10", "sqrt", "sin", "cos", "tan",
            "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan",
            "abs", "sign", "clip", "int", "ceil", "floor",
            "timestep", "rand", "randn", "log1p", "expm1", "exprel",
        ]
    )
}
SUPPORTED_FUNCTIONS = frozenset(_FUNC_IDS)
_MATH1 = frozenset(list(_FUNC_IDS)[:15])  # one-argument math functions
# Additional one-argument math functions appended after the original
# ids (22/23/24); handled by dedicated call_ir arms in Rust.
_EXTRA_MATH1 = frozenset(["log1p", "expm1", "exprel"])

# Identities of Brian2's builtin rand/randn Function objects at import
# time. The builder special-cases these names to draw from the device
# buffers; if user code (or a test fixture) replaces them in
# DEFAULT_FUNCTIONS, the draws would silently use the real buffers
# instead of the replacement, so such programs must fall back.
_BUILTIN_RAND_FUNCTIONS = {
    name: DEFAULT_FUNCTIONS.get(name) for name in ("rand", "randn")
}


def _rand_is_builtin(name):
    return DEFAULT_FUNCTIONS.get(name) is _BUILTIN_RAND_FUNCTIONS[name]


def _is_timedarray(var):
    return (
        type(var).__name__ == "TimedArray"
        and hasattr(var, "values")
        and hasattr(var, "dt")
    )


class RustCodeGenerator(CodeGenerator):
    """Generator that keeps statements untranslated for the VM compiler."""

    class_name = "rust"

    def get_array_name(self, var, access_data=True):
        # Instance method (the base class version is a staticmethod) so
        # that the bound method handed to our template carries the
        # generator instance: _CapturedCode uses it to recover the
        # abstract code and conditional-write overrides needed to build
        # a numpy fallback code object when the VM compiler bails out.
        return super().get_array_name(var, access_data=access_data)

    def translate(self, code, dtype):
        # Stash the abstract code so that a fallback code object can be
        # constructed through the standard device machinery if needed.
        self._abstract_code = code
        return super().translate(code, dtype)

    def translate_one_statement_sequence(self, statements, scalar=False):
        # The base class has already split scalar/vector statements; the VM
        # compiler consumes the Statement objects directly.
        return list(statements)


class _CapturedCode:
    """Statement lists captured instead of a rendered text template."""

    def __init__(self, scalar_code, vector_code, generator, template_kwds):
        self.scalar_code = scalar_code
        self.vector_code = vector_code
        self.generator = generator
        self.template_kwds = template_kwds


class _RustTemplate:
    """Stand-in for a text template: mirrors the attributes the generic
    code-object machinery reads, and captures statements when called."""

    def __init__(self, variables, iterate_all, allows_scalar_write, source):
        self.variables = set(variables)
        self.iterate_all = set(iterate_all)
        self.allows_scalar_write = bool(allows_scalar_write)
        self.template_source = source

    def __call__(
        self,
        scalar_code,
        vector_code,
        owner=None,
        variables=None,
        codeobj_name=None,
        variable_indices=None,
        get_array_name=None,
        **kwds,
    ):
        generator = getattr(get_array_name, "__self__", None)
        return _CapturedCode(scalar_code, vector_code, generator, kwds)


# Mirrors the USES_VARIABLES / ITERATE_ALL / ALLOWS_SCALAR_WRITE headers of
# the corresponding numpy templates.
_TEMPLATES = {
    "stateupdate": ({"N"}, {"_idx"}, True),
    "threshold": ({"N"}, {"_idx"}, False),
    "reset": (set(), set(), False),
    "statemonitor": ({"t", "_clock_t", "_indices"}, set(), False),
    "spikemonitor": (
        {"N", "count", "_clock_t", "_source_start", "_source_stop", "_source_N"},
        set(),
        False,
    ),
    "synapses": ({"_queue"}, set(), False),
    "synapses_push_spikes": (set(), set(), False),
}
SUPPORTED_TEMPLATES = frozenset(_TEMPLATES)


class _RustTemplater:
    """Attribute access yields a _RustTemplate for any template name.

    For names not implemented by the VM, attributes are mirrored from the
    numpy template (so variable resolution proceeds identically); the
    fallback hook in `create_runner_codeobj` then reroutes the operation to
    the numpy target before any code object is built.
    """

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name in _TEMPLATES:
            variables, iterate_all, allows = _TEMPLATES[name]
            return _RustTemplate(variables, iterate_all, allows, f"<rust:{name}>")
        from brian2.codegen.runtime.numpy_rt.numpy_rt import NumpyCodeObject

        numpy_template = getattr(NumpyCodeObject.templater, name, None)
        if numpy_template is None:
            return None
        return _RustTemplate(
            numpy_template.variables,
            numpy_template.iterate_all,
            numpy_template.allows_scalar_write,
            numpy_template.template_source,
        )


_BINOPS = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul",
           ast.Div: "div", ast.Pow: "pow", ast.Mod: "mod"}
_CMPOPS = {ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge",
           ast.Eq: "eq", ast.NotEq: "ne"}


def _dtype_tag(dtype):
    dt = np.dtype(dtype)
    kind = (dt.kind, dt.itemsize)
    table = {
        ("f", 8): "f64", ("f", 4): "f32",
        ("i", 8): "i64", ("i", 4): "i32", ("i", 2): "i16", ("i", 1): "i8",
        ("u", 8): "u64", ("u", 4): "u32", ("u", 2): "u16", ("u", 1): "u8",
        ("b", 1): "bool",
    }
    if kind not in table:
        raise _Unsupported(f"unsupported dtype {dtype}")
    return table[kind]


def _const_tagged(value):
    if isinstance(value, (bool, np.bool_)):
        return ("b", bool(value))
    if isinstance(value, numbers.Integral):
        return ("i", int(value))
    if isinstance(value, numbers.Real):
        return ("f", float(value))
    raise _Unsupported(f"unsupported constant {value!r}")


def _contains_rand_call(node):
    """True if the expression subtree draws from rand()/randn().

    Branchless lowering (band/bor/select) evaluates every operand;
    where short-circuit jumps would skip a rand() draw, the builder
    keeps jump lowering so draw order stays identical to Cython.
    """
    return any(
        isinstance(sub, ast.Call)
        and isinstance(sub.func, ast.Name)
        and sub.func.id in ("rand", "randn")
        for sub in ast.walk(node)
    )


class _BuiltProgram:
    def __init__(self, scalar_prog, vector_prog, slots, slot_by_name,
                 columnar_prog=None, temp_types=None,
                 ir_scalar_prog=None, ir_vector_prog=None):
        self.scalar_prog = scalar_prog
        self.vector_prog = vector_prog
        self.columnar_prog = columnar_prog
        self.temp_types = temp_types
        self.slots = slots
        self.slot_by_name = slot_by_name
        # Typed-IR statement lists for the direct SSA emitter (AST->SSA
        # path); None when the program is not IR-representable, in
        # which case execution uses the bytecode paths unchanged.
        self.ir_scalar_prog = ir_scalar_prog
        self.ir_vector_prog = ir_vector_prog


class _Builder:
    def __init__(self, variables, variable_indices, conditional_write, owner, device):
        self.variables = variables
        self.variable_indices = dict(variable_indices)
        self.conditional_write = conditional_write
        self.owner = owner
        self.device = device
        self.slots = []  # mutable lists until finalised
        self.slot_by_name = {}
        self._index_names = {}  # slot -> index variable name (array slots)
        # Static types ('F'/'I'/'B') of temp slots, for the JIT translator.
        # Any inconsistency disables JIT (temp_types becomes None) while the
        # VM paths remain unaffected.
        self.temp_types = {}
        self._temp_types_ok = True
        # Slots are allocated lazily for variables actually referenced by the
        # statements (the variables dict may contain e.g. a monitor's 2-D
        # recorded arrays, which are handled Python-side by the template
        # glue and never referenced from statements).

    def _synapse_index_name(self, name):
        """Index-array variable for bare synapse `i`/`j`, or None.

        In synapse programs (on_pre/on_post) `i`/`j` are real variables
        but their values are the pre/post neuron indices, i.e. the
        _presynaptic_idx/_postsynaptic_idx arrays indexed by the
        synapse-domain position. Outside synapses `i` is the domain
        index itself (handled by load_index).
        """
        if name == "i" and name in self.variables:
            if "_presynaptic_idx" in self.variables:
                return "_presynaptic_idx"
        elif name == "j" and name in self.variables:
            if "_postsynaptic_idx" in self.variables:
                return "_postsynaptic_idx"
        return None

    def _ensure_slot(self, name):
        if name in self.slot_by_name:
            return self.slot_by_name[name]
        var = self.variables.get(name)
        if var is None:
            # A temporary defined by an earlier ``:=`` statement
            # (make_statements does not add these to the variables dict)
            return self._temp_slot(name)
        if isinstance(var, Constant):
            tag, value = _const_tagged(var.get_value())
            return self._add_slot(name, ["const", tag, value])
        if isinstance(var, ArrayVariable):
            arr = np.asarray(self.device.get_value(var))
            # Brian2 variable_indices semantics: "0" = constant index 0
            # (read element 0), "_idx" = domain value, anything else =
            # index array to read through (e.g. linked variables and
            # _pre/_post accesses in synapse programs).
            idx_name = self.variable_indices.get(name)
            if idx_name is None and name.startswith("_source_"):
                # Monitor/synapse statements reference sources as
                # "_source_<var>"; indices are keyed by the bare name.
                idx_name = self.variable_indices.get(name[len("_source_") :])
            if idx_name is None:
                idx_name = "_idx"
            if getattr(var, "scalar", False) or idx_name == "0":
                kind = "scalar_array"
                index_slot = -1
            else:
                kind = "array"
                if idx_name == "_idx" or idx_name == name:
                    index_slot = -1
                else:
                    index_slot = self._ensure_slot(idx_name)
            slot = self._add_slot(
                name,
                [kind, _dtype_tag(var.dtype), arr,
                 bool(isinstance(var, DynamicArrayVariable)), index_slot],
            )
            self._index_names[slot] = idx_name
            return slot
        if isinstance(var, (AuxiliaryVariable, Subexpression)):
            return self._temp_slot(name, getattr(var, "dtype", None))
        raise _Unsupported(f"cannot access variable {name} of type {type(var)}")

    def _add_slot(self, name, slot):
        slot_id = len(self.slots)
        self.slots.append(slot)
        if name is not None:
            self.slot_by_name[name] = slot_id
        return slot_id

    def _temp_slot(self, name=None, dtype=None):
        tag = _dtype_tag(dtype) if dtype is not None else None
        return self._add_slot(name, ["temp", tag])

    def _slot_kind(self, slot_id):
        return self.slots[slot_id][0]

    # -- static typing for the JIT translator --------------------------------
    def _record_temp(self, slot_id, ty):
        if not self._temp_types_ok or ty is None:
            return
        existing = self.temp_types.get(slot_id)
        if existing is not None and existing != ty:
            self._temp_types_ok = False
        else:
            self.temp_types[slot_id] = ty

    def _slot_type(self, slot_id):
        slot = self.slots[slot_id]
        kind = slot[0]
        if kind == "const":
            return {"f": "F", "i": "I", "b": "B"}[slot[1]]
        if kind in ("array", "scalar_array"):
            return {"f64": "F", "f32": "F", "bool": "B"}.get(slot[1], "I")
        if kind == "temp":
            ty = self.temp_types.get(slot_id)
            if ty is None:
                raise _Unsupported(f"temp slot {slot_id} has no static type")
            return ty
        if kind == "timedarray":
            return "F"
        raise _Unsupported(f"slot kind {kind}")

    def _infer(self, node, scalar_mode):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return "B"
            if isinstance(node.value, int):
                return "I"
            if isinstance(node.value, float):
                return "F"
            raise _Unsupported("constant type")
        if isinstance(node, ast.Name):
            if node.id == "i" and node.id not in self.slot_by_name:
                return "I"
            return self._slot_type(self._read_slot(node.id, scalar_mode))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            lt = self._infer(node.left, scalar_mode)
            rt = self._infer(node.right, scalar_mode)
            if isinstance(node.op, ast.Div):
                return "F"
            return "I" if lt == "I" and rt == "I" else "F"
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                self._infer(node.operand, scalar_mode)
                return "B"
            ty = self._infer(node.operand, scalar_mode)
            if isinstance(node.op, ast.USub) and ty == "B":
                return "I"
            return ty
        if isinstance(node, ast.BoolOp):
            for value in node.values:
                self._infer(value, scalar_mode)
            return "B"
        if isinstance(node, ast.Compare):
            self._infer(node.left, scalar_mode)
            for comparator in node.comparators:
                self._infer(comparator, scalar_mode)
            return "B"
        if isinstance(node, ast.IfExp):
            self._infer(node.test, scalar_mode)
            at = self._infer(node.body, scalar_mode)
            bt = self._infer(node.orelse, scalar_mode)
            if "F" in (at, bt):
                return "F"
            return "I" if "I" in (at, bt) else "B"
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise _Unsupported("call type")
            name = node.func.id
            for arg in node.args:
                self._infer(arg, scalar_mode)
            if name in _MATH1 or name in _EXTRA_MATH1 or name in ("rand", "randn", "clip", "ceil", "floor"):
                return "F"
            if name in ("int", "timestep"):
                return "I"
            var = self.variables.get(name)
            if var is not None and _is_timedarray(var):
                return "F"
            raise _Unsupported(f"call type {name}")
        raise _Unsupported(f"infer {type(node).__name__}")

    def temp_types_list(self):
        if not self._temp_types_ok:
            return None
        return [self.temp_types.get(i) for i in range(len(self.slots))]

    def _read_slot(self, name, scalar_mode):
        slot_id = self._ensure_slot(name)
        if self._slot_kind(slot_id) == "timedarray":
            raise _Unsupported(f"TimedArray {name} used as a value")
        if scalar_mode and self._slot_kind(slot_id) == "array":
            raise _Unsupported(f"vector variable {name} in scalar statement")
        return slot_id

    def _write_slot(self, name, scalar_mode):
        if name == "i" and name not in self.slot_by_name:
            raise _Unsupported("cannot write to index i")
        slot_id = self._ensure_slot(name)
        if self._slot_kind(slot_id) in ("const", "timedarray"):
            raise _Unsupported(f"cannot write to {name}")
        return slot_id

    def _timedarray_slot(self, name, var):
        if name in self.slot_by_name:
            return self.slot_by_name[name]
        from brian2.input.timedarray import _find_K

        clock = getattr(self.owner, "clock", None) or getattr(self.owner, "_clock")
        K = _find_K(float(clock.dt_), float(var.dt))
        values = np.ascontiguousarray(var.values, dtype=np.float64)
        if values.ndim == 1:
            slot = ["timedarray", values.ravel(), len(values), 0, float(var.dt), int(K)]
        elif values.ndim == 2:
            slot = ["timedarray", values.ravel(), values.shape[0], values.shape[1],
                    float(var.dt), int(K)]
        else:
            raise _Unsupported("TimedArray with >2 dimensions")
        return self._add_slot(name, slot)

    def finalize_slots(self):
        for slot_id, idx_name in list(self._index_names.items()):
            if idx_name in ("_idx", "0"):
                continue
            self.slots[slot_id][4] = self._ensure_slot(idx_name)
        return [tuple(s) for s in self.slots]

    def _fusable_load(self, node):
        """Slot id if `node` is a plain array-variable load we can fuse into
        a consuming instruction (columnar mode only), else None."""
        if not isinstance(node, ast.Name):
            return None
        if node.id == "i" and node.id not in self.slot_by_name:
            return None
        slot_id = self._read_slot(node.id, scalar_mode=False)
        return slot_id if self._slot_kind(slot_id) == "array" else None

    # -- expression compilation -------------------------------------------
    def compile_expr(self, node, out, scalar_mode, columnar=False, conditional=False):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                out.append(["const", "b", node.value])
            elif isinstance(node.value, int):
                out.append(["const", "i", node.value])
            elif isinstance(node.value, float):
                out.append(["const", "f", node.value])
            else:
                raise _Unsupported(f"unsupported constant {node.value!r}")
        elif isinstance(node, ast.Name):
            idx_name = self._synapse_index_name(node.id)
            if idx_name is not None:
                node.id = idx_name
            if node.id == "i" and node.id not in self.slot_by_name:
                if scalar_mode:
                    raise _Unsupported("index i in scalar statement")
                out.append(["load_index"])
            else:
                out.append(["load", self._read_slot(node.id, scalar_mode)])
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            fused = None
            if columnar and not scalar_mode:
                fused = self._fusable_load(node.left)
                if fused is not None:
                    self.compile_expr(node.right, out, scalar_mode, columnar, conditional)
                    out.append(["binop_slot_l", _BINOPS[type(node.op)], fused])
                else:
                    fused = self._fusable_load(node.right)
                    if fused is not None:
                        self.compile_expr(node.left, out, scalar_mode, columnar, conditional)
                        out.append(["binop_slot_r", _BINOPS[type(node.op)], fused])
            if fused is None:
                self.compile_expr(node.left, out, scalar_mode, columnar, conditional)
                self.compile_expr(node.right, out, scalar_mode, columnar, conditional)
                out.append([_BINOPS[type(node.op)]])
        elif isinstance(node, ast.UnaryOp):
            fused = None
            if columnar and not scalar_mode and isinstance(node.op, (ast.USub, ast.Not)):
                fused = self._fusable_load(node.operand)
                if fused is not None:
                    out.append(["neg_slot" if isinstance(node.op, ast.USub) else "not_slot", fused])
            if fused is None:
                self.compile_expr(node.operand, out, scalar_mode, columnar, conditional)
                if isinstance(node.op, ast.USub):
                    out.append(["neg"])
                elif isinstance(node.op, ast.Not):
                    out.append(["not"])
                elif not isinstance(node.op, ast.UAdd):
                    raise _Unsupported(f"unsupported unary op {type(node.op)}")
        elif isinstance(node, ast.BoolOp):
            if columnar or (
                not scalar_mode
                and not any(_contains_rand_call(v) for v in node.values[1:])
            ):
                # Columnar mode evaluates all operands (no short-circuit);
                # operands after the first are conditional contexts, where
                # rand()/randn() would draw in a different order.
                opname = "band" if isinstance(node.op, ast.And) else "bor"
                for i, value in enumerate(node.values):
                    self.compile_expr(
                        value, out, scalar_mode, columnar, conditional or i > 0
                    )
                    if i > 0:
                        out.append([opname])
            else:
                jump = "jif" if isinstance(node.op, ast.And) else "jit"
                patches = []
                for value in node.values[:-1]:
                    self.compile_expr(value, out, scalar_mode)
                    out.append(["dup"])
                    patch = [jump, None]
                    out.append(patch)
                    patches.append(patch)
                    out.append(["pop"])
                self.compile_expr(node.values[-1], out, scalar_mode)
                for patch in patches:
                    patch[1] = len(out)
        elif isinstance(node, ast.Compare):
            if any(type(op) not in _CMPOPS for op in node.ops):
                raise _Unsupported("unsupported comparison")
            if columnar and not scalar_mode and len(node.ops) == 1:
                # Single comparison: fuse a bare array load on either side.
                cmpname = _CMPOPS[type(node.ops[0])]
                fused = self._fusable_load(node.left)
                if fused is not None:
                    self.compile_expr(
                        node.comparators[0], out, scalar_mode, columnar, conditional
                    )
                    out.append(["cmp_slot_l", cmpname, fused])
                else:
                    fused = self._fusable_load(node.comparators[0])
                    if fused is not None:
                        self.compile_expr(
                            node.left, out, scalar_mode, columnar, conditional
                        )
                        out.append(["cmp_slot_r", cmpname, fused])
                if fused is not None:
                    return
            t_prev = self._temp_slot()
            t_next = self._temp_slot()
            try:
                self._record_temp(t_prev, self._infer(node.left, scalar_mode))
                self._record_temp(
                    t_next, self._infer(node.comparators[0], scalar_mode)
                )
            except Exception:
                self._temp_types_ok = False
            if not scalar_mode and not columnar and len(node.ops) == 1:
                # Direct single comparison (branchless; both operands
                # are always evaluated, as with jump lowering).
                self.compile_expr(node.left, out, scalar_mode, columnar, conditional)
                self.compile_expr(
                    node.comparators[0], out, scalar_mode, columnar, conditional
                )
                out.append(["cmp", _CMPOPS[type(node.ops[0])]])
                return
            self.compile_expr(node.left, out, scalar_mode, columnar, conditional)
            out.append(["store", t_prev, None])
            if columnar or (
                not scalar_mode
                and not any(_contains_rand_call(c) for c in node.comparators[1:])
            ):
                for idx, (op, comparator) in enumerate(
                    zip(node.ops, node.comparators)
                ):
                    self.compile_expr(
                        comparator, out, scalar_mode, columnar, conditional or idx > 0
                    )
                    out.append(["store", t_next, None])
                    out.append(["load", t_prev])
                    out.append(["load", t_next])
                    out.append(["cmp", _CMPOPS[type(op)]])
                    if idx > 0:
                        out.append(["band"])
                    out.append(["load", t_next])
                    out.append(["store", t_prev, None])
            else:
                fail_patches = []
                for op, comparator in zip(node.ops, node.comparators):
                    self.compile_expr(comparator, out, scalar_mode)
                    out.append(["store", t_next, None])
                    out.append(["load", t_prev])
                    out.append(["load", t_next])
                    out.append(["cmp", _CMPOPS[type(op)]])
                    out.append(["dup"])
                    patch = ["jif", None]
                    out.append(patch)
                    fail_patches.append(patch)
                    out.append(["pop"])
                    out.append(["load", t_next])
                    out.append(["store", t_prev, None])
                out.append(["const", "b", True])
                done = ["jump", None]
                out.append(done)
                for patch in fail_patches:
                    patch[1] = len(out)
                out.append(["pop"])
                out.append(["const", "b", False])
                done[1] = len(out)
        elif isinstance(node, ast.IfExp):
            if columnar or (
                not scalar_mode
                and not _contains_rand_call(node.body)
                and not _contains_rand_call(node.orelse)
            ):
                self.compile_expr(node.test, out, scalar_mode, columnar, conditional)
                self.compile_expr(node.body, out, scalar_mode, columnar, True)
                self.compile_expr(node.orelse, out, scalar_mode, columnar, True)
                out.append(["select"])
            else:
                self.compile_expr(node.test, out, scalar_mode)
                else_patch = ["jif", None]
                out.append(else_patch)
                self.compile_expr(node.body, out, scalar_mode)
                end_patch = ["jump", None]
                out.append(end_patch)
                else_patch[1] = len(out)
                self.compile_expr(node.orelse, out, scalar_mode)
                end_patch[1] = len(out)
        elif isinstance(node, ast.Call):
            self._compile_call(node, out, scalar_mode, columnar, conditional)
        else:
            raise _Unsupported(f"unsupported expression node {type(node).__name__}")

    def _compile_call(self, node, out, scalar_mode, columnar=False, conditional=False):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise _Unsupported("unsupported call")
        name = node.func.id
        if columnar and conditional and name in ("rand", "randn"):
            raise _Unsupported("rand() under conditional evaluation in columnar mode")
        var = self.variables.get(name)
        expected = None
        if name in _MATH1 or name in _EXTRA_MATH1 or name in ("int", "ceil", "floor"):
            expected = 1
        elif name == "clip":
            expected = 3
        elif name == "timestep":
            expected = 2
        elif name in ("rand", "randn"):
            if not _rand_is_builtin(name):
                raise _Unsupported(f"{name} implementation replaced")
            expected = 0
        elif var is not None and _is_timedarray(var):
            expected = var.values.ndim
            if len(node.args) != expected:
                raise _Unsupported("TimedArray called with wrong number of arguments")
            for arg in node.args:
                self.compile_expr(arg, out, scalar_mode, columnar, conditional)
            out.append(["call_ta", self._timedarray_slot(name, var), expected])
            return
        if expected is None or len(node.args) != expected:
            raise _Unsupported(f"unsupported function {name}")
        if columnar and not scalar_mode and expected == 1:
            fused = self._fusable_load(node.args[0])
            if fused is not None:
                out.append(["call1_slot", _FUNC_IDS[name], fused])
                return
        for arg in node.args:
            self.compile_expr(arg, out, scalar_mode, columnar, conditional)
        out.append(["call", _FUNC_IDS[name], expected])

    def _fuse_temp_roundtrip(self, statements):
        """Fuse ``_tmp := expr; var = _tmp`` into ``var = expr``.

        Integrator expansions (Euler/RK) constantly produce this pattern;
        fusing it saves a temp store+load (a full column copy in columnar
        mode). Only fires when the temp is not referenced again afterwards
        and is not a template-materialized temp (``_cond``/``_to_record_*``,
        which Python-side template glue reads).
        """
        from brian2.codegen.statements import Statement

        out = []
        i = 0
        while i < len(statements):
            fused = None
            if i + 1 < len(statements):
                cur, nxt = statements[i], statements[i + 1]
                tname = cur.var
                if (
                    cur.op == ":="
                    and nxt.op == "="
                    and nxt.var != tname
                    and str(nxt.expr).strip() == tname
                    and not tname.startswith("_to_record_")
                    and tname != "_cond"
                    and not any(
                        re.search(rf"\b{re.escape(tname)}\b", str(s.expr))
                        for s in statements[i + 2 :]
                    )
                ):
                    fused = Statement(
                        var=nxt.var,
                        op="=",
                        expr=cur.expr,
                        comment=nxt.comment,
                        dtype=nxt.dtype,
                        scalar=nxt.scalar,
                    )
            if fused is not None:
                out.append(fused)
                i += 2
            else:
                out.append(statements[i])
                i += 1
        return out

    # -- typed-IR emission (AST->SSA path) ---------------------------------
    def compile_expr_ir(self, node, scalar_mode, conditional=False):
        """Expression tree for the SSA emitter, mirroring compile_expr's
        validation. Raises _Unsupported where the IR cannot represent
        the node with identical semantics (rand() short-circuit
        positions, subscripts, unknown calls)."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return ("const", "b", node.value)
            if isinstance(node.value, int):
                return ("const", "i", node.value)
            if isinstance(node.value, float):
                return ("const", "f", node.value)
            raise _Unsupported(f"unsupported constant {node.value!r}")
        if isinstance(node, ast.Name):
            idx_name = self._synapse_index_name(node.id)
            if idx_name is not None:
                node.id = idx_name
            if node.id == "i" and node.id not in self.slot_by_name:
                if scalar_mode:
                    raise _Unsupported("index i in scalar statement")
                return ("load_index",)
            return ("load", self._read_slot(node.id, scalar_mode))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return (
                "binop",
                _BINOPS[type(node.op)],
                self.compile_expr_ir(node.left, scalar_mode, conditional),
                self.compile_expr_ir(node.right, scalar_mode, conditional),
            )
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return ("neg", self.compile_expr_ir(node.operand, scalar_mode, conditional))
            if isinstance(node.op, ast.Not):
                return ("not", self.compile_expr_ir(node.operand, scalar_mode, conditional))
            if isinstance(node.op, ast.UAdd):
                return self.compile_expr_ir(node.operand, scalar_mode, conditional)
            raise _Unsupported(f"unsupported unary op {type(node.op)}")
        if isinstance(node, ast.BoolOp):
            if any(_contains_rand_call(v) for v in node.values[1:]):
                raise _Unsupported("rand() under short-circuit in IR")
            op = "band" if isinstance(node.op, ast.And) else "bor"
            return (
                op,
                [
                    self.compile_expr_ir(
                        v, scalar_mode, conditional or i > 0
                    )
                    for i, v in enumerate(node.values)
                ],
            )
        if isinstance(node, ast.Compare):
            if any(type(op) not in _CMPOPS for op in node.ops):
                raise _Unsupported("unsupported comparison op in IR")
            operands = [node.left, *node.comparators]
            if len(node.ops) == 1:
                return (
                    "cmp",
                    _CMPOPS[type(node.ops[0])],
                    self.compile_expr_ir(operands[0], scalar_mode, conditional),
                    self.compile_expr_ir(operands[1], scalar_mode, conditional),
                )
            if any(_contains_rand_call(c) for c in node.comparators[1:]):
                raise _Unsupported("rand() in chained compare in IR")
            parts = [
                (
                    "cmp",
                    _CMPOPS[type(op)],
                    self.compile_expr_ir(
                        operands[idx], scalar_mode, conditional or idx > 0
                    ),
                    self.compile_expr_ir(
                        operands[idx + 1], scalar_mode, conditional or idx > 0
                    ),
                )
                for idx, op in enumerate(node.ops)
            ]
            return ("band", parts)
        if isinstance(node, ast.IfExp):
            if _contains_rand_call(node.body) or _contains_rand_call(node.orelse):
                raise _Unsupported("rand() in ifexp branch in IR")
            return (
                "select",
                self.compile_expr_ir(node.test, scalar_mode, conditional),
                self.compile_expr_ir(node.body, scalar_mode, True),
                self.compile_expr_ir(node.orelse, scalar_mode, True),
            )
        if isinstance(node, ast.Call):
            return self._ir_call(node, scalar_mode, conditional)
        raise _Unsupported(f"unsupported IR expression {type(node).__name__}")

    def _ir_call(self, node, scalar_mode, conditional):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise _Unsupported("unsupported call")
        name = node.func.id
        var = self.variables.get(name)
        expected = None
        if name in _MATH1 or name in _EXTRA_MATH1 or name in ("int", "ceil", "floor"):
            expected = 1
        elif name == "clip":
            expected = 3
        elif name == "timestep":
            expected = 2
        elif name in ("rand", "randn"):
            if not _rand_is_builtin(name):
                raise _Unsupported(f"{name} implementation replaced")
            expected = 0
        elif var is not None and _is_timedarray(var):
            expected = var.values.ndim
            if len(node.args) != expected:
                raise _Unsupported("TimedArray called with wrong number of arguments")
            return (
                "call_ta",
                self._timedarray_slot(name, var),
                [self.compile_expr_ir(a, scalar_mode, conditional) for a in node.args],
            )
        if expected is None or len(node.args) != expected:
            raise _Unsupported(f"unsupported function {name}")
        return (
            "call",
            _FUNC_IDS[name],
            [self.compile_expr_ir(a, scalar_mode, conditional) for a in node.args],
        )

    def compile_statements_ir(self, statements, scalar_mode):
        statements = self._fuse_temp_roundtrip(statements)
        out = []
        for stmt in statements:
            code = str(stmt.expr)
            try:
                tree = ast.parse(code.strip(), mode="eval")
            except SyntaxError as ex:
                raise _Unsupported(f"unparseable expression {code!r}") from ex
            cond_name = self.conditional_write.get(stmt.var)
            if cond_name is not None:
                # Branchless conditional assign (select) is only sound
                # when the value expression draws no randomness: a
                # skipped Cython store also skips its rand() draws.
                # Refractory-guarded updates are the motivating case.
                if scalar_mode:
                    raise _Unsupported("conditional write in scalar IR")
                if _contains_rand_call(tree.body):
                    raise _Unsupported("conditional write with rand() in IR")
                if stmt.op not in (":=", "="):
                    raise _Unsupported("conditional storeop in IR")
                cond_slot = self._read_slot(cond_name, scalar_mode=False)
                slot_id = self._write_slot(stmt.var, scalar_mode)
                expr = self.compile_expr_ir(tree.body, scalar_mode)
                out.append(("assigncond", slot_id, cond_slot, expr))
                continue
            slot_id = self._write_slot(stmt.var, scalar_mode)
            expr = self.compile_expr_ir(tree.body, scalar_mode)
            if stmt.op in (":=", "="):
                out.append(("assign", slot_id, expr))
            elif stmt.op in ("+=", "-=", "*=", "/=", "**=", "%="):
                out.append(("storeop", slot_id, stmt.op[:-1], expr))
            else:
                raise _Unsupported(f"unsupported statement op {stmt.op}")
        return out

    # -- statement compilation ---------------------------------------------
    def compile_statements(self, statements, scalar_mode, columnar=False):
        statements = self._fuse_temp_roundtrip(statements)
        out = []
        for stmt in statements:
            code = str(stmt.expr)
            try:
                tree = ast.parse(code.strip(), mode="eval")
            except SyntaxError as ex:
                raise _Unsupported(f"unparseable expression {code!r}") from ex
            expr_ty = None
            try:
                expr_ty = self._infer(tree.body, scalar_mode)
            except Exception:
                self._temp_types_ok = False
            self.compile_expr(tree.body, out, scalar_mode, columnar)
            cond_name = self.conditional_write.get(stmt.var)
            if cond_name is not None and scalar_mode:
                raise _Unsupported("conditional write in scalar statement")
            cond_slot = (
                self._read_slot(cond_name, scalar_mode=False)
                if cond_name is not None
                else None
            )
            slot_id = self._write_slot(stmt.var, scalar_mode)
            if expr_ty is not None and self._slot_kind(slot_id) == "temp":
                if stmt.op in ("+=", "-=", "*=", "/=", "**=", "%="):
                    cur = self.temp_types.get(slot_id)
                    if stmt.op == "/=":
                        result_ty = "F"
                    elif cur == "I" and expr_ty == "I":
                        result_ty = "I"
                    elif cur is None:
                        result_ty = expr_ty
                    else:
                        result_ty = "F"
                    self._record_temp(slot_id, result_ty)
                else:
                    self._record_temp(slot_id, expr_ty)
            if columnar and not scalar_mode and self._slot_kind(slot_id) == "scalar_array":
                raise _Unsupported("vector store to scalar variable in columnar mode")
            if stmt.op in (":=", "="):
                out.append(["store", slot_id, cond_slot])
            elif stmt.op in ("+=", "-=", "*=", "/=", "**=", "%="):
                if columnar:
                    opname = {"+": "add", "-": "sub", "*": "mul", "/": "div",
                              "**": "pow", "%": "mod"}[stmt.op[:-1]]
                    out.append(["load", slot_id])
                    out.append([opname])
                    out.append(["store", slot_id, cond_slot])
                else:
                    out.append(["store_op", slot_id, stmt.op[:-1], cond_slot])
            else:
                raise _Unsupported(f"unsupported statement op {stmt.op}")
        return [tuple(instr) for instr in out]


def _build_program(captured, variables, variable_indices, owner, device):
    scalar_code = captured.scalar_code or {}
    vector_code = captured.vector_code or {}
    blocks = set(scalar_code) | set(vector_code)
    if blocks - {None}:
        raise _Unsupported(f"multiple code blocks {blocks} not supported")
    generator = captured.generator
    conditional_write = (
        generator.get_conditional_write_vars() if generator is not None else {}
    )
    builder = _Builder(variables, variable_indices, conditional_write, owner, device)
    scalar_prog = builder.compile_statements(scalar_code.get(None) or [], True)
    vector_prog = builder.compile_statements(vector_code.get(None) or [], False)
    # Dual emission: typed IR for the direct SSA emitter, sharing the
    # builder's slot table. Best-effort: any failure leaves the
    # bytecode paths (VM/scalar JIT/vec2) as they were.
    ir_scalar_prog = ir_vector_prog = None
    try:
        ir_scalar_prog = builder.compile_statements_ir(
            scalar_code.get(None) or [], True
        )
        ir_vector_prog = builder.compile_statements_ir(
            vector_code.get(None) or [], False
        )
    except _Unsupported as e:
        if os.environ.get("BRIAN_RUST_JIT_DEBUG"):
            print(f"brian2-rustrt: IR unsupported: {e}")
        ir_scalar_prog = ir_vector_prog = None
    except Exception:
        if os.environ.get("BRIAN_RUST_JIT_DEBUG"):
            import traceback

            traceback.print_exc()
        ir_scalar_prog = ir_vector_prog = None
    # The former columnar (whole-array) translation is gone: the Cranelift
    # JIT covers these programs, and the scalar VM is the fallback. The
    # columnar=True paths in compile_expr are retained but unused.
    columnar_prog = None
    slots = builder.finalize_slots()
    return _BuiltProgram(
        scalar_prog,
        vector_prog,
        slots,
        dict(builder.slot_by_name),
        columnar_prog,
        builder.temp_types_list(),
        ir_scalar_prog,
        ir_vector_prog,
    )


def _load_extension():
    import importlib

    try:
        return importlib.import_module("brian2._rustrt")
    except ImportError as ex:
        raise ImportError(
            "The Rust runtime target requires the compiled extension "
            "'brian2._rustrt'. Build it with dev/build_rust_rt.sh "
            "(see DECISIONS.md)."
        ) from ex


def _make_numpy_fallback(captured, owner, variables, variable_indices,
                         template_name, name):
    """Construct a numpy code object through the standard machinery."""
    from brian2.codegen.runtime.numpy_rt.numpy_rt import NumpyCodeObject
    from brian2.devices.device import get_device

    generator = captured.generator
    if generator is not None:
        abstract_code = generator._abstract_code
        override_conditional_write = generator.override_conditional_write
    else:
        # Defensive: reconstruct abstract code from the captured
        # statements (scalar block first, as templates execute it).
        lines = []
        for block in (captured.scalar_code, captured.vector_code):
            for stmts in (block or {}).values():
                for stmt in stmts:
                    op = "=" if stmt.op == ":=" else stmt.op
                    lines.append(f"{stmt.var} {op} {stmt.expr}")
        abstract_code = "\n".join(lines)
        override_conditional_write = None
    # Upstream create_codeobj auto-registers a numpy implementation
    # from the Python callable only when the target starts as numpy;
    # when it switches a rust code object to the numpy fallback class
    # it does not, so do it here (same mutation upstream performs).
    from brian2.core.functions import Function

    for var in variables.values():
        if isinstance(var, Function) and var.pyfunc is not None:
            try:
                var.implementations[NumpyCodeObject]
            except KeyError:
                var.implementations.add_numpy_implementation(var.pyfunc)
    return get_device().code_object(
        owner=owner,
        name=name,
        abstract_code=abstract_code,
        variables=variables,
        template_name=template_name,
        variable_indices=variable_indices,
        codeobj_class=NumpyCodeObject,
        template_kwds=dict(captured.template_kwds),
        override_conditional_write=override_conditional_write,
        compiler_kwds={},
    )


class RustCodeObject(CodeObject):
    """Execute an operation with the Rust bytecode VM (see module docstring)."""

    generator_class = RustCodeGenerator
    class_name = "rust"
    templater = _RustTemplater()

    @classmethod
    def is_available(cls):
        try:
            import brian2._rustrt  # noqa: F401
        except ImportError:
            return False
        return True

    @classmethod
    def supports_template(cls, template_name):
        return template_name in SUPPORTED_TEMPLATES

    @classmethod
    def supports_function(cls, value):
        if _is_timedarray(value):
            return True
        return any(
            value is DEFAULT_FUNCTIONS[name]
            for name in SUPPORTED_FUNCTIONS
            if name in DEFAULT_FUNCTIONS
        )

    def __new__(cls, owner, code, variables, variable_indices, template_name,
                template_source, compiler_kwds, name="rust_code_object*"):
        # `code` is a _CapturedCode produced by our template callable. Probe
        # compilation here so unsupported operations fall back to numpy.
        from brian2.devices.device import get_device

        try:
            built = _build_program(
                code, variables, variable_indices, owner, get_device()
            )
        except _Unsupported as exc:
            # Never fall back silently inside a hot loop: surface it
            # (once per template) so users can tell why a model is
            # slow. Brian2's logger dedupes with once=True.
            logger.warning(
                f"rust target: falling back to NumPy for template "
                f"'{template_name}' ({exc}); this operation will run "
                f"per-op in Python instead of the Rust engine",
                once=True,
            )
            return _make_numpy_fallback(
                code, owner, variables, variable_indices, template_name, name
            )
        self = super().__new__(cls)
        self._built = built
        # Capture scalar recorded source variables now: CodeObject
        # creation replaces their entries in the variables dict with
        # recording arrays before __init__ runs _setup_materialize.
        self._scalar_sources = {}
        for name in variables:
            if name.startswith("_to_record_"):
                varname = name[len("_to_record_") :]
                src = variables.get("_source_" + varname, variables.get(varname))
                if src is not None and getattr(src, "scalar", False):
                    self._scalar_sources[name] = src
        return self

    def __init__(self, owner, code, variables, variable_indices, template_name,
                 template_source, compiler_kwds, name="rust_code_object*"):
        check_compiler_kwds(compiler_kwds, [], "rust")
        from brian2.devices.device import get_device

        self.device = get_device()
        self.namespace = {}
        CodeObject.__init__(
            self, owner, code, variables, variable_indices, template_name,
            template_source, compiler_kwds=compiler_kwds, name=name,
        )
        self._template_kwds = code.template_kwds
        built = getattr(self, "_built", None)
        if built is None:  # constructed without going through __new__ probe
            built = _build_program(
                code, variables, variable_indices, owner, self.device
            )
        self._built = built
        ext = _load_extension()
        device = self.device
        self._scratches = {}
        if not hasattr(self, "_scalar_sources"):
            self._scalar_sources = {}
        self._materialize = []
        self._materialize_spec = []
        self._cache = {}
        self._setup_materialize(built)
        self._program = ext.compile_program(
            built.scalar_prog,
            built.vector_prog,
            built.slots,
            built.temp_types,
            self._domain_spec(),
            self._materialize_spec,
            device.rand_buffer,
            device.rand_buffer_index,
            device.randn_buffer,
            device.randn_buffer_index,
            # Vector kernels (Cranelift F64X2 and the AVX emitter)
            # pay off for stateupdate and threshold loops, which both
            # iterate the full range domain.
            self.template_name in ("stateupdate", "threshold"),
            built.ir_scalar_prog,
            built.ir_vector_prog,
            self.template_name,
            -1,
            0,
        )
        # For the synapses template the spike queue object is stored
        # directly in the variables dict (Variables.add_object).
        self._queue = (
            self.variables.get("_queue") if self.template_name == "synapses" else None
        )
        _install_span_hook()

    # -- helpers ------------------------------------------------------------
    def _setup_materialize(self, built):
        names = []
        if self.template_name == "threshold":
            names = ["_cond"]
            n = self._domain_n()
            self._scratches["_cond"] = np.zeros(n, dtype=bool)
        elif self.template_name == "statemonitor":
            recorded = self._template_kwds.get("_recorded_variables") or {}
            names = [f"_to_record_{v}" for v in recorded]
            if not names:
                names = [v for v in self.variables if v.startswith("_to_record_")]
            n = len(np.asarray(self.device.get_value(self.variables["_indices"])))
            for name in names:
                var = self.variables[name]
                self._scratches[name] = np.empty(n, dtype=var.dtype)
        elif self.template_name == "spikemonitor":
            recorded = self._template_kwds.get("record_variables") or {}
            names = [f"_to_record_{v}" for v in recorded]
            if not names:
                names = [v for v in self.variables if v.startswith("_to_record_")]
            n = int(self._scalar_value("_source_N")) + 1
            for name in names:
                var = self.variables[name]
                self._scratches[name] = np.empty(n, dtype=var.dtype)
        for name in names:
            slot_id = built.slot_by_name.get(name)
            if slot_id is not None:
                self._materialize.append((slot_id, self._scratches[name]))
                var = self.variables[name]
                self._materialize_spec.append((slot_id, _dtype_tag(var.dtype)))
            # Capture scalar source variables for broadcast recording
            # (see _scalar_record_value). The source variable must be
            # resolved now: after creation, Brian2 replaces entries in
            # the code object's variables dict with recording arrays.
            if name.startswith("_to_record_"):
                src = self.variables.get(name[len("_to_record_") :])
                if src is not None and getattr(src, "scalar", False):
                    self._scalar_sources[name] = src

    def _domain_spec(self):
        """Domain array dtype for JIT compilation, or None to disable JIT."""
        template = self.template_name
        if template in ("stateupdate", "threshold"):
            return "range"
        if template == "synapses":
            # SpikeQueue.peek() returns an int32 synapse-id array.
            return "i32"
        var = None
        if template in ("reset", "spikemonitor"):
            var = self._template_kwds.get("eventspace_variable")
        elif template == "statemonitor":
            var = self.variables.get("_indices")
        if var is None:
            return None
        return {4: "i32", 8: "i64"}.get(np.dtype(var.dtype).itemsize)

    def _scalar_value(self, varname):
        var = self.variables[varname]
        if isinstance(var, Constant):
            return var.get_value()
        return np.asarray(self.device.get_value(var))[0]

    # -- per-run caches -----------------------------------------------------
    # Arrays/scalars that cannot change during a run segment (eventspace,
    # index arrays, group sizes) are fetched once per segment instead of
    # on every timestep; the cache is cleared on before_run. Time-varying
    # scalars (t, _clock_t) and growable monitor arrays are never cached.
    def _cached_array(self, key, varname):
        arr = self._cache.get(key)
        if arr is None:
            arr = np.asarray(self.device.get_value(self.variables[varname]))
            self._cache[key] = arr
        return arr

    def _cached_scalar(self, varname):
        key = ("scalar", varname)
        if key not in self._cache:
            self._cache[key] = self._scalar_value(varname)
        return self._cache[key]

    def _domain_n(self):
        return int(self._cached_scalar("N"))

    def _eventspace(self):
        arr = self._cache.get("eventspace")
        if arr is None:
            var = self._template_kwds["eventspace_variable"]
            arr = np.asarray(self.device.get_value(var))
            self._cache["eventspace"] = arr
        return arr

    def compile_block(self, block):
        return None

    def compile(self):
        self.compiled_code = {b: None for b in ("before_run", "run", "after_run")}

    # -- execution ------------------------------------------------------------
    def run_block(self, block):
        if block == "before_run":
            self._cache.clear()
            if self.template_name == "synapses_push_spikes":
                self.owner.initialise_queue()
            return None
        if block == "after_run":
            session = _session_for(self)
            if session is not None and (self is session.leader or self == session.leader):
                for s in session.all_sessions:
                    _flush_span(s)
            if self.template_name == "threshold":
                self._eventspace()[-1] = 0
            return None
        if block != "run":
            return None
        session = _session_for(self)
        if session is not None and session.active:
            tick = int(session.timestep_arr[0])
            if tick <= session.last_tick:
                # Already executed (this tick by the leader, or a
                # future tick inside a multi-step burst).
                return None
            if (self is session.leader or self == session.leader) and tick == session.last_tick + 1:
                fires = _breakpoint_fires(session, tick)
                if fires:
                    # A Python breakpoint may run later this tick and
                    # read monitor arrays: publish rows through tick-1.
                    _flush_all_sessions(session)
                    session.rust.run_step(tick)
                    session.last_tick = tick
                    # Also publish this tick's rows for breakpoints
                    # scheduled after this segment.
                    _flush_all_sessions(session)
                else:
                    # Burst: execute consecutive steps inside Rust
                    # until the next breakpoint tick (exclusive).
                    # Brian2's loop still visits every tick; those
                    # calls no-op via tick <= last_tick above.
                    n = _burst_len(session, tick)
                    if n > 1:
                        done = int(session.rust.run_steps(tick, n))
                        session.last_tick = tick + done - 1
                    else:
                        session.rust.run_step(tick)
                        session.last_tick = tick
                return None
            # Schedule assumption violated (gap or non-leader first):
            # flush buffered monitor rows, then use per-op dispatch
            # for this segment (sibling segments keep spanning).
            session.active = False
            _flush_span(session)
        template = self.template_name
        if template == "stateupdate":
            self._program.execute(self._domain_n(), None, self._materialize)
        elif template == "threshold":
            self._run_threshold()
        elif template == "reset":
            events = self._eventspace()
            self._program.execute(0, events[: int(events[-1])], self._materialize)
        elif template == "statemonitor":
            self._run_statemonitor()
        elif template == "spikemonitor":
            self._run_spikemonitor()
        elif template == "synapses":
            self._run_synapses()
        elif template == "synapses_push_spikes":
            self.owner.push_spikes()
        else:  # pragma: no cover - rerouted to fallback during creation
            raise RuntimeError(f"Rust target does not implement {template}")
        return None

    def _run_threshold(self):
        # Compaction of the materialized _cond scratch into the
        # eventspace (and refractory bookkeeping) happens in Rust.
        uses_refractory = bool(self._template_kwds.get("_uses_refractory"))
        compact = (
            self._scratches["_cond"],
            self._eventspace(),
            self._cached_array("not_refractory", "not_refractory")
            if uses_refractory
            else None,
            self._cached_array("lastspike", "lastspike") if uses_refractory else None,
            float(self._scalar_value("t")) if uses_refractory else 0.0,
        )
        self._program.execute(
            self._domain_n(), None, self._materialize, compact
        )

    def _run_statemonitor(self):
        owner = self.owner
        t_var = self.variables["t"]
        dyn_t = self.device.get_value(t_var, access_data=False)
        owner.resize(len(dyn_t) + 1)
        indices = self._cached_array("_indices", "_indices")
        self._program.execute(0, indices, self._materialize)
        t_data = np.asarray(self.device.get_value(t_var))
        t_data[-1] = self._scalar_value("_clock_t")
        for name, scratch in self._scratches.items():
            varname = name[len("_to_record_"):]
            # Scalar source variables are only materialized at index 0
            # (their statements are scalar-code only); broadcast the
            # scalar value over the whole scratch row.
            value = _scalar_record_value(self, varname)
            if value is not None:
                scratch[:] = value
            dyn = np.asarray(self.device.get_value(self.variables[varname]))
            dyn[-1, :] = scratch

    def _run_spikemonitor(self):
        eventspace = self._eventspace()
        n_events = int(eventspace[-1])
        if n_events == 0:
            return
        events = eventspace[:n_events]
        start = int(self._cached_scalar("_source_start"))
        stop = int(self._cached_scalar("_source_stop"))
        if start != 0 or stop != int(self._cached_scalar("_source_N")):
            events = events[(events >= start) & (events < stop)]
            n_events = len(events)
            if n_events == 0:
                return
        curlen = int(self._cached_array("N_array", "N")[0])
        newlen = curlen + n_events
        self.owner.resize(newlen)
        self._cached_array("N_array", "N")[0] = newlen
        self._program.execute(0, events, self._materialize)
        for name, scratch in self._scratches.items():
            varname = name[len("_to_record_"):]
            dyn = np.asarray(self.device.get_value(self.variables[varname]))
            dyn[curlen:newlen] = scratch[:n_events]
        count = self._cached_array("count", "count")
        count[events - start] += 1

    def _run_synapses(self):
        # Mirror of the runtime templates: execute the on_pre/on_post
        # body once per ready synapse (in queue order), then advance
        # the queue -- also when nothing is ready, to keep the delay
        # buckets in step.
        queue = self._queue
        spiking = queue.peek()
        if len(spiking):
            arr = np.ascontiguousarray(spiking, dtype=np.int32)
            self._program.execute(0, arr, self._materialize)
        queue.advance()


# -- Span sessions: Rust-owned timestep loop for eligible networks -------
#
# Maximal contiguous stretches of Rust operations on a single Clock
# run their whole timestep inside Rust (`SpanSession.run_step`,
# driven by the segment's first-scheduled code object, its "leader")
# instead of paying per-operation Python dispatch; the remaining
# participants no-op for that tick. Non-Rust objects
# (network_operation callbacks, other clocks, fallback code objects)
# are breakpoints: the schedule is split into segments at each
# breakpoint, breakpoints keep their normal Python/per-op execution,
# and segment leaders flush buffered monitor rows around breakpoint
# firing ticks so callbacks that read monitor arrays see up-to-date
# data. Sessions are prepared from a device `network_before_run`
# hook (installed lazily on first Rust code object creation).
# Monitor recordings are buffered in Rust and flushed into the
# device arrays at segment end (or when a span is abandoned mid-run).


class _SpanSession:
    def __init__(self, rust, leader, timestep_arr, statemonitors, spikemonitors):
        self.rust = rust
        self.leader = leader
        self.timestep_arr = timestep_arr
        # Ticks are 0-based and global across run segments; the
        # next step to execute is timestep_arr[0] at build time.
        self.last_tick = int(timestep_arr[0]) - 1
        self.active = True
        self.flushed = False
        self.statemonitors = statemonitors  # [(codeobj, [varnames])]
        self.spikemonitors = spikemonitors  # [(codeobj, [varnames])]
        # Partial spans: breakpoint (non-Rust) objects split the
        # schedule into segments; `periods` holds each breakpoint's
        # firing period in main-clock ticks (None = unknown/always),
        # and `all_sessions` links sibling segments for flushing.
        self.periods = []
        self.all_sessions = [self]
        self._codeobjs = []  # all participant code objects (builder-filled)
        # Multi-step bursts are only sound when no participant reads
        # clock time: Brian2's Python loop owns the t/timestep
        # variables and would not advance them inside a burst.
        self.burst_ok = False
        # Last tick (exclusive) of the current run segment, from
        # Clock._i_end at build time; bursts must not cross it.
        self.end_tick = None


# Sessions are rebuilt at every run segment; the generation stamps
# per-codeobject resolution cache entries (_session_for).
_SPAN_GENERATION = [0]


def _session_for(codeobj):
    # Brian2 stores weakref proxies in obj.code_objects, while
    # execution calls the referent code objects directly — identity
    # (id) lookups miss. Resolve by equality against participant
    # proxies (proxy __eq__ forwards to the referent), then cache
    # the answer on the code object for this generation.
    cached = getattr(codeobj, "_rust_span_session_cached", None)
    if cached is not None and cached[0] == _SPAN_GENERATION[0]:
        return cached[1]
    sessions = getattr(codeobj.device, "_rust_span_all", None) or []
    found = None
    for session in sessions:
        for co in session._codeobjs:
            if co is codeobj or co == codeobj:
                found = session
                break
        if found is not None:
            break
    try:
        codeobj._rust_span_session_cached = (_SPAN_GENERATION[0], found)
    except Exception:
        pass
    return found


def _breakpoint_fires(session, tick):
    for p in session.periods:
        if p is None:
            return True
        r = tick % p
        if r == 0 or r == p - 1:
            return True
    return False


def _burst_len(session, tick):
    """Steps the leader may burst from `tick` (inclusive) without
    crossing a breakpoint firing tick. Firing ticks flush monitor
    buffers around their step, so bursts stop before them."""
    if os.environ.get("BRIAN_RUST_NO_BURST") or not session.burst_ok:
        return 1
    periods = session.periods or []
    if any(p is None for p in periods):
        return 1
    if not periods:
        n = 4096
    else:
        t0 = tick + 1
        nxt = None
        for p in periods:
            r = t0 % p
            cand = t0 + min((p - r) % p, ((p - 1) - r) % p)
            nxt = cand if nxt is None else min(nxt, cand)
        n = max(1, nxt - tick)
    if session.end_tick is not None:
        n = min(n, max(1, session.end_tick - tick))
    return n


def _flush_all_sessions(session):
    for s in session.all_sessions:
        if s.active and not s.flushed:
            _flush_span_buffers(s)


def _participant_spec(codeobj):
    template = codeobj.template_name
    extras = {}
    domain_n = 0
    if template == "stateupdate":
        domain_n = codeobj._domain_n()
    elif template == "threshold":
        domain_n = codeobj._domain_n()
        uses_refractory = bool(codeobj._template_kwds.get("_uses_refractory"))
        extras = {
            "cond": codeobj._scratches["_cond"],
            "eventspace": codeobj._eventspace(),
            "not_refractory": codeobj._cached_array("not_refractory", "not_refractory")
            if uses_refractory
            else None,
            "lastspike": codeobj._cached_array("lastspike", "lastspike")
            if uses_refractory
            else None,
        }
    elif template == "reset":
        extras = {"eventspace": codeobj._eventspace()}
    elif template == "statemonitor":
        extras = {
            "indices": codeobj._cached_array("_indices", "_indices"),
            "scratches": [
                (name[len("_to_record_") :], arr)
                for name, arr in codeobj._scratches.items()
            ],
        }
    elif template == "spikemonitor":
        extras = {
            "eventspace": codeobj._eventspace(),
            "start": int(codeobj._cached_scalar("_source_start")),
            "stop": int(codeobj._cached_scalar("_source_stop")),
            "count": codeobj._cached_array("count", "count"),
            "scratches": [
                (name[len("_to_record_") :], arr)
                for name, arr in codeobj._scratches.items()
            ],
        }
    elif template == "synapses":
        extras = {"queue": codeobj._queue}
    elif template == "synapses_push_spikes":
        # The owner is the SynapticPathway; Rust calls its push_spikes()
        # once per tick.
        extras = {"pathway": codeobj.owner}
    spec = (codeobj._program, template, domain_n, codeobj._materialize, extras)
    varnames = [name for name, _arr in extras.get("scratches", [])]
    return spec, varnames


def _obj_clock(obj):
    return getattr(obj, "clock", None) or obj._clock


def _breakpoint_period(obj, main_clock):
    """Firing period of a breakpoint object in main-clock ticks
    (None = flush conservatively on every tick)."""
    bp_clock = _obj_clock(obj)
    if bp_clock is main_clock:
        return 1
    try:
        ratio = float(bp_clock.dt_) / float(main_clock.dt_)
    except Exception:
        return None
    if ratio < 1.0:
        return 1
    p = int(round(ratio))
    if p < 1 or abs(ratio - p) > 1e-9:
        return None
    return p


def _try_fuse_su_thr(su_co, thr_co):
    """Build a fused stateupdate+threshold program sharing one slot
    table (span sessions only; per-op paths keep the individual
    programs). Returns (program, materialize) or None to decline.

    The fused vector program loads each state variable once per chunk
    instead of once per operation — the same fusion cpp_standalone's
    generated loops exploit. Only adjacent (SU, threshold) pairs for
    the same group are fused, and only when neither side draws
    randomness (the fused bytecode feeds the parallel rand guard)."""
    try:
        if su_co.variables.get("v") is None or (
            su_co.variables.get("v") is not thr_co.variables.get("v")
        ):
            return None
        for co in (su_co, thr_co):
            for instr in co._built.vector_prog or []:
                if instr and isinstance(instr[0], str) and "rand" in instr[0]:
                    return None
        variables = {**su_co.variables, **thr_co.variables}
        indices = {**su_co.variable_indices, **thr_co.variable_indices}
        cond_write = {}
        for co in (su_co, thr_co):
            gen = co.code.generator
            if gen is not None:
                cond_write.update(gen.get_conditional_write_vars())
        builder = _Builder(variables, indices, cond_write, su_co.owner, su_co.device)
        su_scalar = list(su_co.code.scalar_code.get(None) or [])
        su_vector = list(su_co.code.vector_code.get(None) or [])
        thr_scalar = list(thr_co.code.scalar_code.get(None) or [])
        thr_vector = list(thr_co.code.vector_code.get(None) or [])
        scalar_prog = builder.compile_statements(su_scalar + thr_scalar, True)
        vector_prog = builder.compile_statements(su_vector + thr_vector, False)
        try:
            ir_scalar = builder.compile_statements_ir(su_scalar + thr_scalar, True)
            ir_vector = builder.compile_statements_ir(su_vector + thr_vector, False)
        except Exception:
            return None
        slots = builder.finalize_slots()
        cond_slot = builder.slot_by_name.get("_cond")
        if cond_slot is None:
            return None
        temp_types = builder.temp_types_list()
        device = su_co.device
        program = _load_extension().compile_program(
            scalar_prog,
            vector_prog,
            slots,
            temp_types,
            "range",
            [(cond_slot, _dtype_tag(thr_co.variables["_cond"].dtype))],
            device.rand_buffer,
            device.rand_buffer_index,
            device.randn_buffer,
            device.randn_buffer_index,
            True,
            ir_scalar,
            ir_vector,
            "fused_su_thr",
            # Direct spike emission: the AVX kernel appends spiking
            # indices to the eventspace in-kernel instead of
            # materializing _cond. Eventspace element size from the
            # threshold codeobject's eventspace array.
            cond_slot,
            int(np.asarray(thr_co._eventspace()).dtype.itemsize),
        )
        return program, [(cond_slot, thr_co._scratches["_cond"])]
    except Exception:
        if os.environ.get("BRIAN_RUST_JIT_DEBUG"):
            import traceback

            traceback.print_exc()
        return None


def _build_span_sessions(network):
    """Build one span session per maximal contiguous segment of
    eligible (Rust, main-clock) objects in schedule order. Ineligible
    objects (custom run, non-Rust code objects, other clocks) are
    breakpoints: they keep per-op/Python execution, and segment
    leaders flush monitor buffers around their firing ticks."""
    from brian2.core.base import BrianObject
    from brian2.core.clocks import Clock
    from brian2.devices.device import get_device

    active = [obj for obj in network.sorted_objects if obj.active]
    if not active:
        return []
    # Main clock: the clock of the first plain-run object with code
    # objects (custom-run objects such as network_operations carry
    # their own clocks and must not win this choice).
    main_clock = None
    for obj in active:
        if isinstance(obj, Clock):
            continue
        if type(obj).run is BrianObject.run and obj.code_objects:
            main_clock = _obj_clock(obj)
            break
    if main_clock is None:
        for obj in active:
            if not isinstance(obj, Clock):
                main_clock = _obj_clock(obj)
                break
    if main_clock is None or not isinstance(main_clock, Clock):
        return []

    def eligible(obj):
        if _obj_clock(obj) is not main_clock:
            return False
        if type(obj).run is not BrianObject.run:
            return False
        for codeobj in obj.code_objects:
            if not isinstance(codeobj, RustCodeObject):
                return False
            if codeobj.template_name not in SUPPORTED_TEMPLATES:
                return False
        return True

    segments = []
    current = []
    periods = []
    for obj in active:
        if isinstance(obj, Clock):
            continue
        if type(obj).run is BrianObject.run and not obj.code_objects:
            continue  # inert container: no per-tick effect
        if eligible(obj):
            current.append(obj)
        else:
            if current:
                segments.append(current)
                current = []
            periods.append(_breakpoint_period(obj, main_clock))
    if current:
        segments.append(current)
    if not segments:
        return []

    ext = _load_extension()
    timestep_arr = np.asarray(get_device().get_value(main_clock.variables["timestep"]))
    sessions = []
    for segment in segments:
        entries = []  # (codeobj, spec, varnames) in schedule order
        statemonitors = []
        spikemonitors = []
        for obj in segment:
            for codeobj in obj.code_objects:
                spec, varnames = _participant_spec(codeobj)
                entries.append((codeobj, spec, varnames))
                if codeobj.template_name == "statemonitor":
                    statemonitors.append((codeobj, varnames))
                elif codeobj.template_name == "spikemonitor":
                    spikemonitors.append((codeobj, varnames))
        codeobjs = [co for co, _spec, _vn in entries]
        leader = codeobjs[0] if codeobjs else None
        # Fuse adjacent (stateupdate, threshold) pairs where possible.
        specs = []
        i = 0
        while i < len(entries):
            co, spec, _vn = entries[i]
            if (
                co.template_name == "stateupdate"
                and i + 1 < len(entries)
                and entries[i + 1][0].template_name == "threshold"
            ):
                fused = _try_fuse_su_thr(co, entries[i + 1][0])
                if fused is not None:
                    program, materialize = fused
                    thr_extras = entries[i + 1][1][4]
                    specs.append(
                        (program, "fused_su_thr", spec[2], materialize, thr_extras)
                    )
                    i += 2
                    continue
            specs.append(spec)
            i += 1
        if leader is None:
            continue
        rust_session = ext.SpanSession(specs, float(main_clock.dt_))
        # Publish the clock arrays so burst steps observe correct
        # t/timestep values (Brian2's loop is value-driven, so
        # Rust-set values compose with its advance() calls).
        t_arr = np.asarray(get_device().get_value(main_clock.variables["t"]))
        rust_session.set_clock_arrays(timestep_arr, t_arr)
        session = _SpanSession(
            rust_session, leader, timestep_arr, statemonitors, spikemonitors
        )
        session._codeobjs = codeobjs
        # Bursts are only sound for single-clock networks: the
        # Python loop owns multi-clock advancement, and a burst
        # collapses many loop iterations into one. (Clock-time
        # reads are handled by set_clock_arrays per step.)
        session.burst_ok = len(getattr(network, "_clocks", set())) == 1
        session.end_tick = getattr(main_clock, "_i_end", None)
        sessions.append(session)
    for session in sessions:
        session.periods = periods
        session.all_sessions = sessions
    return sessions


def _prepare_span(network):
    from brian2.devices.device import get_device

    _SPAN_GENERATION[0] += 1
    device = get_device()
    sessions = []
    if not os.environ.get("BRIAN_RUST_NO_SPAN"):
        try:
            sessions = _build_span_sessions(network)
        except Exception:
            sessions = []
    # No id()-keyed session map: Brian2 code_objects are weakref
    # proxies while execution uses referents (see _session_for,
    # which resolves by equality with a generation-stamped cache).
    # Legacy single-session attribute (first segment).
    device._rust_span_session = sessions[0] if sessions else None
    device._rust_span_all = sessions
    if sessions and os.environ.get("BRIAN_RUST_JIT_DEBUG"):
        print(
            f"brian2-rustrt: span session active ({len(sessions)} segment(s))",
            file=__import__("sys").stderr,
        )


def _session_codeobjs(session):
    # All code objects covered by this session (leader annotation is
    # via session.leader; the mapping is keyed by every participant).
    return session._codeobjs


def _scalar_record_value(codeobj, varname):
    """Current value of a scalar recorded variable, or None.

    Scalar source variables (e.g. a constant synapse delay) generate
    scalar-code-only monitor statements, so the materialized scratch
    row only receives element 0; callers broadcast the scalar value.
    The source variable was captured at code-object creation
    (_scalar_sources), before Brian2 replaced the variables-dict
    entry with the recording array.
    """
    var = getattr(codeobj, "_scalar_sources", {}).get("_to_record_" + varname)
    if var is not None:
        return np.asarray(codeobj.device.get_value(var))
    # Fallback: the built slot for the source variable is a
    # scalar_array slot holding the live size-1 device array.
    built = getattr(codeobj, "_built", None)
    if built is not None:
        # Monitor statements reference the source as "_source_<var>".
        slot_id = built.slot_by_name.get(
            "_source_" + varname, built.slot_by_name.get(varname)
        )
        if slot_id is not None and built.slots[slot_id][0] == "scalar_array":
            return np.asarray(built.slots[slot_id][2])
    return None


def _scalar_only_recorded(codeobj, varname):
    """True if the _to_record_<varname> slot is written by the scalar
    program only (scalar source variable): per-step snapshots then
    only carry index 0 and must be broadcast over the row."""
    built = getattr(codeobj, "_built", None)
    if built is None:
        return False
    rec_slot = built.slot_by_name.get("_to_record_" + varname)
    if rec_slot is None:
        return False

    def writes(prog):
        return any(
            len(instr) > 1 and instr[0] in ("store", "store_op") and instr[1] == rec_slot
            for instr in prog
        )

    return writes(built.scalar_prog) and not writes(built.vector_prog)


def _flush_span(session):
    if session.flushed:
        return
    session.flushed = True
    # Deactivate so later direct code-object calls (e.g.
    # StateMonitor.record_single_timestep) take the per-op path
    # instead of running another span step into a flushed session.
    session.active = False
    _flush_span_buffers(session)


def _flush_span_buffers(session):
    """Write buffered monitor rows into the device arrays (non-terminal:
    the session stays active; used before Python breakpoints that may
    read monitor data mid-run)."""
    for (codeobj, varnames), (t_arr, recs) in zip(
        session.statemonitors, session.rust.take_statemonitors()
    ):
        if len(t_arr) == 0:
            continue
        owner = codeobj.owner
        t_var = codeobj.variables["t"]
        dyn_t = codeobj.device.get_value(t_var, access_data=False)
        old = len(dyn_t)
        owner.resize(old + len(t_arr))
        t_data = np.asarray(codeobj.device.get_value(t_var))
        t_data[old:] = t_arr
        for varname, rec in zip(varnames, recs):
            # Scalar-program-only recordings (scalar source variables):
            # only index 0 was materialized per step; broadcast each
            # row's own index-0 snapshot over the row.
            if _scalar_only_recorded(codeobj, varname):
                rows = rec.reshape(len(t_arr), -1)
                rows[:] = rows[:, [0]]
            dyn = np.asarray(codeobj.device.get_value(codeobj.variables[varname]))
            dyn[old:] = rec.reshape(len(t_arr), -1)
    for (codeobj, varnames), (i_arr, _t_arr, recs) in zip(
        session.spikemonitors, session.rust.take_spikemonitors()
    ):
        if len(i_arr) == 0:
            continue
        owner = codeobj.owner
        n_array = codeobj._cached_array("N_array", "N")
        old = int(n_array[0])
        owner.resize(old + len(i_arr))
        n_array[0] = old + len(i_arr)
        # record=False monitors have no "i"/"t" variables; the Rust
        # side still buffers them, but there is nowhere to write.
        if "i" in codeobj.variables:
            dyn_i = np.asarray(codeobj.device.get_value(codeobj.variables["i"]))
            dyn_i[old : old + len(i_arr)] = i_arr
        if "t" in codeobj.variables:
            dyn_t = np.asarray(codeobj.device.get_value(codeobj.variables["t"]))
            dyn_t[old : old + len(i_arr)] = _t_arr
        for varname, rec in zip(varnames, recs):
            dyn = np.asarray(codeobj.device.get_value(codeobj.variables[varname]))
            dyn[old : old + len(i_arr)] = rec


def _install_span_hook():
    # Patch the RuntimeDevice class (not the instance, which may not
    # exist yet at import time): Network.before_run's device_override
    # dispatch finds the attribute on the class.
    from brian2.devices.device import RuntimeDevice

    if "network_before_run" in RuntimeDevice.__dict__:
        return

    def network_before_run(self, network, run_namespace):
        from brian2.core.network import Network

        Network.before_run.original_function(network, run_namespace)
        _prepare_span(network)

    RuntimeDevice.network_before_run = network_before_run


# Fallback target for operations this target cannot execute (see the hook in
# ``brian2.codegen.codeobject.create_runner_codeobj``).
from brian2.codegen.runtime.numpy_rt.numpy_rt import NumpyCodeObject

RustCodeObject.fallback_codeobj_class = NumpyCodeObject

# Register implementations for the supported standard functions so that the
# usual availability check in `create_runner_codeobj` passes; the VM itself
# only relies on the function names.
for _fname in SUPPORTED_FUNCTIONS:
    _fn = DEFAULT_FUNCTIONS.get(_fname)
    if _fn is not None:
        _fn.implementations.add_implementation(
            RustCodeGenerator, code=_fn.pyfunc
        )

codegen_targets.add(RustCodeObject)

# Install the span-session hook at import time: code objects are only
# created inside Network.before_run, which is exactly when the
# device-override dispatch happens — installing lazily from code-object
# creation would miss the first run segment.
_install_span_hook()
