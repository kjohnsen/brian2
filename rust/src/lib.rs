//! Bytecode VM executing Brian2 operations without compiling model code.
//!
//! A `Program` holds a scalar and a vector instruction sequence decoded once
//! from Brian2's statement lists, plus slots describing the variables they
//! operate on (numpy arrays are accessed through cached data pointers; the
//! owning Python objects are kept alive by the slots). `execute` runs the
//! scalar program once, then the vector program for every element of the
//! domain (a range or an index array). Random draws use the runtime device's
//! own `rand`/`randn` buffers with the same refill protocol as the Cython
//! target (refill in place with `numpy.random` when the index wraps to 0),
//! so seeded runs reproduce the Cython target's random stream exactly as
//! long as draw order matches.

use cranelift::ir::InstBuilder as _;
use cranelift::settings::Configurable as _;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift::ir::condcodes::{FloatCC, IntCC};
use cranelift::ir::types as ctypes;
use cranelift::ir::{AbiParam, BlockArg, FuncRef, MemFlags, Signature, Type, UserFuncName};
use cranelift::ir::Value as IrValue;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module as _, default_libcall_names};
use numpy::{PyArray, PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

mod avx;

#[derive(Clone, Copy, Debug, PartialEq)]
enum DType {
    F64,
    F32,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
}

impl DType {
    fn from_tag(tag: &str) -> PyResult<Self> {
        Ok(match tag {
            "f64" => DType::F64,
            "f32" => DType::F32,
            "i64" => DType::I64,
            "i32" => DType::I32,
            "i16" => DType::I16,
            "i8" => DType::I8,
            "u64" => DType::U64,
            "u32" => DType::U32,
            "u16" => DType::U16,
            "u8" => DType::U8,
            "bool" => DType::Bool,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown dtype tag {other}"
                )))
            }
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum Value {
    F(f64),
    I(i64),
    B(bool),
}

impl Value {
    fn to_f64(self) -> f64 {
        match self {
            Value::F(x) => x,
            Value::I(x) => x as f64,
            Value::B(b) => if b { 1.0 } else { 0.0 },
        }
    }
    fn to_i64(self) -> i64 {
        match self {
            Value::F(x) => x as i64,
            Value::I(x) => x,
            Value::B(b) => if b { 1 } else { 0 },
        }
    }
    fn to_bool(self) -> bool {
        match self {
            Value::F(x) => x != 0.0,
            Value::I(x) => x != 0,
            Value::B(b) => b,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Arith {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Mod,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Cmp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

#[derive(Clone, Copy, Debug)]
enum Instr {
    Const(Value),
    Load(usize),
    Store { slot: usize, cond: Option<usize> },
    StoreOp { slot: usize, op: Arith, cond: Option<usize> },
    LoadIndex,
    Dup,
    Pop,
    Jump(usize),
    JumpIfFalse(usize),
    JumpIfTrue(usize),
    Neg,
    Not,
    BinOp(Arith),
    Cmp(Cmp),
    Band,
    Bor,
    Select,
    BinOpSlotL { op: Arith, slot: usize },
    BinOpSlotR { op: Arith, slot: usize },
    CmpSlotL { op: Cmp, slot: usize },
    CmpSlotR { op: Cmp, slot: usize },
    NegSlot { slot: usize },
    NotSlot { slot: usize },
    Call1Slot { func: u8, slot: usize },
    Call { func: u8, argc: u8 },
    CallTa { slot: usize, argc: u8 },
}

enum Slot {
    Const(Value),
    ScalarArray {
        ptr: *mut u8,
        dtype: DType,
        py_obj: Py<PyAny>,
    },
    Array {
        ptr: *mut u8,
        dtype: DType,
        dynamic: bool,
        index_slot: i32,
        py_obj: Py<PyAny>,
    },
    Temp,
    TimedArray {
        ptr: *const f64,
        rows: usize,
        cols: usize, // 0 => 1-D
        epsilon: f64,
        k: f64,
        py_obj: Py<PyAny>,
    },
}

/// Extract (pointer, dtype, length) from a numpy array, trying typed views.
fn array_ptr(obj: &Bound<'_, PyAny>) -> PyResult<(*mut u8, DType, usize)> {
    macro_rules! try_t {
        ($t:ty, $d:expr) => {
            if let Ok(arr) = obj.cast::<PyArray<$t, numpy::Ix1>>() {
                // All arrays passed here are contiguous base arrays or
                // contiguous slices thereof (device-owned buffers, event
                // slices), never strided views.
                let view = unsafe { arr.as_array() };
                return Ok((
                    view.as_ptr() as *mut u8,
                    $d,
                    view.len(),
                ));
            }
        };
    }
    try_t!(f64, DType::F64);
    try_t!(f32, DType::F32);
    try_t!(i64, DType::I64);
    try_t!(i32, DType::I32);
    try_t!(i16, DType::I16);
    try_t!(i8, DType::I8);
    try_t!(u64, DType::U64);
    try_t!(u32, DType::U32);
    try_t!(u16, DType::U16);
    try_t!(u8, DType::U8);
    try_t!(bool, DType::Bool);
    Err(pyo3::exceptions::PyValueError::new_err(
        "expected a numpy array with a supported dtype",
    ))
}

fn read_value(ptr: *const u8, dtype: DType, idx: usize) -> Value {
    unsafe {
        match dtype {
            DType::F64 => Value::F(*(ptr as *const f64).add(idx)),
            DType::F32 => Value::F(*(ptr as *const f32).add(idx) as f64),
            DType::I64 => Value::I(*(ptr as *const i64).add(idx)),
            DType::I32 => Value::I(*(ptr as *const i32).add(idx) as i64),
            DType::I16 => Value::I(*(ptr as *const i16).add(idx) as i64),
            DType::I8 => Value::I(*(ptr as *const i8).add(idx) as i64),
            DType::U64 => Value::I(*(ptr as *const u64).add(idx) as i64),
            DType::U32 => Value::I(*(ptr as *const u32).add(idx) as i64),
            DType::U16 => Value::I(*(ptr as *const u16).add(idx) as i64),
            DType::U8 => Value::I(*(ptr as *const u8).add(idx) as i64),
            DType::Bool => Value::B(*(ptr as *const bool).add(idx)),
        }
    }
}

fn write_value(ptr: *mut u8, dtype: DType, idx: usize, val: Value) {
    unsafe {
        match dtype {
            DType::F64 => *(ptr as *mut f64).add(idx) = val.to_f64(),
            DType::F32 => *(ptr as *mut f32).add(idx) = val.to_f64() as f32,
            DType::I64 => *(ptr as *mut i64).add(idx) = val.to_i64(),
            DType::I32 => *(ptr as *mut i32).add(idx) = val.to_i64() as i32,
            DType::I16 => *(ptr as *mut i16).add(idx) = val.to_i64() as i16,
            DType::I8 => *(ptr as *mut i8).add(idx) = val.to_i64() as i8,
            DType::U64 => *(ptr as *mut u64).add(idx) = val.to_i64() as u64,
            DType::U32 => *(ptr as *mut u32).add(idx) = val.to_i64() as u32,
            DType::U16 => *(ptr as *mut u16).add(idx) = val.to_i64() as u16,
            DType::U8 => *(ptr as *mut u8).add(idx) = val.to_i64() as u8,
            DType::Bool => *(ptr as *mut bool).add(idx) = val.to_bool(),
        }
    }
}

/// Brian2/Cython integer modulo is Euclidean: `((a % b) + b) % b` with
/// truncating `%` (cython_generator), unlike Rust's `wrapping_rem`.
fn euclid_rem(a: i64, b: i64) -> i64 {
    a.wrapping_rem(b).wrapping_add(b).wrapping_rem(b)
}

fn arith(op: Arith, a: Value, b: Value) -> Value {
    match op {
        Arith::Div => Value::F(a.to_f64() / b.to_f64()),
        Arith::Pow => {
            if let (Value::I(x), Value::I(y)) = (a, b) {
                if (0..=u32::MAX as i64).contains(&y) {
                    return Value::I(x.wrapping_pow(y as u32));
                }
            }
            Value::F(a.to_f64().powf(b.to_f64()))
        }
        Arith::Mod => match (a, b) {
            (Value::I(x), Value::I(y)) => Value::I(euclid_rem(x, y)),
            _ => {
                let (x, y) = (a.to_f64(), b.to_f64());
                // Python-style float modulo (sign of the divisor)
                Value::F(x - y * (x / y).floor())
            }
        },
        _ => match (a, b) {
            (Value::I(x), Value::I(y)) => Value::I(match op {
                Arith::Add => x.wrapping_add(y),
                Arith::Sub => x.wrapping_sub(y),
                Arith::Mul => x.wrapping_mul(y),
                _ => unreachable!(),
            }),
            _ => {
                let (x, y) = (a.to_f64(), b.to_f64());
                Value::F(match op {
                    Arith::Add => x + y,
                    Arith::Sub => x - y,
                    Arith::Mul => x * y,
                    _ => unreachable!(),
                })
            }
        },
    }
}

struct RandState {
    rand_ptr: *mut f64,
    rand_idx: *mut i32,
    randn_ptr: *mut f64,
    randn_idx: *mut i32,
    size: usize,
    // Keeps the four device buffers alive for the raw pointers above.
    owners: Vec<Py<PyAny>>,
}

#[pyclass(unsendable)]
struct Program {
    scalar_prog: Vec<Instr>,
    vector_prog: Vec<Instr>,
    // Columnar (whole-array) translation of the vector program, if the
    // program is eligible; otherwise execution uses the scalar vector_prog.
    slots: Vec<Slot>,
    rand: RandState,
    // Static temp-slot types and domain kind from Python, plus the
    // materialized-temp dtypes, used by the Cranelift JIT translator.
    temp_types: Vec<Option<Ty>>,
    domain_spec: DomainSpec,
    mat_dtypes: Vec<Option<DType>>,
    // Typed-IR (SSA) entry points from the shared thread-local
    // JITModule (never freed), when the Python builder dual-emitted
    // IR and translation succeeded. The bytecode JIT was removed;
    // the VM (scalar_prog/vector_prog) is the only fallback.
    ir_scalar: Option<usize>,
    ir_vector: Option<usize>,
    // F64X2 version of the IR vector program (range domains only).
    ir_vector2: Option<usize>,
    // AVX2/AVX-512 version of the IR vector program (range domains,
    // call-free straight-line subset); preferred over ir_vector2 for
    // the bulk of the domain when present. Temp buffers for it use a
    // lanes*8-byte stride and one extra scratch slot.
    avx_addr: Option<usize>,
    avx_lanes: usize,
    // Direct-emission AVX variant (addr, lanes, ev element size):
    // appends spiking indices to the eventspace in-kernel instead
    // of materializing _cond. Serial path only for now; the
    // parallel path keeps the _cond kernel + parallel compaction.
    avx_direct: Option<(usize, usize, usize)>,
    // True when the vector program may run on disjoint domain chunks in
    // parallel (see prog_parallel_ok and the Range-spec/domain checks).
    vector_parallel_ok: bool,
    // Brian2 template this program was built for ("stateupdate",
    // "threshold", "reset", ...; "fused_su_thr" for span-fused
    // programs). Used to gate index-domain parallelism (resetter
    // domains are unique-index eventspaces by construction).
    template_name: String,
    // True when neither bytecode program draws randomness (chunked
    // parallel execution would otherwise interleave RNG draws).
    prog_no_rand: bool,
}

fn decode_instrs(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Instr>> {
    let items: Vec<Bound<'_, PyAny>> = obj.extract()?;
    let mut out = Vec::with_capacity(items.len());
    for item in &items {
        let t = item.cast::<PyTuple>()?;
        let op: String = t.get_item(0)?.extract()?;
        let instr = match op.as_str() {
            "const" => {
                let tag: String = t.get_item(1)?.extract()?;
                let val = t.get_item(2)?;
                Instr::Const(match tag.as_str() {
                    "f" => Value::F(val.extract()?),
                    "i" => Value::I(val.extract()?),
                    _ => Value::B(val.extract()?),
                })
            }
            "load" => Instr::Load(t.get_item(1)?.extract()?),
            "store" => Instr::Store {
                slot: t.get_item(1)?.extract()?,
                cond: t.get_item(2)?.extract()?,
            },
            "store_op" => Instr::StoreOp {
                slot: t.get_item(1)?.extract()?,
                op: parse_arith(t.get_item(2)?.extract::<String>()?.as_str())?,
                cond: t.get_item(3)?.extract()?,
            },
            "load_index" => Instr::LoadIndex,
            "dup" => Instr::Dup,
            "pop" => Instr::Pop,
            "jump" => Instr::Jump(t.get_item(1)?.extract()?),
            "jif" => Instr::JumpIfFalse(t.get_item(1)?.extract()?),
            "jit" => Instr::JumpIfTrue(t.get_item(1)?.extract()?),
            "neg" => Instr::Neg,
            "not" => Instr::Not,
            "add" => Instr::BinOp(Arith::Add),
            "sub" => Instr::BinOp(Arith::Sub),
            "mul" => Instr::BinOp(Arith::Mul),
            "div" => Instr::BinOp(Arith::Div),
            "pow" => Instr::BinOp(Arith::Pow),
            "mod" => Instr::BinOp(Arith::Mod),
            "cmp" => Instr::Cmp(parse_cmp(t.get_item(1)?.extract::<String>()?.as_str())?),
            "band" => Instr::Band,
            "bor" => Instr::Bor,
            "select" => Instr::Select,
            "binop_slot_l" => Instr::BinOpSlotL {
                op: parse_arith_name(t.get_item(1)?.extract::<String>()?.as_str())?,
                slot: t.get_item(2)?.extract()?,
            },
            "binop_slot_r" => Instr::BinOpSlotR {
                op: parse_arith_name(t.get_item(1)?.extract::<String>()?.as_str())?,
                slot: t.get_item(2)?.extract()?,
            },
            "cmp_slot_l" => Instr::CmpSlotL {
                op: parse_cmp(t.get_item(1)?.extract::<String>()?.as_str())?,
                slot: t.get_item(2)?.extract()?,
            },
            "cmp_slot_r" => Instr::CmpSlotR {
                op: parse_cmp(t.get_item(1)?.extract::<String>()?.as_str())?,
                slot: t.get_item(2)?.extract()?,
            },
            "neg_slot" => Instr::NegSlot { slot: t.get_item(1)?.extract()? },
            "not_slot" => Instr::NotSlot { slot: t.get_item(1)?.extract()? },
            "call1_slot" => Instr::Call1Slot {
                func: t.get_item(1)?.extract()?,
                slot: t.get_item(2)?.extract()?,
            },
            "call" => Instr::Call {
                func: t.get_item(1)?.extract()?,
                argc: t.get_item(2)?.extract()?,
            },
            "call_ta" => Instr::CallTa {
                slot: t.get_item(1)?.extract()?,
                argc: t.get_item(2)?.extract()?,
            },
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown instruction {other}"
                )))
            }
        };
        out.push(instr);
    }
    Ok(out)
}

fn parse_arith(s: &str) -> PyResult<Arith> {
    Ok(match s {
        "+" => Arith::Add,
        "-" => Arith::Sub,
        "*" => Arith::Mul,
        "/" => Arith::Div,
        "**" => Arith::Pow,
        "%" => Arith::Mod,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown arith op {other}"
            )))
        }
    })
}

fn parse_arith_name(s: &str) -> PyResult<Arith> {
    Ok(match s {
        "add" => Arith::Add,
        "sub" => Arith::Sub,
        "mul" => Arith::Mul,
        "div" => Arith::Div,
        "pow" => Arith::Pow,
        "mod" => Arith::Mod,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown arith op name {other}"
            )))
        }
    })
}

fn parse_cmp(s: &str) -> PyResult<Cmp> {
    Ok(match s {
        "lt" => Cmp::Lt,
        "le" => Cmp::Le,
        "gt" => Cmp::Gt,
        "ge" => Cmp::Ge,
        "eq" => Cmp::Eq,
        "ne" => Cmp::Ne,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown cmp op {other}"
            )))
        }
    })
}

fn decode_slots(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Slot>> {
    let items: Vec<Bound<'_, PyAny>> = obj.extract()?;
    let mut out = Vec::with_capacity(items.len());
    for item in &items {
        let t = item.cast::<PyTuple>()?;
        let kind: String = t.get_item(0)?.extract()?;
        let slot = match kind.as_str() {
            "const" => {
                let tag: String = t.get_item(1)?.extract()?;
                let val = t.get_item(2)?;
                Slot::Const(match tag.as_str() {
                    "f" => Value::F(val.extract()?),
                    "i" => Value::I(val.extract()?),
                    _ => Value::B(val.extract()?),
                })
            }
            "scalar_array" | "array" => {
                let dtag: String = t.get_item(1)?.extract()?;
                let dtype = DType::from_tag(&dtag)?;
                let arr = t.get_item(2)?;
                let (ptr, adtype, _) = array_ptr(&arr)?;
                if adtype != dtype {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "slot dtype {dtag} does not match array dtype"
                    )));
                }
                let py_obj = arr.unbind();
                if kind == "scalar_array" {
                    Slot::ScalarArray { ptr, dtype, py_obj }
                } else {
                    Slot::Array {
                        ptr,
                        dtype,
                        dynamic: t.get_item(3)?.extract()?,
                        index_slot: t.get_item(4)?.extract()?,
                        py_obj,
                    }
                }
            }
            "temp" => Slot::Temp,
            "timedarray" => {
                let arr = t.get_item(1)?;
                let (ptr, adtype, _) = array_ptr(&arr)?;
                if adtype != DType::F64 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "TimedArray values must be float64",
                    ));
                }
                let dt: f64 = t.get_item(4)?.extract()?;
                let k: i64 = t.get_item(5)?.extract()?;
                Slot::TimedArray {
                    ptr: ptr as *const f64,
                    rows: t.get_item(2)?.extract()?,
                    cols: t.get_item(3)?.extract()?,
                    epsilon: dt / k as f64,
                    k: k as f64,
                    py_obj: arr.unbind(),
                }
            }
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown slot kind {other}"
                )))
            }
        };
        out.push(slot);
    }
    Ok(out)
}

// ---------- Typed SSA IR (milestone 4) ----------
//
// The Python builder dual-emits this tree IR alongside the bytecode
// (sharing one slot table); this section decodes it and translates it
// straight to Cranelift SSA on top of the same Translator helpers the
// bytecode translator uses. Any decode/translation failure simply
// leaves the bytecode paths in charge. Compiled functions live in one
// shared thread-local JITModule that is never freed, so the raw entry
// points stay valid for the life of the process.

#[derive(Clone, Debug)]
enum IrExpr {
    ConstF(f64),
    ConstI(i64),
    ConstB(bool),
    Load(usize),
    LoadIndex,
    BinOp { op: Arith, a: Box<IrExpr>, b: Box<IrExpr> },
    Cmp { op: Cmp, a: Box<IrExpr>, b: Box<IrExpr> },
    Band(Vec<IrExpr>),
    Bor(Vec<IrExpr>),
    Select { c: Box<IrExpr>, a: Box<IrExpr>, b: Box<IrExpr> },
    Neg(Box<IrExpr>),
    Not(Box<IrExpr>),
    Call { func: u8, args: Vec<IrExpr> },
    CallTa { slot: usize, args: Vec<IrExpr> },
}

#[derive(Clone, Debug)]
enum IrStmt {
    Assign { slot: usize, value: IrExpr },
    // Conditional assign (refractory guard): stores `value` only where
    // the cond slot is true, else keeps the current slot value. The
    // builder only emits this for draw-free value expressions, so the
    // branchless select preserves RNG draw order. Cond true = store.
    AssignCond { slot: usize, cond_slot: usize, value: IrExpr },
    StoreOp { slot: usize, op: Arith, value: IrExpr },
}

fn ir_arith(s: &str) -> Option<Arith> {
    Some(match s {
        "add" | "+" => Arith::Add,
        "sub" | "-" => Arith::Sub,
        "mul" | "*" => Arith::Mul,
        "div" | "/" => Arith::Div,
        "pow" | "**" => Arith::Pow,
        "mod" | "%" => Arith::Mod,
        _ => return None,
    })
}

fn ir_cmp_op(s: &str) -> Option<Cmp> {
    Some(match s {
        "lt" | "<" => Cmp::Lt,
        "le" | "<=" => Cmp::Le,
        "gt" | ">" => Cmp::Gt,
        "ge" | ">=" => Cmp::Ge,
        "eq" | "==" => Cmp::Eq,
        "ne" | "!=" => Cmp::Ne,
        _ => return None,
    })
}

fn decode_ir_expr(obj: &Bound<'_, PyAny>) -> Option<IrExpr> {
    let t = obj.cast::<PyTuple>().ok()?;
    let tag: String = t.get_item(0).ok()?.extract().ok()?;
    let item = |i: usize| t.get_item(i).ok();
    match tag.as_str() {
        "const" => {
            let kind: String = item(1)?.extract().ok()?;
            match kind.as_str() {
                "f" => Some(IrExpr::ConstF(item(2)?.extract().ok()?)),
                "i" => Some(IrExpr::ConstI(item(2)?.extract().ok()?)),
                "b" => Some(IrExpr::ConstB(item(2)?.extract().ok()?)),
                _ => None,
            }
        }
        "load" => Some(IrExpr::Load(item(1)?.extract().ok()?)),
        "load_index" => Some(IrExpr::LoadIndex),
        "neg" => Some(IrExpr::Neg(Box::new(decode_ir_expr(&item(1)?)?))),
        "not" => Some(IrExpr::Not(Box::new(decode_ir_expr(&item(1)?)?))),
        "binop" => Some(IrExpr::BinOp {
            op: ir_arith(&item(1)?.extract::<String>().ok()?)?,
            a: Box::new(decode_ir_expr(&item(2)?)?),
            b: Box::new(decode_ir_expr(&item(3)?)?),
        }),
        "cmp" => Some(IrExpr::Cmp {
            op: ir_cmp_op(&item(1)?.extract::<String>().ok()?)?,
            a: Box::new(decode_ir_expr(&item(2)?)?),
            b: Box::new(decode_ir_expr(&item(3)?)?),
        }),
        "band" | "bor" => {
            let list: Vec<Bound<'_, PyAny>> = item(1)?.extract().ok()?;
            if list.is_empty() {
                return None;
            }
            let mut vals = Vec::with_capacity(list.len());
            for v in &list {
                vals.push(decode_ir_expr(v)?);
            }
            Some(if tag == "band" {
                IrExpr::Band(vals)
            } else {
                IrExpr::Bor(vals)
            })
        }
        "select" => Some(IrExpr::Select {
            c: Box::new(decode_ir_expr(&item(1)?)?),
            a: Box::new(decode_ir_expr(&item(2)?)?),
            b: Box::new(decode_ir_expr(&item(3)?)?),
        }),
        "call" => {
            let list: Vec<Bound<'_, PyAny>> = item(2)?.extract().ok()?;
            let mut args = Vec::with_capacity(list.len());
            for a in &list {
                args.push(decode_ir_expr(a)?);
            }
            Some(IrExpr::Call {
                func: u8::try_from(item(1)?.extract::<i32>().ok()?).ok()?,
                args,
            })
        }
        "call_ta" => {
            let list: Vec<Bound<'_, PyAny>> = item(2)?.extract().ok()?;
            let mut args = Vec::with_capacity(list.len());
            for a in &list {
                args.push(decode_ir_expr(a)?);
            }
            Some(IrExpr::CallTa {
                slot: item(1)?.extract().ok()?,
                args,
            })
        }
        _ => None,
    }
}

fn decode_ir_program(obj: &Bound<'_, PyAny>) -> Option<Vec<IrStmt>> {
    if obj.is_none() {
        return None;
    }
    let items: Vec<Bound<'_, PyAny>> = obj.extract().ok()?;
    let mut out = Vec::with_capacity(items.len());
    for item in &items {
        let t = item.cast::<PyTuple>().ok()?;
        let tag: String = t.get_item(0).ok()?.extract().ok()?;
        match tag.as_str() {
            "assign" => out.push(IrStmt::Assign {
                slot: t.get_item(1).ok()?.extract().ok()?,
                value: decode_ir_expr(&t.get_item(2).ok()?)?,
            }),
            "assigncond" => out.push(IrStmt::AssignCond {
                slot: t.get_item(1).ok()?.extract().ok()?,
                cond_slot: t.get_item(2).ok()?.extract().ok()?,
                value: decode_ir_expr(&t.get_item(3).ok()?)?,
            }),
            "storeop" => out.push(IrStmt::StoreOp {
                slot: t.get_item(1).ok()?.extract().ok()?,
                op: ir_arith(&t.get_item(2).ok()?.extract::<String>().ok()?)?,
                value: decode_ir_expr(&t.get_item(3).ok()?)?,
            }),
            _ => return None,
        }
    }
    Some(out)
}

fn ir_enabled() -> bool {
    // Kill switch mirroring BRIAN_RUST_NO_SPAN / BRIAN_RUST_NO_VEC2:
    // with it set, execution uses the bytecode JIT/VM paths only.
    std::env::var_os("BRIAN_RUST_NO_IR").is_none()
}

static IR_FN_COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    static IR_MODULE: std::cell::RefCell<Option<JITModule>> =
        const { std::cell::RefCell::new(None) };
}

fn with_ir_module<R>(
    f: impl FnOnce(&mut JITModule) -> Result<R, String>,
) -> Result<R, String> {
    IR_MODULE.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            *guard = Some(make_jit_module()?);
        }
        f(guard.as_mut().unwrap())
    })
}

// Band/Bor operands: integer/bool values pass through raw (mirroring
// the bytecode Band/Bor lowering); float operands are normalized to
// 0/1, matching C semantics for `&&`/`||`.
fn ir_bool_operand(
    tr: &mut Translator,
    v: (IrValue, Ty),
) -> Result<(IrValue, Ty), String> {
    if v.1 == Ty::F {
        if tr.vec2 {
            // No vector fcmp lowering; leave float bool ops to the
            // scalar paths.
            return Err("vec2 IR bool float operand".into());
        }
        let z = tr.fconst(0.0);
        let c = tr.bcx.ins().fcmp(FloatCC::NotEqual, v.0, z);
        Ok((tr.bcx.ins().uextend(ctypes::I64, c), Ty::B))
    } else {
        Ok(v)
    }
}

// Opt-in FMA fusion for Add/Sub with a Mul operand (IR path only,
// BRIAN_RUST_FMA=1). Returns Ok(None) without emitting anything when
// the pattern does not match; when it matches, each subexpression is
// emitted exactly once. Only float computations fuse (any float
// operand promotes the whole expression, mirroring binop_ir).
fn emit_ir_fma(
    tr: &mut Translator,
    op: Arith,
    a: &IrExpr,
    b: &IrExpr,
) -> Result<Option<(IrValue, Ty)>, String> {
    // kind: 0 = mul + other, 1 = mul - other, 2 = other + mul, 3 = other - mul
    let (m1, m2, other, kind) = match (a, b) {
        (IrExpr::BinOp { op: Arith::Mul, a: m1, b: m2 }, o) => (
            m1,
            m2,
            o,
            if matches!(op, Arith::Add) { 0 } else { 1 },
        ),
        (o, IrExpr::BinOp { op: Arith::Mul, a: m1, b: m2 }) => (
            m1,
            m2,
            o,
            if matches!(op, Arith::Add) { 2 } else { 3 },
        ),
        _ => return Ok(None),
    };
    let m1v = emit_ir_expr(tr, m1)?;
    let m2v = emit_ir_expr(tr, m2)?;
    let ov = emit_ir_expr(tr, other)?;
    if m1v.1 != Ty::F && m2v.1 != Ty::F && ov.1 != Ty::F {
        // Integer arithmetic: unfused path on the emitted values.
        let mul = tr.binop_ir(Arith::Mul, m1v, m2v)?;
        let r = match kind {
            0 | 2 => tr.binop_ir(Arith::Add, mul, ov)?,
            1 => tr.binop_ir(Arith::Sub, mul, ov)?,
            _ => tr.binop_ir(Arith::Sub, ov, mul)?,
        };
        return Ok(Some(r));
    }
    let x = tr.to_f64(m1v);
    let y = tr.to_f64(m2v);
    let o = tr.to_f64(ov);
    let r = match kind {
        0 | 2 => tr.bcx.ins().fma(x, y, o),
        1 => {
            let no = tr.bcx.ins().fneg(o);
            tr.bcx.ins().fma(x, y, no)
        }
        _ => {
            let nx = tr.bcx.ins().fneg(x);
            tr.bcx.ins().fma(nx, y, o)
        }
    };
    Ok(Some((r, Ty::F)))
}

fn emit_ir_expr(tr: &mut Translator, e: &IrExpr) -> Result<(IrValue, Ty), String> {
    Ok(match e {
        IrExpr::ConstF(x) => {
            let s = tr.fconst(*x);
            let s = tr.splat1(s, Ty::F);
            (s, Ty::F)
        }
        IrExpr::ConstI(v) => (tr.viconst(*v), Ty::I),
        IrExpr::ConstB(b) => (tr.viconst(if *b { 1 } else { 0 }), Ty::B),
        IrExpr::Load(slot) => tr.load_slot(*slot)?,
        IrExpr::LoadIndex => {
            if tr.vec2 {
                // Two consecutive domain indices as I64X2 (mirrors the
                // bytecode LoadIndex vec2 lowering).
                let dv = tr.domain_value()?;
                let base = tr.bcx.ins().splat(ctypes::I64X2, dv);
                let z = tr.viconst(0);
                let one = tr.iconst(1);
                let off = tr.bcx.ins().insertlane(z, one, 1);
                (tr.bcx.ins().iadd(base, off), Ty::I)
            } else {
                (tr.domain_value()?, Ty::I)
            }
        }
        IrExpr::BinOp { op, a, b } => {
            if fma_enabled() && matches!(*op, Arith::Add | Arith::Sub) {
                if let Some(r) = emit_ir_fma(tr, *op, a, b)? {
                    r
                } else {
                    let av = emit_ir_expr(tr, a)?;
                    let bv = emit_ir_expr(tr, b)?;
                    tr.binop_ir(*op, av, bv)?
                }
            } else {
                let av = emit_ir_expr(tr, a)?;
                let bv = emit_ir_expr(tr, b)?;
                tr.binop_ir(*op, av, bv)?
            }
        }
        IrExpr::Cmp { op, a, b } => {
            let av = emit_ir_expr(tr, a)?;
            let bv = emit_ir_expr(tr, b)?;
            tr.cmp_ir(*op, av, bv)
        }
        IrExpr::Band(vals) => {
            let mut acc: Option<(IrValue, Ty)> = None;
            for v in vals {
                let ev = emit_ir_expr(tr, v)?;
                let x = ir_bool_operand(tr, ev)?;
                acc = Some(match acc {
                    None => x,
                    Some(a) => (tr.bcx.ins().band(a.0, x.0), Ty::B),
                });
            }
            acc.ok_or("empty IR band")?
        }
        IrExpr::Bor(vals) => {
            let mut acc: Option<(IrValue, Ty)> = None;
            for v in vals {
                let ev = emit_ir_expr(tr, v)?;
                let x = ir_bool_operand(tr, ev)?;
                acc = Some(match acc {
                    None => x,
                    Some(a) => (tr.bcx.ins().bor(a.0, x.0), Ty::B),
                });
            }
            acc.ok_or("empty IR bor")?
        }
        IrExpr::Select { c, a, b } => {
            let cv = emit_ir_expr(tr, c)?;
            let av = emit_ir_expr(tr, a)?;
            let bv = emit_ir_expr(tr, b)?;
            tr.select_ir(cv, av, bv)?
        }
        IrExpr::Neg(x) => {
            let v = emit_ir_expr(tr, x)?;
            tr.neg_ir(v)
        }
        IrExpr::Not(x) => {
            let v = emit_ir_expr(tr, x)?;
            tr.not_ir(v)?
        }
        IrExpr::Call { func, args } => {
            if tr.vec2 && !matches!(*func, 3 | 13 | 19) {
                // Only sqrt (3), fabs (13) and timestep (19) have
                // vector forms (mirrors the bytecode dispatch gate).
                return Err("vec2 IR call".into());
            }
            let mut vs = Vec::with_capacity(args.len());
            for a in args {
                vs.push(emit_ir_expr(tr, a)?);
            }
            tr.call_ir(*func, vs)?
        }
        IrExpr::CallTa { slot, args } => {
            if tr.vec2 {
                return Err("vec2 IR timedarray call".into());
            }
            let mut vs = Vec::with_capacity(args.len());
            for a in args {
                vs.push(emit_ir_expr(tr, a)?);
            }
            tr.call_ta_ir(*slot, vs)?
        }
    })
}

fn emit_ir_stmt(tr: &mut Translator, stmt: &IrStmt) -> Result<(), String> {
    match stmt {
        IrStmt::Assign { slot, value } => {
            let v = emit_ir_expr(tr, value)?;
            tr.store_slot(*slot, v)
        }
        IrStmt::AssignCond { slot, cond_slot, value } => {
            let c = tr.load_slot(*cond_slot)?;
            let cur = tr.load_slot(*slot)?;
            let v = emit_ir_expr(tr, value)?;
            let r = tr.select_ir(c, v, cur)?;
            tr.store_slot(*slot, r)
        }
        IrStmt::StoreOp { slot, op, value } => {
            let cur = tr.load_slot(*slot)?;
            let v = emit_ir_expr(tr, value)?;
            let r = tr.binop_ir(*op, cur, v)?;
            tr.store_slot(*slot, r)
        }
    }
}

fn compile_ir_program(
    stmts: &[IrStmt],
    slots: &[Slot],
    temp_types: &[Option<Ty>],
    spec: DomainSpec,
    mat_dtypes: &[Option<DType>],
    vec2: bool,
) -> Result<usize, String> {
    with_ir_module(|module| {
        let n = IR_FN_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let name = format!("brian_ir_{n}");
        let mut sig = module.make_signature();
        for _ in 0..8 {
            sig.params.push(AbiParam::new(ctypes::I64));
        }
        let func_id = module
            .declare_function(&name, Linkage::Local, &sig)
            .map_err(|e| format!("{e}"))?;
        let mut ctx = module.make_context();
        ctx.func.signature = sig.clone();
        ctx.func.name = UserFuncName::user(0, func_id.as_u32());
        let mut fctx = FunctionBuilderContext::new();
        let mut bcx = FunctionBuilder::new(&mut ctx.func, &mut fctx);

        // Declare imported functions and record their FuncRefs (same
        // declarations as the bytecode translator).
        let mut frefs: std::collections::HashMap<String, FuncRef> =
            std::collections::HashMap::new();
        let decl1 = |module: &mut JITModule,
                     bcx: &mut FunctionBuilder,
                     name: &str,
                     frefs: &mut std::collections::HashMap<String, FuncRef>|
         -> Result<(), String> {
            let s = Signature {
                params: vec![AbiParam::new(ctypes::F64)],
                returns: vec![AbiParam::new(ctypes::F64)],
                call_conv: sig.call_conv,
            };
            let id = module
                .declare_function(name, Linkage::Import, &s)
                .map_err(|e| format!("{e}"))?;
            let fr = module.declare_func_in_func(id, &mut bcx.func);
            frefs.insert(name.to_string(), fr);
            Ok(())
        };
        for name in MATH1_NAMES {
            if name != "sqrt" {
                decl1(module, &mut bcx, name, &mut frefs)?;
            }
        }
        decl1(module, &mut bcx, "log1p", &mut frefs)?;
        decl1(module, &mut bcx, "expm1", &mut frefs)?;
        {
            let s = Signature {
                params: vec![AbiParam::new(ctypes::F64), AbiParam::new(ctypes::F64)],
                returns: vec![AbiParam::new(ctypes::F64)],
                call_conv: sig.call_conv,
            };
            let id = module
                .declare_function("pow", Linkage::Import, &s)
                .map_err(|e| format!("{e}"))?;
            let fr = module.declare_func_in_func(id, &mut bcx.func);
            frefs.insert("pow".to_string(), fr);
        }
        {
            let s = Signature {
                params: vec![AbiParam::new(ctypes::I64), AbiParam::new(ctypes::I64)],
                returns: vec![AbiParam::new(ctypes::F64)],
                call_conv: sig.call_conv,
            };
            let id = module
                .declare_function("brian_rand_draw", Linkage::Import, &s)
                .map_err(|e| format!("{e}"))?;
            let fr = module.declare_func_in_func(id, &mut bcx.func);
            frefs.insert("brian_rand_draw".to_string(), fr);
        }

        // Blocks: entry (loads slot pointers once) -> header (loop
        // test) -> body (statement SSA) -> header; exit on completion.
        let entry_block = bcx.create_block();
        let header = bcx.create_block();
        bcx.append_block_param(header, ctypes::I64);
        let exit_block = bcx.create_block();
        let body_block = bcx.create_block();
        bcx.append_block_param(body_block, ctypes::I64);
        bcx.append_block_params_for_function_params(entry_block);
        let params: Vec<IrValue> = bcx.block_params(entry_block).to_vec();
        let mut tr = Translator {
            bcx,
            slots,
            spec,
            vec2,
            frefs: &frefs,
            mat_dtypes,
            p_slot_ptrs: params[1],
            p_ftemps: params[2],
            p_itemps: params[3],
            p_domain: params[4],
            p_rand: params[5],
            p_mat_ptrs: params[6],
            p_offset: params[7],
            slot_ptr_vals: Vec::new(),
            pos: params[1],
            temp_tys: temp_types.to_vec(),
        };

        tr.bcx.switch_to_block(entry_block);
        {
            let base = tr.p_slot_ptrs;
            let mut loaded = Vec::with_capacity(slots.len());
            for slot in 0..slots.len() {
                loaded.push(
                    tr.bcx
                        .ins()
                        .load(ctypes::I64, MemFlags::new(), base, (slot * 8) as i32),
                );
            }
            tr.slot_ptr_vals = loaded;
        }
        let zero = tr.iconst(0);
        tr.bcx.ins().jump(header, &[BlockArg::Value(zero)]);
        tr.bcx.switch_to_block(header);
        let hpos = tr.bcx.block_params(header)[0];
        let plen = params[0];
        let ge = tr.bcx.ins().icmp(IntCC::SignedGreaterThanOrEqual, hpos, plen);
        tr.bcx
            .ins()
            .brif(ge, exit_block, &[], body_block, &[BlockArg::Value(hpos)]);
        tr.bcx.switch_to_block(exit_block);
        tr.bcx.ins().return_(&[]);

        tr.bcx.switch_to_block(body_block);
        tr.pos = tr.bcx.block_params(body_block)[0];
        for stmt in stmts {
            emit_ir_stmt(&mut tr, stmt)?;
        }
        // Vec2 iterations consume two domain elements per pass.
        let step = tr.iconst(if vec2 { 2 } else { 1 });
        let nxt = tr.bcx.ins().iadd(tr.pos, step);
        tr.bcx.ins().jump(header, &[BlockArg::Value(nxt)]);
        tr.bcx.seal_all_blocks();
        let Translator { bcx, .. } = tr;
        bcx.finalize();
        if std::env::var_os("BRIAN_RUST_JIT_DEBUG").is_some() {
            cranelift::verify_function(
                &ctx.func,
                &cranelift::settings::Flags::new(cranelift::settings::builder()),
            )
            .map_err(|e| format!("verify: {e}"))?;
        }
        module
            .define_function(func_id, &mut ctx)
            .map_err(|e| format!("{e}"))?;
        module.clear_context(&mut ctx);
        module
            .finalize_definitions()
            .map_err(|e| format!("{e}"))?;
        Ok(module.get_finalized_function(func_id) as *const u8 as usize)
    })
}

fn compile_ir_maybe(
    obj: Option<&Bound<'_, PyAny>>,
    slots: &[Slot],
    temp_types: &[Option<Ty>],
    spec: DomainSpec,
    mat_dtypes: &[Option<DType>],
    enabled: bool,
    vec2: bool,
    debug: bool,
    label: &str,
) -> Option<usize> {
    if !enabled {
        return None;
    }
    let obj = obj?;
    let stmts = decode_ir_program(obj)?;
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compile_ir_program(&stmts, slots, temp_types, spec, mat_dtypes, vec2)
    })) {
        Ok(Ok(addr)) => {
            if debug {
                eprintln!("brian2-rustrt: IR JIT compiled ({label})");
            }
            Some(addr)
        }
        Ok(Err(e)) => {
            if debug {
                eprintln!("brian2-rustrt: IR JIT ({label}) bailed: {e}");
            }
            None
        }
        Err(_) => {
            if debug {
                eprintln!("brian2-rustrt: IR JIT ({label}) panicked, falling back");
            }
            None
        }
    }
}

fn compile_avx_maybe(
    obj: Option<&Bound<'_, PyAny>>,
    slots: &[Slot],
    temp_types: &[Option<Ty>],
    mat_dtypes: &[Option<DType>],
    enabled: bool,
    debug: bool,
    direct: Option<avx::DirectInfo>,
) -> Option<(usize, usize)> {
    if !enabled {
        return None;
    }
    let obj = obj?;
    let stmts = decode_ir_program(obj)?;
    // Temp persistence holds registers across statements; on
    // temp-heavy kernels that can tip allocation over the edge and
    // decline the whole kernel. Retry once with legacy per-
    // statement clearing so persistence never becomes a cliff.
    let persist = std::env::var_os("BRIAN_RUST_NO_TEMPPERSIST").is_none();
    let attempt = |persist: bool| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            avx::compile_avx(&stmts, slots, temp_types, mat_dtypes, direct, persist)
        }))
    };
    let mut result = attempt(persist);
    if persist && matches!(result, Ok(None)) {
        result = attempt(false);
    }
    match result {
        Ok(Some(k)) => {
            if debug {
                eprintln!("brian2-rustrt: AVX JIT compiled (lanes={})", k.lanes);
            }
            Some((k.addr, k.lanes))
        }
        Err(e) => {
            if debug {
                let msg = e
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| e.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "<unknown payload>".into());
                eprintln!("brian2-rustrt: AVX panic: {msg}");
            }
            None
        }
        _ => None,
    }
}

#[pyfunction]
fn compile_program(
    scalar_prog: &Bound<'_, PyAny>,
    vector_prog: &Bound<'_, PyAny>,
    slots: &Bound<'_, PyAny>,
    temp_types: Option<&Bound<'_, PyAny>>,
    domain_spec: Option<String>,
    materialize_spec: Option<&Bound<'_, PyAny>>,
    rand_buffer: &Bound<'_, PyAny>,
    rand_buffer_index: &Bound<'_, PyAny>,
    randn_buffer: &Bound<'_, PyAny>,
    randn_buffer_index: &Bound<'_, PyAny>,
    vec2_ok: bool,
    ir_scalar_prog: Option<&Bound<'_, PyAny>>,
    ir_vector_prog: Option<&Bound<'_, PyAny>>,
    template_name: String,
    direct_cond_slot: i64,
    direct_ev_es: i64,
) -> PyResult<Program> {
    let (rand_ptr, dt1, size) = array_ptr(rand_buffer)?;
    let (rand_idx, dt2, _) = array_ptr(rand_buffer_index)?;
    let (randn_ptr, dt3, _) = array_ptr(randn_buffer)?;
    let (randn_idx, dt4, _) = array_ptr(randn_buffer_index)?;
    if dt1 != DType::F64 || dt3 != DType::F64 || dt2 != DType::I32 || dt4 != DType::I32 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "RNG buffers must be float64 data with int32 indices",
        ));
    }
    let scalar_prog_v = decode_instrs(scalar_prog)?;
    let vector_prog_v = decode_instrs(vector_prog)?;
    let slots_v = decode_slots(slots)?;
    let nslots = slots_v.len();
    // Static temp types and domain spec for the JIT; any inconsistency
    // disables JIT while the VM paths remain unaffected.
    let mut jit_ok = true;
    let temp_types_v: Vec<Option<Ty>> = match temp_types {
        Some(tt) => {
            let list: Vec<Option<String>> = tt.extract()?;
            if list.len() != nslots {
                jit_ok = false;
                vec![None; nslots]
            } else {
                list.iter()
                    .map(|o| {
                        o.as_deref().map(|s| match s {
                            "F" => Ty::F,
                            "I" => Ty::I,
                            _ => Ty::B,
                        })
                    })
                    .collect()
            }
        }
        None => {
            jit_ok = false;
            vec![None; nslots]
        }
    };
    let spec_v = match domain_spec.as_deref() {
        Some("range") => DomainSpec::Range,
        Some("i32") => DomainSpec::I32,
        Some("i64") => DomainSpec::I64,
        _ => {
            jit_ok = false;
            DomainSpec::Range
        }
    };
    let mut mat_dtypes_v: Vec<Option<DType>> = vec![None; nslots];
    if let Some(spec_obj) = materialize_spec {
        let items: Vec<Bound<'_, PyAny>> = spec_obj.extract()?;
        for item in &items {
            let t = item.cast::<PyTuple>()?;
            let slot_id: usize = t.get_item(0)?.extract()?;
            let tag: String = t.get_item(1)?.extract()?;
            if slot_id >= nslots || !matches!(slots_v[slot_id], Slot::Temp) {
                jit_ok = false;
                break;
            }
            mat_dtypes_v[slot_id] = Some(DType::from_tag(&tag)?);
        }
    }
    let jit_debug = std::env::var_os("BRIAN_RUST_JIT_DEBUG").is_some();
    if jit_debug && !jit_ok {
        eprintln!("brian2-rustrt: JIT disabled (temp types/domain spec)");
    }
    // Typed-IR entry points (milestone 4). Best-effort: any failure
    // leaves the VM paths in charge.
    let ir_enabled_now = jit_ok && ir_enabled();
    let ir_scalar = compile_ir_maybe(
        ir_scalar_prog,
        &slots_v,
        &temp_types_v,
        spec_v,
        &mat_dtypes_v,
        ir_enabled_now,
        false,
        jit_debug,
        "scalar",
    );
    let ir_vector = compile_ir_maybe(
        ir_vector_prog,
        &slots_v,
        &temp_types_v,
        spec_v,
        &mat_dtypes_v,
        ir_enabled_now,
        false,
        jit_debug,
        "vector",
    );
    // F64X2 version of the IR vector program (range domains, stateupdate
    // only via vec2_ok).
    let ir_vector2 = compile_ir_maybe(
        ir_vector_prog,
        &slots_v,
        &temp_types_v,
        spec_v,
        &mat_dtypes_v,
        ir_enabled_now && vec2_ok && spec_v == DomainSpec::Range,
        true,
        jit_debug,
        "vector2",
    );
    // AVX2/AVX-512 version of the IR vector program (Bet A):
    // straight-line, call-free subset only; declines to None for
    // anything else (materialized temps, gathers, libm calls...).
    let avx_kernel = compile_avx_maybe(
        ir_vector_prog,
        &slots_v,
        &temp_types_v,
        &mat_dtypes_v,
        ir_enabled_now && vec2_ok && spec_v == DomainSpec::Range && avx_enabled(),
        jit_debug,
        None,
    );
    let (avx_addr, avx_lanes) = match avx_kernel {
        Some((a, l)) => (Some(a), l),
        None => (None, 0),
    };
    // Direct-emission variant of the same kernel (fused SU+thr span
    // programs only, gated by the Python builder): appends spiking
    // indices to the eventspace in-kernel instead of materializing
    // _cond for a compaction pass. Compiled alongside the normal
    // kernel, which still drives the parallel and fallback paths.
    let direct_info = if direct_cond_slot >= 0 && (direct_ev_es == 4 || direct_ev_es == 8) {
        Some(avx::DirectInfo {
            cond_slot: direct_cond_slot as usize,
            ev_es: direct_ev_es as usize,
        })
    } else {
        None
    };
    let avx_direct = match direct_info {
        Some(di) => compile_avx_maybe(
            ir_vector_prog,
            &slots_v,
            &temp_types_v,
            &mat_dtypes_v,
            ir_enabled_now
                && vec2_ok
                && spec_v == DomainSpec::Range
                && avx_enabled()
                && avx_kernel.is_some()
                && !direct_disabled(),
            jit_debug,
            Some(di),
        )
        .map(|(a, l)| (a, l, di.ev_es)),
        None => None,
    };
    // Parallel execution runs the IR vector kernel over disjoint
    // chunks; the bytecode-program check (prog_parallel_ok) still
    // guards rand-bearing programs.
    let vector_parallel_ok = ir_vector.is_some()
        && spec_v == DomainSpec::Range
        && prog_parallel_ok(&vector_prog_v, &slots_v);
    let prog_no_rand = !prog_has_rand(&scalar_prog_v) && !prog_has_rand(&vector_prog_v);
    Ok(Program {
        scalar_prog: scalar_prog_v,
        vector_prog: vector_prog_v,
        slots: slots_v,
        rand: RandState {
            rand_ptr: rand_ptr as *mut f64,
            rand_idx: rand_idx as *mut i32,
            randn_ptr: randn_ptr as *mut f64,
            randn_idx: randn_idx as *mut i32,
            size,
            owners: vec![
                rand_buffer.clone().unbind(),
                rand_buffer_index.clone().unbind(),
                randn_buffer.clone().unbind(),
                randn_buffer_index.clone().unbind(),
            ],
        },
        temp_types: temp_types_v,
        domain_spec: spec_v,
        mat_dtypes: mat_dtypes_v,
        ir_scalar,
        ir_vector,
        ir_vector2,
        avx_addr,
        avx_lanes,
        avx_direct,
        vector_parallel_ok,
        template_name,
        prog_no_rand,
    })
}

fn compare(op: Cmp, a: Value, b: Value) -> Value {
    let result = match (a, b) {
        (Value::I(x), Value::I(y)) => match op {
            Cmp::Lt => x < y,
            Cmp::Le => x <= y,
            Cmp::Gt => x > y,
            Cmp::Ge => x >= y,
            Cmp::Eq => x == y,
            Cmp::Ne => x != y,
        },
        _ => {
            let (x, y) = (a.to_f64(), b.to_f64());
            match op {
                Cmp::Lt => x < y,
                Cmp::Le => x <= y,
                Cmp::Gt => x > y,
                Cmp::Ge => x >= y,
                Cmp::Eq => x == y,
                Cmp::Ne => x != y,
            }
        }
    };
    Value::B(result)
}

enum Domain {
    Range(i64),
    I32(*const i32, usize),
    I64(*const i64, usize),
}

impl Domain {
    fn len(&self) -> usize {
        match self {
            Domain::Range(n) => *n as usize,
            Domain::I32(_, n) => *n,
            Domain::I64(_, n) => *n,
        }
    }
    fn at(&self, pos: usize) -> i64 {
        match self {
            Domain::Range(_) => pos as i64,
            Domain::I32(p, _) => unsafe { *p.add(pos) as i64 },
            Domain::I64(p, _) => unsafe { *p.add(pos) },
        }
    }
}

struct ExecState {
    temps: Vec<Value>,
    stack: [Value; 32],
    sp: usize,
    domain: Domain,
    domain_is_range: bool,
    pos: usize,
    cur_ptrs: Vec<*mut u8>,
    cur_kind: Vec<u8>, // 0 const, 1 scalar array, 2 array, 3 temp, 4 timedarray
    cur_dtype: Vec<DType>,
    cur_index: Vec<i32>,
    const_vals: Vec<Value>,
    materialize: Vec<(usize, *mut u8, DType)>,
}

impl ExecState {
    #[inline]
    fn push(&mut self, v: Value) {
        self.stack[self.sp] = v;
        self.sp += 1;
    }
    #[inline]
    fn pop(&mut self) -> Value {
        self.sp -= 1;
        self.stack[self.sp]
    }
}

/// One-argument math functions, ids 0..=14 (see `_FUNC_IDS` in rust_rt.py).
/// Brian2's exprel (scipy.special semantics, matching the Cython
/// implementation): 1.0 for |x| < 1e-16, inf for x > 717, else
/// expm1(x) / x.
fn exprel_fn(x: f64) -> f64 {
    if x.abs() < 1e-16 {
        1.0
    } else if x > 717.0 {
        f64::INFINITY
    } else {
        x.exp_m1() / x
    }
}

fn math1(func: u8, x: f64) -> f64 {
    match func {
        0 => x.exp(),
        1 => x.ln(),
        2 => x.log10(),
        3 => x.sqrt(),
        4 => x.sin(),
        5 => x.cos(),
        6 => x.tan(),
        7 => x.sinh(),
        8 => x.cosh(),
        9 => x.tanh(),
        10 => x.asin(),
        11 => x.acos(),
        12 => x.atan(),
        13 => x.abs(),
        _ => {
            // sign
            if x.is_nan() {
                f64::NAN
            } else if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
    }
}

/// TimedArray lookup with the Cython/C++ index formula
/// `(int)((t/epsilon + 0.5)/K)`, truncating toward zero and clipping.
fn ta_lookup(ptr: *const f64, rows: usize, cols: usize, epsilon: f64, k: f64, t: f64, i: Option<i64>) -> f64 {
    let mut timestep = ((t / epsilon + 0.5) / k) as i64;
    if timestep < 0 {
        timestep = 0;
    }
    if timestep >= rows as i64 {
        timestep = rows as i64 - 1;
    }
    unsafe {
        match i {
            None => *ptr.add(timestep as usize),
            Some(i) => {
                if i < 0 || i >= cols as i64 {
                    f64::NAN
                } else {
                    *ptr.add(timestep as usize * cols + i as usize)
                }
            }
        }
    }
}

fn refill_buf(py: Python<'_>, ptr: *mut f64, size: usize, rand: bool) -> PyResult<()> {
    let np = py.import("numpy")?;
    let random = np.getattr("random")?;
    let arr = random.call_method1(if rand { "rand" } else { "randn" }, (size,))?;
    let (src, dtype, len) = array_ptr(&arr)?;
    if dtype != DType::F64 || len != size {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "numpy random refill has unexpected shape/dtype",
        ));
    }
    unsafe {
        std::ptr::copy_nonoverlapping(src as *const f64, ptr, size);
    }
    Ok(())
}

fn draw_from(py: Python<'_>, rand_state: &RandState, rand: bool) -> PyResult<f64> {
    let (ptr, idx_ptr) = if rand {
        (rand_state.rand_ptr, rand_state.rand_idx)
    } else {
        (rand_state.randn_ptr, rand_state.randn_idx)
    };
    unsafe {
        let mut idx = *idx_ptr as usize;
        if idx == 0 {
            refill_buf(py, ptr, rand_state.size, rand)?;
        }
        let val = *ptr.add(idx);
        idx += 1;
        if idx == rand_state.size {
            idx = 0;
        }
        *idx_ptr = idx as i32;
        Ok(val)
    }
}

/// Draw helper called from JIT-compiled code for `rand()`/`randn()` calls.
/// `state` points at the owning `Program`'s `RandState`; the GIL is held by
/// the `execute` call that invoked the JIT code, so `Python::attach` on the
/// same thread is a no-op acquisition.
#[no_mangle]
pub extern "C" fn brian_rand_draw(state: *mut RandState, rand: i64) -> f64 {
    let st = unsafe { &*state };
    let (ptr, idx_ptr) = if rand != 0 {
        (st.rand_ptr, st.rand_idx)
    } else {
        (st.randn_ptr, st.randn_idx)
    };
    unsafe {
        let mut idx = *idx_ptr as usize;
        if idx != 0 {
            // Fast path: buffer hit needs no Python API at all.
            let val = *ptr.add(idx);
            idx += 1;
            if idx == st.size {
                idx = 0;
            }
            *idx_ptr = idx as i32;
            return val;
        }
    }
    Python::attach(|py| match draw_from(py, st, rand != 0) {
        Ok(v) => v,
        Err(_) => {
            // JIT code cannot receive a Python error; record it and let
            // `execute` raise after the JIT call returns.
            DRAW_ERROR.with(|e| e.set(true));
            0.0
        }
    })
}

thread_local! {
    static DRAW_ERROR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn take_draw_error() -> bool {
    DRAW_ERROR.with(|e| e.replace(false))
}

fn draw_error_check() -> PyResult<()> {
    if take_draw_error() {
        Err(pyo3::exceptions::PyRuntimeError::new_err(
            "RNG buffer refill failed during JIT execution",
        ))
    } else {
        Ok(())
    }
}

impl Program {
    fn eff_index(&self, slot_id: usize, state: &ExecState) -> usize {
        self.eff_at(slot_id, state, state.pos)
    }

    fn eff_at(&self, slot_id: usize, state: &ExecState, pos: usize) -> usize {
        let index_slot = state.cur_index[slot_id];
        if index_slot >= 0 {
            // Indexed access through an index array: in the Cython
            // templates this is ``var[index_array[_idx]]`` where ``_idx``
            // is the current domain value (e.g. a subgroup-relative
            // recorded index), not the loop position.
            let idx_slot = index_slot as usize;
            let domain_value = state.domain.at(pos) as usize;
            read_value(state.cur_ptrs[idx_slot], state.cur_dtype[idx_slot], domain_value)
                .to_i64() as usize
        } else if state.domain_is_range {
            pos
        } else {
            state.domain.at(pos) as usize
        }
    }

    fn load(&self, slot_id: usize, state: &ExecState, scalar_mode: bool) -> PyResult<Value> {
        Ok(match state.cur_kind[slot_id] {
            0 => state.const_vals[slot_id],
            1 => read_value(state.cur_ptrs[slot_id], state.cur_dtype[slot_id], 0),
            2 => {
                if scalar_mode {
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(
                        "array variable accessed in scalar program",
                    ));
                }
                read_value(
                    state.cur_ptrs[slot_id],
                    state.cur_dtype[slot_id],
                    self.eff_index(slot_id, state),
                )
            }
            3 => state.temps[slot_id],
            _ => Value::F(f64::NAN),
        })
    }

    fn store(
        &self,
        slot_id: usize,
        val: Value,
        cond: Option<usize>,
        state: &mut ExecState,
        scalar_mode: bool,
    ) -> PyResult<()> {
        if let Some(cond_slot) = cond {
            if !self.load(cond_slot, state, scalar_mode)?.to_bool() {
                return Ok(());
            }
        }
        match state.cur_kind[slot_id] {
            0 | 4 => {}
            3 => {
                state.temps[slot_id] = val;
                for (mslot, mptr, mdtype) in &state.materialize {
                    if *mslot == slot_id {
                        write_value(*mptr, *mdtype, state.pos, val);
                    }
                }
            }
            1 => write_value(state.cur_ptrs[slot_id], state.cur_dtype[slot_id], 0, val),
            _ => {
                let idx = self.eff_index(slot_id, state);
                write_value(state.cur_ptrs[slot_id], state.cur_dtype[slot_id], idx, val)
            }
        }
        Ok(())
    }

    fn refill(&self, py: Python<'_>, rand: bool) -> PyResult<()> {
        let (ptr, size) = if rand {
            (self.rand.rand_ptr, self.rand.size)
        } else {
            (self.rand.randn_ptr, self.rand.size)
        };
        refill_buf(py, ptr, size, rand)
    }

    fn draw(&self, py: Python<'_>, rand: bool) -> PyResult<f64> {
        draw_from(py, &self.rand, rand)
    }

    fn call_func(
        &self,
        py: Python<'_>,
        func: u8,
        args: &[Value],
    ) -> PyResult<Value> {
        let f = |i: usize| args[i].to_f64();
        Ok(match func {
            0..=14 => Value::F(math1(func, f(0))),
            15 => {
                let (a, lo, hi) = (args[0].to_f64(), args[1].to_f64(), args[2].to_f64());
                Value::F(if a < lo { lo } else if a > hi { hi } else { a })
            }
            16 => Value::I(args[0].to_i64()),
            17 => Value::F(f(0).ceil()),
            18 => Value::F(f(0).floor()),
            19 => {
                let (t, dt) = (args[0].to_f64(), args[1].to_f64());
                Value::I(((t + 1e-3 * dt) / dt) as i64)
            }
            20 => Value::F(self.draw(py, true)?),
            21 => Value::F(self.draw(py, false)?),
            22 => Value::F(f(0).ln_1p()),
            23 => Value::F(f(0).exp_m1()),
            24 => Value::F(exprel_fn(f(0))),
            _ => {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "unknown function id {func}"
                )))
            }
        })
    }

    fn run_prog(
        &self,
        prog: &[Instr],
        state: &mut ExecState,
        py: Python<'_>,
        scalar_mode: bool,
    ) -> PyResult<()> {
        state.sp = 0;
        let mut pc = 0usize;
        while pc < prog.len() {
            match prog[pc] {
                Instr::Const(v) => state.push(v),
                Instr::Load(slot) => {
                    let v = self.load(slot, state, scalar_mode)?;
                    state.push(v);
                }
                Instr::Store { slot, cond } => {
                    let v = state.pop();
                    self.store(slot, v, cond, state, scalar_mode)?;
                }
                Instr::StoreOp { slot, op, cond } => {
                    let rhs = state.pop();
                    let cur = self.load(slot, state, scalar_mode)?;
                    let v = arith(op, cur, rhs);
                    self.store(slot, v, cond, state, scalar_mode)?;
                }
                Instr::LoadIndex => {
                    state.push(Value::I(state.domain.at(state.pos)))
                }
                Instr::Dup => {
                    let v = state.stack[state.sp - 1];
                    state.push(v);
                }
                Instr::Pop => {
                    state.pop();
                }
                Instr::Jump(target) => {
                    pc = target;
                    continue;
                }
                Instr::JumpIfFalse(target) => {
                    let v = state.pop();
                    if !v.to_bool() {
                        pc = target;
                        continue;
                    }
                }
                Instr::JumpIfTrue(target) => {
                    let v = state.pop();
                    if v.to_bool() {
                        pc = target;
                        continue;
                    }
                }
                Instr::Neg => {
                    let v = state.pop();
                    state.push(match v {
                        Value::I(x) => Value::I(x.wrapping_neg()),
                        Value::F(x) => Value::F(-x),
                        Value::B(b) => Value::I(-(b as i64)),
                    });
                }
                Instr::Not => {
                    let v = state.pop();
                    state.push(Value::B(!v.to_bool()));
                }
                Instr::BinOp(op) => {
                    let b = state.pop();
                    let a = state.pop();
                    state.push(arith(op, a, b));
                }
                Instr::Cmp(op) => {
                    let b = state.pop();
                    let a = state.pop();
                    state.push(compare(op, a, b));
                }
                Instr::Call { func, argc } => {
                    let argc = argc as usize;
                    let v = {
                        let args = &state.stack[state.sp - argc..state.sp];
                        self.call_func(py, func, args)?
                    };
                    state.sp -= argc;
                    state.push(v);
                }
                Instr::CallTa { slot, argc } => {
                    let argc = argc as usize;
                    let a0 = state.stack[state.sp - argc];
                    let a1 = if argc == 2 {
                        state.stack[state.sp - 1]
                    } else {
                        Value::F(0.0)
                    };
                    let v = self.call_timedarray(state, slot, &[a0, a1][..argc]);
                    state.sp -= argc;
                    state.push(v);
                }
                Instr::Band => {
                    let b = state.pop();
                    let a = state.pop();
                    state.push(Value::B(a.to_bool() && b.to_bool()));
                }
                Instr::Bor => {
                    let b = state.pop();
                    let a = state.pop();
                    state.push(Value::B(a.to_bool() || b.to_bool()));
                }
                Instr::Select => {
                    let e = state.pop();
                    let t = state.pop();
                    let c = state.pop();
                    state.push(if c.to_bool() { t } else { e });
                }
                Instr::BinOpSlotL { .. }
                | Instr::BinOpSlotR { .. }
                | Instr::CmpSlotL { .. }
                | Instr::CmpSlotR { .. }
                | Instr::NegSlot { .. }
                | Instr::NotSlot { .. }
                | Instr::Call1Slot { .. } => {
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(
                        "fused instruction in scalar program",
                    ))
                }
            }
            pc += 1;
        }
        Ok(())
    }

    fn call_timedarray(&self, state: &ExecState, slot_id: usize, args: &[Value]) -> Value {
        let (ptr, rows, cols, epsilon, k) = match &self.slots[slot_id] {
            Slot::TimedArray {
                rows,
                cols,
                epsilon,
                k,
                ..
            } => (
                state.cur_ptrs[slot_id] as *const f64,
                *rows,
                *cols,
                *epsilon,
                *k,
            ),
            _ => return Value::F(f64::NAN),
        };
        let i = if cols == 0 { None } else { Some(args[1].to_i64()) };
        Value::F(ta_lookup(ptr, rows, cols, epsilon, k, args[0].to_f64(), i))
    }
}

/// Threshold compaction inputs: after the vector program materializes
/// the `_cond` scratch, Rust writes spike indices into the eventspace
/// (with the count in its last slot) and, for refractory groups, clears
/// `not_refractory` and stamps `lastspike`. This keeps the per-timestep
/// `np.nonzero` + fancy-indexing round trip out of Python.
struct CompactInfo {
    cond_ptr: *mut u8,
    cond_dtype: DType,
    cond_len: usize,
    ev_ptr: *mut u8,
    ev_dtype: DType,
    ev_len: usize,
    not_refr: Option<(*mut u8, DType)>,
    lastspike: Option<*mut f64>,
    t: f64,
}

fn compact_threshold(c: &CompactInfo) {
    let mut count = 0usize;
    for i in 0..c.cond_len {
        if read_value(c.cond_ptr, c.cond_dtype, i).to_bool() {
            write_value(c.ev_ptr, c.ev_dtype, count, Value::I(i as i64));
            count += 1;
        }
    }
    write_value(c.ev_ptr, c.ev_dtype, c.ev_len - 1, Value::I(count as i64));
    if let (Some((nrp, nrdtype)), Some(lsp)) = (c.not_refr, c.lastspike) {
        for j in 0..count {
            let idx = read_value(c.ev_ptr, c.ev_dtype, j).to_i64() as usize;
            write_value(nrp, nrdtype, idx, Value::B(false));
            unsafe {
                *lsp.add(idx) = c.t;
            }
        }
    }
}

#[pymethods]
impl Program {
    #[pyo3(signature = (domain_n=0, domain_array=None, materialize=None, threshold_compact=None))]
    fn execute(
        &self,
        py: Python<'_>,
        domain_n: i64,
        domain_array: Option<&Bound<'_, PyAny>>,
        materialize: Option<Vec<(usize, Bound<'_, PyAny>)>>,
        threshold_compact: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let compact = match threshold_compact {
            Some(t) => {
                let (cond_ptr, cond_dtype, cond_len) = array_ptr(&t.get_item(0)?)?;
                let (ev_ptr, ev_dtype, ev_len) = array_ptr(&t.get_item(1)?)?;
                let nr_obj = t.get_item(2)?;
                let not_refr = if nr_obj.is_none() {
                    None
                } else {
                    let (p, d, _) = array_ptr(&nr_obj)?;
                    Some((p, d))
                };
                let ls_obj = t.get_item(3)?;
                let lastspike = if ls_obj.is_none() {
                    None
                } else {
                    Some(array_ptr(&ls_obj)?.0 as *mut f64)
                };
                let tv: f64 = t.get_item(4)?.extract()?;
                Some(CompactInfo {
                    cond_ptr,
                    cond_dtype,
                    cond_len,
                    ev_ptr,
                    ev_dtype,
                    ev_len,
                    not_refr,
                    lastspike,
                    t: tv,
                })
            }
            None => None,
        };
        let domain = match domain_array {
            Some(arr) => {
                let (ptr, dtype, len) = array_ptr(arr)?;
                match dtype {
                    DType::I32 => Domain::I32(ptr as *const i32, len),
                    DType::I64 => Domain::I64(ptr as *const i64, len),
                    _ => {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "domain array must be int32 or int64",
                        ))
                    }
                }
            }
            None => Domain::Range(domain_n),
        };
        let mut mats: Vec<(usize, *mut u8, DType)> = Vec::new();
        if let Some(mat) = &materialize {
            for (slot_id, arr) in mat {
                let (p, d, _) = array_ptr(arr)?;
                mats.push((*slot_id, p, d));
            }
        }
        self.execute_core(py, domain, mats, compact)
    }
}

impl Program {
    fn execute_core(
        &self,
        py: Python<'_>,
        domain: Domain,
        mats: Vec<(usize, *mut u8, DType)>,
        compact: Option<CompactInfo>,
    ) -> PyResult<()> {
        let domain_is_range = matches!(domain, Domain::Range(_));
        let mut cur_ptrs: Vec<*mut u8> = Vec::with_capacity(self.slots.len());
        let mut cur_kind: Vec<u8> = Vec::with_capacity(self.slots.len());
        let mut cur_dtype: Vec<DType> = Vec::with_capacity(self.slots.len());
        let mut cur_index: Vec<i32> = Vec::with_capacity(self.slots.len());
        let mut const_vals: Vec<Value> = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            match slot {
                Slot::Const(v) => {
                    cur_ptrs.push(std::ptr::null_mut());
                    cur_kind.push(0);
                    cur_dtype.push(DType::F64);
                    cur_index.push(-1);
                    const_vals.push(*v);
                }
                Slot::ScalarArray {
                    ptr,
                    dtype,
                    py_obj: _,
                } => {
                    cur_ptrs.push(*ptr);
                    cur_kind.push(1);
                    cur_dtype.push(*dtype);
                    cur_index.push(-1);
                    const_vals.push(Value::F(0.0));
                }
                Slot::Array {
                    ptr,
                    dtype,
                    dynamic: true,
                    index_slot,
                    py_obj,
                } => {
                    let (p, d, _) = array_ptr(&py_obj.bind(py))?;
                    if d != *dtype {
                        return Err(pyo3::exceptions::PyRuntimeError::new_err(
                            "dynamic array dtype changed",
                        ));
                    }
                    let _ = ptr;
                    cur_ptrs.push(p);
                    cur_kind.push(2);
                    cur_dtype.push(*dtype);
                    cur_index.push(*index_slot);
                    const_vals.push(Value::F(0.0));
                }
                Slot::Array {
                    ptr,
                    dtype,
                    index_slot,
                    ..
                } => {
                    cur_ptrs.push(*ptr);
                    cur_kind.push(2);
                    cur_dtype.push(*dtype);
                    cur_index.push(*index_slot);
                    const_vals.push(Value::F(0.0));
                }
                Slot::Temp => {
                    cur_ptrs.push(std::ptr::null_mut());
                    cur_kind.push(3);
                    cur_dtype.push(DType::F64);
                    cur_index.push(-1);
                    const_vals.push(Value::F(0.0));
                }
                Slot::TimedArray {
                    rows,
                    cols,
                    py_obj,
                    ..
                } => {
                    // Re-extract per execute so in-place buffer changes
                    // (e.g. TimedArray values mutated between segments)
                    // are honoured.
                    let (p, d, len) = array_ptr(&py_obj.bind(py))?;
                    let expected = *rows * if *cols == 0 { 1 } else { *cols };
                    if d != DType::F64 || len != expected {
                        return Err(pyo3::exceptions::PyRuntimeError::new_err(
                            "TimedArray buffer changed shape/dtype",
                        ));
                    }
                    cur_ptrs.push(p);
                    cur_kind.push(4);
                    cur_dtype.push(DType::F64);
                    cur_index.push(-1);
                    const_vals.push(Value::F(0.0));
                }
            }
        }
        let mut state = ExecState {
            temps: vec![Value::F(0.0); self.slots.len()],
            stack: [Value::F(0.0); 32],
            sp: 0,
            domain,
            domain_is_range,
            pos: 0,
            cur_ptrs,
            cur_kind,
            cur_dtype,
            cur_index,
            const_vals,
            materialize: mats,
        };
        // Dispatch: parallel IR chunks > vec2 IR > scalar IR >
        // VM. Anything the IR translator rejected (or a materialize
        // slot it does not know) falls back to the VM paths below.
        let nslots = self.slots.len();
        let mut ftemps = vec![0.0f64; nslots];
        let mut itemps = vec![0i64; nslots];
        let mut mat_ptrs = vec![0i64; nslots];
        for (mslot, mptr, _) in &state.materialize {
            mat_ptrs[*mslot] = *mptr as i64;
        }
        let mat_ok = state
            .materialize
            .iter()
            .all(|(s, _, _)| self.mat_dtypes.get(*s).copied().flatten().is_some());
        let slot_ptrs: Vec<i64> = state.cur_ptrs.iter().map(|p| *p as i64).collect();
        let domain_ptr: i64 = match &state.domain {
            Domain::Range(_) => 0,
            Domain::I32(p, _) => *p as i64,
            Domain::I64(p, _) => *p as i64,
        };
        let rand_state = &self.rand as *const RandState as i64;
        let n_dom = state.domain.len();
        // Index-domain parallelism: only the resetter template, whose
        // domain is a unique-index eventspace by construction (each
        // position written at most once across all chunks), with no
        // RNG draws. Parallelizing threshold here would be wrong
        // (its domain is the full range anyway).
        let parallel_index_ok = !state.domain_is_range
            && self.template_name == "reset"
            && self.prog_no_rand
            && self.ir_vector.is_some();
        let parallel_will_run = mat_ok
            && n_dom >= PAR_MIN
            && cached_parallelism() > 1
            && parallel_enabled()
            && ((self.vector_parallel_ok && state.domain_is_range) || parallel_index_ok);
        let vec2_addr = self.ir_vector2;
        let use_vec2 = !parallel_will_run
            && mat_ok
            && vec2_enabled()
            && (vec2_addr.is_some() || self.avx_addr.is_some())
            && state.domain_is_range
            && n_dom >= 2;
        // Typed-IR path sits below parallel/vec2: same scalar/vector
        // phase structure, IR entry points when available, VM for any
        // missing phase.
        let use_ir = !parallel_will_run
            && !use_vec2
            && mat_ok
            && ir_enabled()
            && (self.ir_scalar.is_some() || self.ir_vector.is_some());
        // Set when the serial AVX bulk ran the direct-emission
        // kernel: (tail_start, count written by the kernel). The
        // remainder kernels materialized _cond[tail_start..], which
        // the compaction site appends after the kernel's spikes.
        let mut direct_tail: Option<(usize, usize)> = None;
        if use_vec2 {
            // Vec2 path: scalar phase via the VM (once per execute),
            // synced into both temp layouts; the vectorized kernel
            // handles the even prefix, the scalar JIT the odd tail.
            self.run_prog(&self.scalar_prog, &mut state, py, true)?;
            let mut ftemps2 = vec![0.0f64; 2 * nslots];
            let mut itemps2 = vec![0i64; 2 * nslots];
            self.sync_state_to_buffers_vec2(&state, &mut ftemps2, &mut itemps2);
            self.sync_state_to_buffers(&state, &mut ftemps, &mut itemps);
            // AVX bulk first (multiples of `lanes`, own temp layout
            // with one scratch slot for bool packing), remainder
            // pairs via the vec2 kernel (or scalar IR/VM).
            let mut covered = 0usize;
            if let Some(addr) = self.avx_addr {
                let lanes = self.avx_lanes;
                if n_dom >= lanes {
                    let main = n_dom & !(lanes - 1);
                    let mut favx = vec![0.0f64; (nslots + 2) * lanes];
                    let mut iax = vec![0i64; (nslots + 2) * lanes];
                    self.sync_state_to_buffers_lanes(&state, &mut favx, &mut iax, lanes);
                    // Direct emission gate: fused program with a
                    // compiled direct variant whose element size
                    // matches this eventspace, byte-bool
                    // not_refractory (kernel stores 0u8), and a
                    // compaction spec present.
                    let direct = match (self.avx_direct, &compact) {
                        (Some((daddr, dlanes, des)), Some(c))
                            if dlanes == lanes
                                && ((des == 4 && c.ev_dtype == DType::I32)
                                    || (des == 8 && c.ev_dtype == DType::I64))
                                && c.not_refr.map_or(true, |(_, d)| d == DType::Bool) =>
                        {
                            Some((daddr, des))
                        }
                        _ => None,
                    };
                    if let Some((daddr, des)) = direct {
                        let c = compact.as_ref().unwrap();
                        write_value(c.ev_ptr, c.ev_dtype, c.ev_len - 1, Value::I(0));
                        // Side effects are paired (mirroring the
                        // serial compaction): pass nulls unless both
                        // not_refractory and lastspike are present.
                        let (nr_ptr, ls_ptr) = match (c.not_refr, c.lastspike) {
                            (Some((p, _)), Some(ls)) => (p as i64, ls as i64),
                            _ => (0, 0),
                        };
                        let mut tcell = vec![c.t];
                        let mut matd = mat_ptrs.clone();
                        matd.push(c.ev_ptr as i64);
                        matd.push((c.ev_ptr as usize + (c.ev_len - 1) * des) as i64);
                        matd.push(ls_ptr);
                        matd.push(tcell.as_mut_ptr() as i64);
                        matd.push(nr_ptr);
                        call_jit_addr(
                            daddr,
                            rand_state,
                            main as i64,
                            0,
                            &slot_ptrs,
                            &mut favx,
                            &mut iax,
                            domain_ptr,
                            &matd,
                        );
                        draw_error_check()?;
                        let base_count =
                            read_value(c.ev_ptr, c.ev_dtype, c.ev_len - 1).to_i64() as usize;
                        direct_tail = Some((main, base_count));
                    } else {
                        call_jit_addr(
                            addr,
                            rand_state,
                            main as i64,
                            0,
                            &slot_ptrs,
                            &mut favx,
                            &mut iax,
                            domain_ptr,
                            &mat_ptrs,
                        );
                        draw_error_check()?;
                    }
                    covered = main;
                }
            }
            if covered < (n_dom & !1) {
                if let Some(va) = vec2_addr {
                    call_jit_addr(
                        va,
                        rand_state,
                        ((n_dom & !1) - covered) as i64,
                        covered as i64,
                        &slot_ptrs,
                        &mut ftemps2,
                        &mut itemps2,
                        domain_ptr,
                        &mat_ptrs,
                    );
                    draw_error_check()?;
                } else if let Some(sa) = self.ir_vector {
                    call_jit_addr(
                        sa,
                        rand_state,
                        ((n_dom & !1) - covered) as i64,
                        covered as i64,
                        &slot_ptrs,
                        &mut ftemps,
                        &mut itemps,
                        domain_ptr,
                        &mat_ptrs,
                    );
                    draw_error_check()?;
                } else {
                    for pos in covered..(n_dom & !1) {
                        state.pos = pos;
                        self.run_prog(&self.vector_prog, &mut state, py, false)?;
                    }
                }
            }
            if n_dom % 2 == 1 {
                if let Some(addr) = self.ir_vector {
                    call_jit_addr(
                        addr,
                        rand_state,
                        1,
                        (n_dom - 1) as i64,
                        &slot_ptrs,
                        &mut ftemps,
                        &mut itemps,
                        domain_ptr,
                        &mat_ptrs,
                    );
                    draw_error_check()?;
                } else {
                    state.pos = n_dom - 1;
                    self.run_prog(&self.vector_prog, &mut state, py, false)?;
                }
            }
        } else if parallel_will_run {
            // Parallel: scalar phase (IR kernel or VM), seed the temp
            // buffers from its outcome, run the IR vector kernel over
            // disjoint chunks. `ir_vector` is present whenever
            // `vector_parallel_ok` holds.
            if let Some(addr) = self.ir_scalar {
                call_jit_addr(
                    addr,
                    rand_state,
                    1,
                    0,
                    &slot_ptrs,
                    &mut ftemps,
                    &mut itemps,
                    domain_ptr,
                    &mat_ptrs,
                );
                draw_error_check()?;
            } else {
                self.run_prog(&self.scalar_prog, &mut state, py, true)?;
                self.sync_state_to_buffers(&state, &mut ftemps, &mut itemps);
            }
            if let Some(avx_addr) = if state.domain_is_range {
                self.avx_addr
            } else {
                None
            } {
                // Parallel AVX: lane-aligned chunks of the AVX kernel
                // (same ABI/pos_offset), lane-layout seed buffers;
                // the <lanes remainder runs the scalar IR kernel.
                if self.ir_scalar.is_some() {
                    // Scalar phase wrote only the scalar buffers;
                    // publish them into ExecState for the lanes sync.
                    self.sync_buffers_to_state(&ftemps, &itemps, &mut state);
                }
                let lanes = self.avx_lanes;
                let mut favx = vec![0.0f64; (nslots + 2) * lanes];
                let mut iax = vec![0i64; (nslots + 2) * lanes];
                self.sync_state_to_buffers_lanes(&state, &mut favx, &mut iax, lanes);
                let n_aligned = (n_dom & !(lanes - 1)) as i64;
                // Parallel direct emission gate (mirrors the serial
                // direct gate): fused program, matching eventspace
                // element size, byte-bool not_refractory.
                let direct_par = match (self.avx_direct, &compact) {
                    (Some((daddr, dlanes, des)), Some(c))
                        if dlanes == lanes
                            && ((des == 4 && c.ev_dtype == DType::I32)
                                || (des == 8 && c.ev_dtype == DType::I64))
                            && c.not_refr.map_or(true, |(_, d)| d == DType::Bool) =>
                    {
                        Some((daddr, des))
                    }
                    _ => None,
                };
                if let Some((daddr, des)) = direct_par {
                    let c = compact.as_ref().unwrap();
                    write_value(c.ev_ptr, c.ev_dtype, c.ev_len - 1, Value::I(0));
                    let (nr_ptr, ls_ptr) = match (c.not_refr, c.lastspike) {
                        (Some((p, _)), Some(ls)) => (p as i64, ls as i64),
                        _ => (0, 0),
                    };
                    let mut tcell = vec![c.t];
                    let mut matd = mat_ptrs.clone();
                    matd.push(c.ev_ptr as i64);
                    matd.push((c.ev_ptr as usize + (c.ev_len - 1) * des) as i64);
                    matd.push(ls_ptr);
                    matd.push(tcell.as_mut_ptr() as i64);
                    matd.push(nr_ptr);
                    let total = self.run_jit_parallel(
                        daddr,
                        n_aligned,
                        &slot_ptrs,
                        &favx,
                        &iax,
                        &matd,
                        lanes as i64,
                        0,
                        Some(nslots),
                        des,
                    )?;
                    draw_error_check()?;
                    direct_tail = Some((n_aligned as usize, total as usize));
                } else {
                    self.run_jit_parallel(
                        avx_addr,
                        n_aligned,
                        &slot_ptrs,
                        &favx,
                        &iax,
                        &mat_ptrs,
                        lanes as i64,
                        0,
                        None,
                        0,
                    )?;
                }
                if (n_dom as i64) > n_aligned {
                    if let Some(sa) = self.ir_vector {
                        call_jit_addr(
                            sa,
                            rand_state,
                            (n_dom as i64) - n_aligned,
                            n_aligned,
                            &slot_ptrs,
                            &mut ftemps,
                            &mut itemps,
                            domain_ptr,
                            &mat_ptrs,
                        );
                        draw_error_check()?;
                    }
                }
            } else {
                self.run_jit_parallel(
                    self.ir_vector.unwrap(),
                    n_dom as i64,
                    &slot_ptrs,
                    &ftemps,
                    &itemps,
                    &mat_ptrs,
                    1,
                    domain_ptr,
                    None,
                    0,
                )?;
            }
        } else if use_ir {
            if let Some(addr) = self.ir_scalar {
                call_jit_addr(
                    addr,
                    rand_state,
                    1,
                    0,
                    &slot_ptrs,
                    &mut ftemps,
                    &mut itemps,
                    domain_ptr,
                    &mat_ptrs,
                );
                draw_error_check()?;
            } else {
                self.run_prog(&self.scalar_prog, &mut state, py, true)?;
            }
            if let Some(addr) = self.ir_vector {
                if self.ir_scalar.is_none() {
                    self.sync_state_to_buffers(&state, &mut ftemps, &mut itemps);
                }
                let n = state.domain.len();
                call_jit_addr(
                    addr,
                    rand_state,
                    n as i64,
                    0,
                    &slot_ptrs,
                    &mut ftemps,
                    &mut itemps,
                    domain_ptr,
                    &mat_ptrs,
                );
                draw_error_check()?;
            } else {
                if self.ir_scalar.is_some() {
                    self.sync_buffers_to_state(&ftemps, &itemps, &mut state);
                }
                let n = state.domain.len();
                for pos in 0..n {
                    state.pos = pos;
                    self.run_prog(&self.vector_prog, &mut state, py, false)?;
                }
            }
        } else {
            // VM only: no IR entry points (or IR disabled via
            // BRIAN_RUST_NO_IR=1).
            self.run_prog(&self.scalar_prog, &mut state, py, true)?;
            let n = state.domain.len();
            for pos in 0..n {
                state.pos = pos;
                self.run_prog(&self.vector_prog, &mut state, py, false)?;
            }
        }
        if let Some(c) = &compact {
            if let Some((tail_start, base_count)) = direct_tail {
                // Direct emission covered [0, tail_start); append the
                // remainder's materialized _cond tail (with the same
                // nr/lastspike side effects) and finalize the count.
                let mut count = base_count;
                for i in tail_start..c.cond_len {
                    if read_value(c.cond_ptr, c.cond_dtype, i).to_bool() {
                        write_value(c.ev_ptr, c.ev_dtype, count, Value::I(i as i64));
                        count += 1;
                        if let (Some((nrp, nrd)), Some(lsp)) = (c.not_refr, c.lastspike) {
                            write_value(nrp, nrd, i, Value::B(false));
                            unsafe {
                                *lsp.add(i) = c.t;
                            }
                        }
                    }
                }
                write_value(c.ev_ptr, c.ev_dtype, c.ev_len - 1, Value::I(count as i64));
            } else if parallel_enabled() && cached_parallelism() > 1 && c.cond_len >= PAR_MIN {
                self.run_compact_parallel(c)?;
            } else {
                compact_threshold(c);
            }
        }
        Ok(())
    }
}

// ---------- Span session: Rust-owned timestep loop ----------
//
// A SpanSession runs one full timestep's worth of Rust operations (in
// schedule order) per `run_step` call, accumulating monitor recordings
// in Rust buffers that Python flushes into the device arrays at the end
// of the run segment. The Python side builds one session per maximal
// contiguous segment of Rust operations on a single Clock (partial
// spans), fusing adjacent stateupdate+threshold pairs into a single
// participant (`fused_su_thr`, executed like Threshold: the kernel
// computes the state update and the threshold condition in one pass,
// then compaction runs as for a standalone thresholder).

#[derive(Clone, Copy, PartialEq, Eq)]
enum SpanTemplate {
    StateUpdate,
    Threshold,
    FusedSuThr,
    Reset,
    StateMonitor,
    SpikeMonitor,
    Synapses,
    PushSpikes,
}

struct SpanParticipant {
    program: Py<Program>,
    template: SpanTemplate,
    domain_n: i64,
    mats: Vec<(usize, *mut u8, DType)>,
    _keepalive: Vec<Py<PyAny>>,
    cond: Option<(*mut u8, DType, usize)>,
    ev: Option<(*mut u8, DType, usize)>,
    not_refr: Option<(*mut u8, DType)>,
    lastspike: Option<*mut f64>,
    indices: Option<(*const u8, DType, usize)>,
    rec_scratches: Vec<(*mut u8, DType, usize)>,
    t_buffer: Vec<f64>,
    rec_buffers: Vec<Vec<Value>>,
    start: i64,
    stop: i64,
    count: Option<(*mut u8, DType)>,
    spike_i: Vec<i64>,
    spike_t: Vec<f64>,
    spike_rec_buffers: Vec<Vec<Value>>,
    queue: Option<Py<PyAny>>,
    pathway: Option<Py<PyAny>>,
}

fn span_domain(ptr: *const u8, dtype: DType, len: usize) -> PyResult<Domain> {
    Ok(match dtype {
        DType::I32 => Domain::I32(ptr as *const i32, len),
        DType::I64 => Domain::I64(ptr as *const i64, len),
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "span domain array must be int32 or int64",
            ))
        }
    })
}

fn values_to_array(py: Python<'_>, vals: &[Value], dtype: DType) -> Py<PyAny> {
    match dtype {
        DType::F64 => PyArray1::from_vec(py, vals.iter().map(|v| v.to_f64()).collect())
            .into_any()
            .unbind(),
        DType::F32 => {
            PyArray1::from_vec(py, vals.iter().map(|v| v.to_f64() as f32).collect())
                .into_any()
                .unbind()
        }
        DType::I64 => PyArray1::from_vec(py, vals.iter().map(|v| v.to_i64()).collect())
            .into_any()
            .unbind(),
        DType::U64 => {
            PyArray1::from_vec(py, vals.iter().map(|v| v.to_i64() as u64).collect())
                .into_any()
                .unbind()
        }
        DType::I32 => {
            PyArray1::from_vec(py, vals.iter().map(|v| v.to_i64() as i32).collect())
                .into_any()
                .unbind()
        }
        DType::U32 => {
            PyArray1::from_vec(py, vals.iter().map(|v| v.to_i64() as u32).collect())
                .into_any()
                .unbind()
        }
        DType::I16 => {
            PyArray1::from_vec(py, vals.iter().map(|v| v.to_i64() as i16).collect())
                .into_any()
                .unbind()
        }
        DType::U16 => {
            PyArray1::from_vec(py, vals.iter().map(|v| v.to_i64() as u16).collect())
                .into_any()
                .unbind()
        }
        DType::I8 => PyArray1::from_vec(py, vals.iter().map(|v| v.to_i64() as i8).collect())
            .into_any()
            .unbind(),
        DType::U8 | DType::Bool => {
            PyArray1::from_vec(py, vals.iter().map(|v| v.to_i64() as u8).collect())
                .into_any()
                .unbind()
        }
    }
}

#[pyclass(unsendable)]
struct SpanSession {
    participants: Vec<SpanParticipant>,
    dt: f64,
    // Clock arrays (timestep, t) updated to the current tick at
    // every step start, so participant programs reading clock time
    // (equations using `t`, the spikemonitor template, spikequeue
    // delivery times) stay correct inside multi-step bursts where
    // Brian2's Python loop is suspended. Null when unset.
    clock_ts: Option<(*mut u8, DType)>,
    clock_t: Option<(*mut u8, DType)>,
}

#[pymethods]
impl SpanSession {
    #[new]
    fn new(specs: Vec<Bound<'_, PyAny>>, dt: f64) -> PyResult<Self> {
        let mut participants = Vec::with_capacity(specs.len());
        for spec in &specs {
            let t = spec.cast::<PyTuple>()?;
            let program: Py<Program> = t.get_item(0)?.extract()?;
            let template_name: String = t.get_item(1)?.extract()?;
            let domain_n: i64 = t.get_item(2)?.extract()?;
            let materialize: Vec<(usize, Bound<'_, PyAny>)> = t.get_item(3)?.extract()?;
            let extras_obj = t.get_item(4)?;
            let extras = extras_obj.cast::<pyo3::types::PyDict>()?;
            let mut keepalive: Vec<Py<PyAny>> = Vec::new();
            let mut mats = Vec::new();
            for (slot_id, arr) in &materialize {
                let (p, d, _) = array_ptr(arr)?;
                keepalive.push(arr.clone().unbind());
                mats.push((*slot_id, p, d));
            }
            let mut dec = |key: &str| -> PyResult<Option<(*mut u8, DType, usize)>> {
                match extras.get_item(key)? {
                    Some(obj) if !obj.is_none() => {
                        keepalive.push(obj.clone().unbind());
                        Ok(Some(array_ptr(&obj)?))
                    }
                    _ => Ok(None),
                }
            };
            let template = match template_name.as_str() {
                "stateupdate" => SpanTemplate::StateUpdate,
                "threshold" => SpanTemplate::Threshold,
                "fused_su_thr" => SpanTemplate::FusedSuThr,
                "reset" => SpanTemplate::Reset,
                "statemonitor" => SpanTemplate::StateMonitor,
                "spikemonitor" => SpanTemplate::SpikeMonitor,
                "synapses" => SpanTemplate::Synapses,
                "synapses_push_spikes" => SpanTemplate::PushSpikes,
                other => {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "unknown span template {other}"
                    )))
                }
            };
            let cond = dec("cond")?;
            let ev = dec("eventspace")?;
            let not_refr = dec("not_refractory")?.map(|(p, d, _)| (p, d));
            let lastspike = dec("lastspike")?.map(|(p, _, _)| p as *mut f64);
            let indices = dec("indices")?.map(|(p, d, l)| (p as *const u8, d, l));
            let count = dec("count")?.map(|(p, d, _)| (p, d));
            let queue: Option<Py<PyAny>> = match extras.get_item("queue")? {
                Some(obj) if !obj.is_none() => Some(obj.unbind()),
                _ => None,
            };
            let pathway: Option<Py<PyAny>> = match extras.get_item("pathway")? {
                Some(obj) if !obj.is_none() => Some(obj.unbind()),
                _ => None,
            };
            let mut rec_scratches = Vec::new();
            if let Some(list) = extras.get_item("scratches")? {
                let list = list.cast::<pyo3::types::PyList>()?;
                for item in list.iter() {
                    let pair = item.cast::<PyTuple>()?;
                    let arr = pair.get_item(1)?;
                    keepalive.push(arr.clone().unbind());
                    rec_scratches.push(array_ptr(&arr)?);
                }
            }
            let nrec = rec_scratches.len();
            let start: i64 = extras
                .get_item("start")?
                .map(|o| o.extract())
                .transpose()?
                .unwrap_or(0);
            let stop: i64 = extras
                .get_item("stop")?
                .map(|o| o.extract())
                .transpose()?
                .unwrap_or(0);
            participants.push(SpanParticipant {
                program,
                template,
                domain_n,
                mats,
                _keepalive: keepalive,
                cond,
                ev,
                not_refr,
                lastspike,
                indices,
                rec_scratches,
                t_buffer: Vec::new(),
                rec_buffers: vec![Vec::new(); nrec],
                start,
                stop,
                count,
                spike_i: Vec::new(),
                spike_t: Vec::new(),
                spike_rec_buffers: vec![Vec::new(); nrec],
                queue,
                pathway,
            });
        }
        Ok(SpanSession {
            participants,
            dt,
            clock_ts: None,
            clock_t: None,
        })
    }

    fn set_clock_arrays(
        &mut self,
        timestep_arr: &Bound<'_, PyAny>,
        t_arr: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let (p, d, _) = array_ptr(timestep_arr)?;
        self.clock_ts = Some((p, d));
        let (p, d, _) = array_ptr(t_arr)?;
        self.clock_t = Some((p, d));
        Ok(())
    }

    fn step(&mut self, py: Python<'_>, tick: i64) -> PyResult<()> {
        let t = tick as f64 * self.dt;
        if let Some((p, d)) = self.clock_ts {
            write_value(p, d, 0, Value::I(tick));
        }
        if let Some((p, d)) = self.clock_t {
            write_value(p, d, 0, Value::F(t));
        }
        for p in &mut self.participants {
            match p.template {
                SpanTemplate::StateUpdate => {
                    let prog = p.program.bind(py).borrow();
                    prog.execute_core(py, Domain::Range(p.domain_n), p.mats.clone(), None)?;
                }
                SpanTemplate::Threshold | SpanTemplate::FusedSuThr => {
                    let (ev_ptr, ev_dtype, ev_len) = p.ev.unwrap();
                    let (cond_ptr, cond_dtype, cond_len) = p.cond.unwrap();
                    let compact = CompactInfo {
                        cond_ptr,
                        cond_dtype,
                        cond_len,
                        ev_ptr,
                        ev_dtype,
                        ev_len,
                        not_refr: p.not_refr,
                        lastspike: p.lastspike,
                        t,
                    };
                    let prog = p.program.bind(py).borrow();
                    prog.execute_core(
                        py,
                        Domain::Range(p.domain_n),
                        p.mats.clone(),
                        Some(compact),
                    )?;
                }
                SpanTemplate::Reset => {
                    let (ev_ptr, ev_dtype, ev_len) = p.ev.unwrap();
                    let count = read_value(ev_ptr, ev_dtype, ev_len - 1).to_i64() as usize;
                    let domain = span_domain(ev_ptr, ev_dtype, count)?;
                    let prog = p.program.bind(py).borrow();
                    prog.execute_core(py, domain, p.mats.clone(), None)?;
                }
                SpanTemplate::StateMonitor => {
                    let (iptr, idtype, ilen) = p.indices.unwrap();
                    let domain = span_domain(iptr, idtype, ilen)?;
                    {
                        let prog = p.program.bind(py).borrow();
                        prog.execute_core(py, domain, p.mats.clone(), None)?;
                    }
                    p.t_buffer.push(t);
                    for si in 0..p.rec_scratches.len() {
                        let (sptr, sdtype, slen) = p.rec_scratches[si];
                        for j in 0..slen {
                            let v = read_value(sptr, sdtype, j);
                            p.rec_buffers[si].push(v);
                        }
                    }
                }
                SpanTemplate::SpikeMonitor => {
                    let (ev_ptr, ev_dtype, ev_len) = p.ev.unwrap();
                    let n_events = read_value(ev_ptr, ev_dtype, ev_len - 1).to_i64() as usize;
                    let mut filtered: Vec<i64> = Vec::new();
                    for j in 0..n_events {
                        let idx = read_value(ev_ptr, ev_dtype, j).to_i64();
                        if idx >= p.start && idx < p.stop {
                            filtered.push(idx);
                        }
                    }
                    let n = filtered.len();
                    {
                        // The compiled program loads domain indices at
                        // the eventspace dtype's stride, so the filtered
                        // buffer must be built in that dtype (per-op
                        // dispatch gets this from the events array).
                        let prog = p.program.bind(py).borrow();
                        match ev_dtype {
                            DType::I32 => {
                                let f: Vec<i32> =
                                    filtered.iter().map(|&x| x as i32).collect();
                                prog.execute_core(
                                    py,
                                    Domain::I32(f.as_ptr(), f.len()),
                                    p.mats.clone(),
                                    None,
                                )?;
                            }
                            DType::I64 => {
                                prog.execute_core(
                                    py,
                                    Domain::I64(filtered.as_ptr(), n),
                                    p.mats.clone(),
                                    None,
                                )?;
                            }
                            _ => {
                                return Err(pyo3::exceptions::PyValueError::new_err(
                                    "span eventspace must be int32 or int64",
                                ))
                            }
                        }
                    }
                    if let Some((cptr, cdtype)) = p.count {
                        for &idx in &filtered {
                            let slot = (idx - p.start) as usize;
                            let cur = read_value(cptr, cdtype, slot).to_i64();
                            write_value(cptr, cdtype, slot, Value::I(cur + 1));
                        }
                    }
                    for &idx in &filtered {
                        p.spike_i.push(idx);
                        p.spike_t.push(t);
                    }
                    for si in 0..p.rec_scratches.len() {
                        let (sptr, sdtype, _) = p.rec_scratches[si];
                        for pos in 0..n {
                            let v = read_value(sptr, sdtype, pos);
                            p.spike_rec_buffers[si].push(v);
                        }
                    }
                }
                SpanTemplate::PushSpikes => {
                    let pathway = p
                        .pathway
                        .as_ref()
                        .expect("push_spikes participant without pathway");
                    pathway.bind(py).call_method0("push_spikes")?;
                }
                SpanTemplate::Synapses => {
                    // Mirror the runtime templates: peek the ready
                    // synapse ids, execute the per-synapse program over
                    // them (compiled for an i32 domain), then advance
                    // the queue -- also when nothing is ready.
                    let queue = p
                        .queue
                        .as_ref()
                        .expect("synapses participant without queue");
                    let queue = queue.bind(py);
                    let spiking = queue.call_method0("peek")?;
                    let (ptr, dtype, len) = array_ptr(&spiking)?;
                    if len > 0 {
                        let prog = p.program.bind(py).borrow();
                        match dtype {
                            DType::I32 => {
                                prog.execute_core(
                                    py,
                                    Domain::I32(ptr as *const i32, len),
                                    p.mats.clone(),
                                    None,
                                )?;
                            }
                            DType::I64 => {
                                let owned: Vec<i32> = (0..len)
                                    .map(|j| read_value(ptr, dtype, j).to_i64() as i32)
                                    .collect();
                                prog.execute_core(
                                    py,
                                    Domain::I32(owned.as_ptr(), owned.len()),
                                    p.mats.clone(),
                                    None,
                                )?;
                            }
                            _ => {
                                return Err(pyo3::exceptions::PyValueError::new_err(
                                    "synapse queue peek must be int32 or int64",
                                ))
                            }
                        }
                    }
                    queue.call_method0("advance")?;
                }
            }
        }
        Ok(())
    }

    fn run_step(&mut self, py: Python<'_>, tick: i64) -> PyResult<()> {
        self.step(py, tick)
    }

    /// Execute `n` consecutive steps starting at `start_tick` inside
    /// Rust (multi-step burst between Python breakpoints). Returns
    /// the number of steps completed. Callers must not burst across
    /// a tick where Python must observe state (breakpoints flush
    /// before/after such ticks in the Python leader logic).
    fn run_steps(
        &mut self,
        py: Python<'_>,
        start_tick: i64,
        n: i64,
    ) -> PyResult<i64> {
        let mut done = 0i64;
        while done < n {
            self.step(py, start_tick + done)?;
            done += 1;
        }
        Ok(done)
    }

    fn take_statemonitors(
        &mut self,
        py: Python<'_>,
    ) -> PyResult<Vec<(Py<PyAny>, Vec<Py<PyAny>>)>> {
        let mut out = Vec::new();
        for p in &mut self.participants {
            if p.template == SpanTemplate::StateMonitor {
                let t_arr = PyArray1::from_vec(py, std::mem::take(&mut p.t_buffer))
                    .into_any()
                    .unbind();
                let mut recs = Vec::new();
                for (si, buf) in p.rec_buffers.iter_mut().enumerate() {
                    let dtype = p.rec_scratches[si].1;
                    recs.push(values_to_array(py, &std::mem::take(buf), dtype));
                }
                out.push((t_arr, recs));
            }
        }
        Ok(out)
    }

    fn take_spikemonitors(
        &mut self,
        py: Python<'_>,
    ) -> PyResult<Vec<(Py<PyAny>, Py<PyAny>, Vec<Py<PyAny>>)>> {
        let mut out = Vec::new();
        for p in &mut self.participants {
            if p.template == SpanTemplate::SpikeMonitor {
                let i_arr = PyArray1::from_vec(py, std::mem::take(&mut p.spike_i))
                    .into_any()
                    .unbind();
                let t_arr = PyArray1::from_vec(py, std::mem::take(&mut p.spike_t))
                    .into_any()
                    .unbind();
                let mut recs = Vec::new();
                for (si, buf) in p.spike_rec_buffers.iter_mut().enumerate() {
                    let dtype = p.rec_scratches[si].1;
                    recs.push(values_to_array(py, &std::mem::take(buf), dtype));
                }
                out.push((i_arr, t_arr, recs));
            }
        }
        Ok(out)
    }
}

// ---------- Cranelift JIT translator ----------
//
// Translates the scalar/vector bytecode programs into a single native
// per-element loop function:
//
//   fn(len, slot_ptrs, ftemps, itemps, domain_ptr, rand_state, mat_ptrs,
//      pos_offset)
//
// `pos_offset` shifts range-domain positions and materialize indices so
// disjoint chunks of one program can run concurrently on separate
// threads with per-thread temp buffers.
//
// all parameters i64 (pointers passed as integers). Temp slots live in
// per-execute f64/i64 buffer arrays indexed by slot; materialized temps
// additionally write cast values to their scratch arrays at the current
// position. Any unsupported construct bails out to the scalar VM paths.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ty {
    F,
    I,
    B,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DomainSpec {
    Range,
    I32,
    I64,
}

fn dtype_ty(dt: DType) -> Ty {
    match dt {
        DType::F64 | DType::F32 => Ty::F,
        DType::Bool => Ty::B,
        _ => Ty::I,
    }
}

fn cty(ty: Ty) -> Type {
    match ty {
        Ty::F => ctypes::F64,
        _ => ctypes::I64,
    }
}

fn cty_mode(ty: Ty, vec2: bool) -> Type {
    if vec2 {
        match ty {
            Ty::F => ctypes::F64X2,
            _ => ctypes::I64X2,
        }
    } else {
        cty(ty)
    }
}

fn binop_result_ty(op: Arith, a: Ty, b: Ty) -> Ty {
    if op == Arith::Div {
        Ty::F
    } else if a == Ty::I && b == Ty::I {
        Ty::I
    } else {
        Ty::F
    }
}

fn dtype_elem_size(dt: DType) -> i64 {
    match dt {
        DType::F64 | DType::I64 | DType::U64 => 8,
        DType::F32 | DType::I32 | DType::U32 => 4,
        DType::I16 | DType::U16 => 2,
        _ => 1,
    }
}

fn dtype_load_ty(dt: DType) -> Type {
    match dt {
        DType::F64 => ctypes::F64,
        DType::F32 => ctypes::F32,
        DType::I64 | DType::U64 => ctypes::I64,
        DType::I32 | DType::U32 => ctypes::I32,
        DType::I16 | DType::U16 => ctypes::I16,
        _ => ctypes::I8,
    }
}

fn int_cc(op: Cmp) -> IntCC {
    match op {
        Cmp::Lt => IntCC::SignedLessThan,
        Cmp::Le => IntCC::SignedLessThanOrEqual,
        Cmp::Gt => IntCC::SignedGreaterThan,
        Cmp::Ge => IntCC::SignedGreaterThanOrEqual,
        Cmp::Eq => IntCC::Equal,
        Cmp::Ne => IntCC::NotEqual,
    }
}

fn float_cc(op: Cmp) -> FloatCC {
    match op {
        Cmp::Lt => FloatCC::LessThan,
        Cmp::Le => FloatCC::LessThanOrEqual,
        Cmp::Gt => FloatCC::GreaterThan,
        Cmp::Ge => FloatCC::GreaterThanOrEqual,
        Cmp::Eq => FloatCC::Equal,
        Cmp::Ne => FloatCC::NotEqual,
    }
}

const MATH1_NAMES: [&str; 13] = [
    "exp", "log", "log10", "sqrt", "sin", "cos", "tan", "sinh", "cosh", "tanh", "asin", "acos",
    "atan",
];

struct Translator<'a, 'b> {
    bcx: FunctionBuilder<'b>,
    slots: &'a [Slot],
    spec: DomainSpec,
    // F64X2/I64X2 two-lanes-per-iteration mode (range domains only):
    // values are vectors, temps use a 16-byte stride, float compares
    // and selects are scalarized per lane, and unsupported constructs
    // return Err so the caller falls back to the scalar paths.
    vec2: bool,
    frefs: &'a std::collections::HashMap<String, FuncRef>,
    mat_dtypes: &'a [Option<DType>],
    p_slot_ptrs: IrValue,
    p_ftemps: IrValue,
    p_itemps: IrValue,
    p_domain: IrValue,
    p_rand: IrValue,
    p_mat_ptrs: IrValue,
    p_offset: IrValue,
    // Slot base pointers loaded once in the entry block (they cannot
    // change during execution), instead of reloading per access.
    slot_ptr_vals: Vec<IrValue>,
    pos: IrValue,
    temp_tys: Vec<Option<Ty>>,
}

impl<'a, 'b> Translator<'a, 'b> {
    fn iconst(&mut self, v: i64) -> IrValue {
        self.bcx.ins().iconst(ctypes::I64, v)
    }
    fn iconst8(&mut self, v: i64) -> IrValue {
        self.bcx.ins().iconst(ctypes::I8, v)
    }
    fn fconst(&mut self, x: f64) -> IrValue {
        self.bcx.ins().f64const(x)
    }
    fn lane_ty(&self, ty: Ty) -> Type {
        cty_mode(ty, self.vec2)
    }
    // Broadcast a scalar value to both lanes in vec2 mode; identity
    // in scalar mode.
    fn splat1(&mut self, v: IrValue, ty: Ty) -> IrValue {
        if self.vec2 {
            let lt = self.lane_ty(ty);
            self.bcx.ins().splat(lt, v)
        } else {
            v
        }
    }
    fn zero_i(&mut self) -> IrValue {
        self.viconst(0)
    }
    // Integer constant in the current lane mode. Vector immediates
    // must be built as splat(scalar iconst): a bare iconst with a
    // vector type is rejected by the Cranelift verifier.
    fn viconst(&mut self, v: i64) -> IrValue {
        if self.vec2 {
            let s = self.iconst(v);
            self.bcx.ins().splat(ctypes::I64X2, s)
        } else {
            self.iconst(v)
        }
    }
    fn slot_ptr(&mut self, slot: usize) -> IrValue {
        self.slot_ptr_vals[slot]
    }

    fn domain_value(&mut self) -> Result<IrValue, String> {
        Ok(match self.spec {
            DomainSpec::Range => {
                let pos = self.pos;
                let off = self.p_offset;
                self.bcx.ins().iadd(pos, off)
            }
            DomainSpec::I32 => {
                // pos_offset selects the starting position within the
                // index array (parallel chunking); without it every
                // chunk would re-read the array head.
                let base = self.p_domain;
                let pos = self.bcx.ins().iadd(self.pos, self.p_offset);
                let four = self.iconst(4);
                let off = self.bcx.ins().imul(pos, four);
                let addr = self.bcx.ins().iadd(base, off);
                let v = self.bcx.ins().load(ctypes::I32, MemFlags::new(), addr, 0);
                self.bcx.ins().sextend(ctypes::I64, v)
            }
            DomainSpec::I64 => {
                let base = self.p_domain;
                let pos = self.bcx.ins().iadd(self.pos, self.p_offset);
                let eight = self.iconst(8);
                let off = self.bcx.ins().imul(pos, eight);
                let addr = self.bcx.ins().iadd(base, off);
                self.bcx.ins().load(ctypes::I64, MemFlags::new(), addr, 0)
            }
        })
    }

    fn eff_index(&mut self, slot: usize) -> Result<IrValue, String> {
        let index_slot = match &self.slots[slot] {
            Slot::Array { index_slot, .. } => *index_slot,
            _ => -1,
        };
        if self.vec2 && index_slot >= 0 {
            // Vec2 loads/stores are contiguous only; index-array
            // gathers are left to the scalar paths.
            return Err("vec2 gather".into());
        }
        if index_slot >= 0 {
            let islot = index_slot as usize;
            let idtype = match &self.slots[islot] {
                Slot::ScalarArray { dtype, .. } | Slot::Array { dtype, .. } => *dtype,
                _ => return Err("bad index slot".into()),
            };
            if dtype_ty(idtype) == Ty::F {
                return Err("float index array".into());
            }
            let dom = self.domain_value()?;
            let base = self.slot_ptr(islot);
            let sz = self.iconst(dtype_elem_size(idtype));
            let off = self.bcx.ins().imul(dom, sz);
            let addr = self.bcx.ins().iadd(base, off);
            let (v, _) = self.load_typed(addr, idtype)?;
            Ok(v)
        } else {
            self.domain_value()
        }
    }

    fn to_f64(&mut self, v: (IrValue, Ty)) -> IrValue {
        match v.1 {
            Ty::F => v.0,
            _ => {
                let lt = self.lane_ty(Ty::F);
                self.bcx.ins().fcvt_from_sint(lt, v.0)
            }
        }
    }
    fn to_i64(&mut self, v: (IrValue, Ty)) -> IrValue {
        match v.1 {
            Ty::F => self.bcx.ins().fcvt_to_sint_sat(ctypes::I64, v.0),
            _ => v.0,
        }
    }
    fn to_bool_i8(&mut self, v: (IrValue, Ty)) -> IrValue {
        match v.1 {
            Ty::F => {
                let z = self.fconst(0.0);
                self.bcx.ins().fcmp(FloatCC::NotEqual, v.0, z)
            }
            _ => {
                let z = self.iconst(0);
                self.bcx.ins().icmp(IntCC::NotEqual, v.0, z)
            }
        }
    }

    fn load_typed(&mut self, addr: IrValue, dtype: DType) -> Result<(IrValue, Ty), String> {
        let raw = self
            .bcx
            .ins()
            .load(dtype_load_ty(dtype), MemFlags::new(), addr, 0);
        Ok(match dtype {
            DType::F64 => (raw, Ty::F),
            DType::F32 => {
                let v = self.bcx.ins().fpromote(ctypes::F64, raw);
                (v, Ty::F)
            }
            DType::I8 | DType::I16 | DType::I32 => {
                let v = self.bcx.ins().sextend(ctypes::I64, raw);
                (v, Ty::I)
            }
            DType::U8 | DType::U16 | DType::U32 => {
                let v = self.bcx.ins().uextend(ctypes::I64, raw);
                (v, Ty::I)
            }
            DType::I64 | DType::U64 => (raw, Ty::I),
            DType::Bool => {
                let v = self.bcx.ins().uextend(ctypes::I64, raw);
                (v, Ty::B)
            }
        })
    }

    fn cast_store(&mut self, addr: IrValue, dtype: DType, val: (IrValue, Ty)) -> Result<(), String> {
        match dtype {
            DType::F64 => {
                let x = self.to_f64(val);
                self.bcx.ins().store(MemFlags::new(), x, addr, 0);
            }
            DType::F32 => {
                let x = self.to_f64(val);
                let y = self.bcx.ins().fdemote(ctypes::F32, x);
                self.bcx.ins().store(MemFlags::new(), y, addr, 0);
            }
            DType::I64 | DType::U64 => {
                let x = self.to_i64(val);
                self.bcx.ins().store(MemFlags::new(), x, addr, 0);
            }
            DType::I32 | DType::U32 => {
                let x = self.to_i64(val);
                let y = self.bcx.ins().ireduce(ctypes::I32, x);
                self.bcx.ins().store(MemFlags::new(), y, addr, 0);
            }
            DType::I16 | DType::U16 => {
                let x = self.to_i64(val);
                let y = self.bcx.ins().ireduce(ctypes::I16, x);
                self.bcx.ins().store(MemFlags::new(), y, addr, 0);
            }
            DType::I8 | DType::U8 => {
                let x = self.to_i64(val);
                let y = self.bcx.ins().ireduce(ctypes::I8, x);
                self.bcx.ins().store(MemFlags::new(), y, addr, 0);
            }
            DType::Bool => {
                let b = self.to_bool_i8(val);
                self.bcx.ins().store(MemFlags::new(), b, addr, 0);
            }
        }
        Ok(())
    }

    fn const_ir(&mut self, v: Value) -> (IrValue, Ty) {
        match v {
            Value::F(x) => {
                let s = self.fconst(x);
                let s = self.splat1(s, Ty::F);
                (s, Ty::F)
            }
            Value::I(x) => (self.viconst(x), Ty::I),
            Value::B(b) => (self.viconst(if b { 1 } else { 0 }), Ty::B),
        }
    }

    fn load_slot(&mut self, slot: usize) -> Result<(IrValue, Ty), String> {
        enum Info {
            Const(Value),
            Scalar(DType),
            Arr(DType),
            Temp,
            Ta,
        }
        let info = match &self.slots[slot] {
            Slot::Const(v) => Info::Const(*v),
            Slot::ScalarArray { dtype, .. } => Info::Scalar(*dtype),
            Slot::Array { dtype, .. } => Info::Arr(*dtype),
            Slot::Temp => Info::Temp,
            Slot::TimedArray { .. } => Info::Ta,
        };
        match info {
            Info::Const(v) => Ok(self.const_ir(v)),
            Info::Scalar(dt) => {
                let base = self.slot_ptr(slot);
                let (v, ty) = self.load_typed(base, dt)?;
                let v = self.splat1(v, ty);
                Ok((v, ty))
            }
            Info::Arr(dt) => {
                if self.vec2 {
                    // Contiguous two-lane load (eff_index rejects
                    // gathers in vec2 mode). Native vector loads for
                    // f64/i64 slots; per-lane scalar loads otherwise
                    // (bool/int32/float32 arrays).
                    let eff = self.eff_index(slot)?;
                    let base = self.slot_ptr(slot);
                    match dt {
                        DType::F64 => {
                            let sz = self.iconst(dtype_elem_size(dt));
                            let off = self.bcx.ins().imul(eff, sz);
                            let addr = self.bcx.ins().iadd(base, off);
                            let v =
                                self.bcx.ins().load(ctypes::F64X2, MemFlags::new(), addr, 0);
                            return Ok((v, Ty::F));
                        }
                        DType::I64 | DType::U64 => {
                            let sz = self.iconst(dtype_elem_size(dt));
                            let off = self.bcx.ins().imul(eff, sz);
                            let addr = self.bcx.ins().iadd(base, off);
                            let v =
                                self.bcx.ins().load(ctypes::I64X2, MemFlags::new(), addr, 0);
                            return Ok((v, Ty::I));
                        }
                        DType::Bool => {
                            // One 2-byte load for both lanes instead
                            // of two per-lane byte loads + inserts.
                            // Byte unpacking assumes a little-endian
                            // target (x86-64, AArch64, Wasm all are).
                            let addr = self.bcx.ins().iadd(base, eff);
                            let w = self
                                .bcx
                                .ins()
                                .load(ctypes::I16, MemFlags::new(), addr, 0);
                            let w = self.bcx.ins().uextend(ctypes::I64, w);
                            let ff = self.iconst(0xff);
                            let b0 = self.bcx.ins().band(w, ff);
                            let eight = self.iconst(8);
                            let sh = self.bcx.ins().ushr(w, eight);
                            let b1 = self.bcx.ins().band(sh, ff);
                            let z = self.zero_i();
                            let v = self.bcx.ins().insertlane(z, b0, 0);
                            let v = self.bcx.ins().insertlane(v, b1, 1);
                            return Ok((v, Ty::B));
                        }
                        _ => {
                            let sz = self.iconst(dtype_elem_size(dt));
                            let mut acc: Option<(IrValue, Ty)> = None;
                            for lane in 0..2u8 {
                                let idx = if lane == 0 {
                                    eff
                                } else {
                                    let one = self.iconst(1);
                                    self.bcx.ins().iadd(eff, one)
                                };
                                let off = self.bcx.ins().imul(idx, sz);
                                let addr = self.bcx.ins().iadd(base, off);
                                let (lv, ty) = self.load_typed(addr, dt)?;
                                acc = Some(match acc {
                                    None => {
                                        let z = if ty == Ty::F {
                                            let z0 = self.fconst(0.0);
                                            self.splat1(z0, Ty::F)
                                        } else {
                                            self.zero_i()
                                        };
                                        (self.bcx.ins().insertlane(z, lv, lane), ty)
                                    }
                                    Some((a, ty)) => {
                                        (self.bcx.ins().insertlane(a, lv, lane), ty)
                                    }
                                });
                            }
                            return Ok(acc.unwrap());
                        }
                    }
                }
                let eff = self.eff_index(slot)?;
                let base = self.slot_ptr(slot);
                let sz = self.iconst(dtype_elem_size(dt));
                let off = self.bcx.ins().imul(eff, sz);
                let addr = self.bcx.ins().iadd(base, off);
                self.load_typed(addr, dt)
            }
            Info::Temp => {
                let ty = self.temp_tys[slot].ok_or("temp load without type")?;
                let base = if ty == Ty::F { self.p_ftemps } else { self.p_itemps };
                if self.vec2 {
                    let lt = self.lane_ty(ty);
                    let v = self
                        .bcx
                        .ins()
                        .load(lt, MemFlags::new(), base, (slot * 16) as i32);
                    return Ok((v, ty));
                }
                let v = self
                    .bcx
                    .ins()
                    .load(cty(ty), MemFlags::new(), base, (slot * 8) as i32);
                Ok((v, ty))
            }
            Info::Ta => Err("TimedArray loaded as value".into()),
        }
    }

    fn store_slot(&mut self, slot: usize, val: (IrValue, Ty)) -> Result<(), String> {
        enum Info {
            Temp,
            Scalar(DType),
            Arr(DType),
        }
        let info = match &self.slots[slot] {
            Slot::Temp => Info::Temp,
            Slot::ScalarArray { dtype, .. } => Info::Scalar(*dtype),
            Slot::Array { dtype, .. } => Info::Arr(*dtype),
            _ => return Err("bad store target".into()),
        };
        match info {
            Info::Temp => {
                self.temp_tys[slot] = Some(val.1);
                let base = if val.1 == Ty::F { self.p_ftemps } else { self.p_itemps };
                let tstride = if self.vec2 { 16 } else { 8 };
                self.bcx
                    .ins()
                    .store(MemFlags::new(), val.0, base, (slot * tstride) as i32);
                if let Some(mdt) = self.mat_dtypes[slot] {
                    let zero = self.iconst(0);
                    let bases = self.p_mat_ptrs;
                    let mptr = self
                        .bcx
                        .ins()
                        .load(ctypes::I64, MemFlags::new(), bases, (slot * 8) as i32);
                    let has = self.bcx.ins().icmp(IntCC::NotEqual, mptr, zero);
                    let body = self.bcx.create_block();
                    let join = self.bcx.create_block();
                    self.bcx.ins().brif(has, body, &[], join, &[]);
                    self.bcx.switch_to_block(body);
                    let pos = self.pos;
                    let poff = self.p_offset;
                    let gpos = self.bcx.ins().iadd(pos, poff);
                    let sz = self.iconst(dtype_elem_size(mdt));
                    let off = self.bcx.ins().imul(gpos, sz);
                    let addr = self.bcx.ins().iadd(mptr, off);
                    if self.vec2 {
                        // Materialize per lane with scalar stores.
                        for lane in 0..2u8 {
                            let lanep = self.bcx.ins().extractlane(val.0, lane);
                            let addr_l = if lane == 0 {
                                addr
                            } else {
                                let one = self.iconst(1);
                                let gpos1 = self.bcx.ins().iadd(gpos, one);
                                let off1 = self.bcx.ins().imul(gpos1, sz);
                                self.bcx.ins().iadd(mptr, off1)
                            };
                            self.cast_store(addr_l, mdt, (lanep, val.1))?;
                        }
                    } else {
                        self.cast_store(addr, mdt, val)?;
                    }
                    self.bcx.ins().jump(join, &[]);
                    self.bcx.switch_to_block(join);
                }
                Ok(())
            }
            Info::Scalar(dt) => {
                if self.vec2 {
                    // Per-element writes to scalar variables have no
                    // sound two-lane meaning; keep them scalar.
                    return Err("vec2 scalar store".into());
                }
                let base = self.slot_ptr(slot);
                self.cast_store(base, dt, val)
            }
            Info::Arr(dt) => {
                if self.vec2 {
                    let eff = self.eff_index(slot)?;
                    let base = self.slot_ptr(slot);
                    match (dt, val.1) {
                        (DType::F64, Ty::F) => {
                            let sz = self.iconst(dtype_elem_size(dt));
                            let off = self.bcx.ins().imul(eff, sz);
                            let addr = self.bcx.ins().iadd(base, off);
                            self.bcx.ins().store(MemFlags::new(), val.0, addr, 0);
                        }
                        (DType::F64, _) => {
                            let sz = self.iconst(dtype_elem_size(dt));
                            let off = self.bcx.ins().imul(eff, sz);
                            let addr = self.bcx.ins().iadd(base, off);
                            let x =
                                self.bcx.ins().fcvt_from_sint(ctypes::F64X2, val.0);
                            self.bcx.ins().store(MemFlags::new(), x, addr, 0);
                        }
                        (DType::I64 | DType::U64, Ty::I | Ty::B) => {
                            let sz = self.iconst(dtype_elem_size(dt));
                            let off = self.bcx.ins().imul(eff, sz);
                            let addr = self.bcx.ins().iadd(base, off);
                            self.bcx.ins().store(MemFlags::new(), val.0, addr, 0);
                        }
                        _ => {
                            // Per-lane scalar stores with full cast
                            // semantics (bool/narrow/float->int slots).
                            let sz = self.iconst(dtype_elem_size(dt));
                            for lane in 0..2u8 {
                                let lanep = self.bcx.ins().extractlane(val.0, lane);
                                let idx = if lane == 0 {
                                    eff
                                } else {
                                    let one = self.iconst(1);
                                    self.bcx.ins().iadd(eff, one)
                                };
                                let off = self.bcx.ins().imul(idx, sz);
                                let addr = self.bcx.ins().iadd(base, off);
                                self.cast_store(addr, dt, (lanep, val.1))?;
                            }
                        }
                    }
                    return Ok(());
                }
                let eff = self.eff_index(slot)?;
                let base = self.slot_ptr(slot);
                let sz = self.iconst(dtype_elem_size(dt));
                let off = self.bcx.ins().imul(eff, sz);
                let addr = self.bcx.ins().iadd(base, off);
                self.cast_store(addr, dt, val)
            }
        }
    }

    fn neg_ir(&mut self, v: (IrValue, Ty)) -> (IrValue, Ty) {
        match v.1 {
            Ty::F => (self.bcx.ins().fneg(v.0), Ty::F),
            _ => {
                let z = self.zero_i();
                (self.bcx.ins().isub(z, v.0), Ty::I)
            }
        }
    }

    fn not_ir(&mut self, v: (IrValue, Ty)) -> Result<(IrValue, Ty), String> {
        if self.vec2 {
            Ok(match v.1 {
                Ty::B => {
                    let n = self.bcx.ins().bnot(v.0);
                    let one = self.viconst(1);
                    (self.bcx.ins().band(n, one), Ty::B)
                }
                Ty::I => {
                    let z = self.viconst(0);
                    let c = self.bcx.ins().icmp(IntCC::Equal, v.0, z);
                    let one = self.viconst(1);
                    (self.bcx.ins().band(c, one), Ty::B)
                }
                Ty::F => return Err("vec2 not float".into()),
            })
        } else {
            let c8 = self.to_bool_i8(v);
            let z = self.iconst8(0);
            let inv = self.bcx.ins().icmp(IntCC::Equal, c8, z);
            let r = self.bcx.ins().uextend(ctypes::I64, inv);
            Ok((r, Ty::B))
        }
    }

    fn binop_ir(
        &mut self,
        op: Arith,
        a: (IrValue, Ty),
        b: (IrValue, Ty),
    ) -> Result<(IrValue, Ty), String> {
        if binop_result_ty(op, a.1, b.1) == Ty::F {
            let x = self.to_f64(a);
            let y = self.to_f64(b);
            let v = match op {
                Arith::Add => self.bcx.ins().fadd(x, y),
                Arith::Sub => self.bcx.ins().fsub(x, y),
                Arith::Mul => self.bcx.ins().fmul(x, y),
                Arith::Div => self.bcx.ins().fdiv(x, y),
                Arith::Pow => {
                    if self.vec2 {
                        return Err("vec2 pow".into());
                    }
                    let f = *self.frefs.get("pow").ok_or("no pow symbol")?;
                    let c = self.bcx.ins().call(f, &[x, y]);
                    self.bcx.inst_results(c)[0]
                }
                Arith::Mod => {
                    if self.vec2 {
                        return Err("vec2 float mod".into());
                    }
                    let q = self.bcx.ins().fdiv(x, y);
                    let fl = self.bcx.ins().floor(q);
                    let prod = self.bcx.ins().fmul(y, fl);
                    self.bcx.ins().fsub(x, prod)
                }
            };
            Ok((v, Ty::F))
        } else {
            let v = match op {
                Arith::Add => self.bcx.ins().iadd(a.0, b.0),
                Arith::Sub => self.bcx.ins().isub(a.0, b.0),
                Arith::Mul => self.bcx.ins().imul(a.0, b.0),
                Arith::Mod => {
                    if self.vec2 {
                        return Err("vec2 int mod".into());
                    }
                    // Euclidean modulo: ((a % b) + b) % b, truncating srem.
                    let r0 = self.bcx.ins().srem(a.0, b.0);
                    let r1 = self.bcx.ins().iadd(r0, b.0);
                    self.bcx.ins().srem(r1, b.0)
                }
                _ => return Err("bad int binop".into()),
            };
            Ok((v, Ty::I))
        }
    }

    fn cmp_ir(&mut self, op: Cmp, a: (IrValue, Ty), b: (IrValue, Ty)) -> (IrValue, Ty) {
        if self.vec2 {
            if a.1 == Ty::I && b.1 == Ty::I {
                // Native vector icmp, normalized to 0/1 lanes.
                let c = self.bcx.ins().icmp(int_cc(op), a.0, b.0);
                let one = self.viconst(1);
                let v = self.bcx.ins().band(c, one);
                return (v, Ty::B);
            }
            // Vector fcmp has no x86 lowering in Cranelift 0.130;
            // scalarize per lane (extract, scalar fcmp, insert).
            let x = self.to_f64(a);
            let y = self.to_f64(b);
            let cc = float_cc(op);
            let mut acc = self.viconst(0);
            for lane in 0..2u8 {
                let ea = self.bcx.ins().extractlane(x, lane);
                let eb = self.bcx.ins().extractlane(y, lane);
                let c = self.bcx.ins().fcmp(cc, ea, eb);
                let n = self.bcx.ins().uextend(ctypes::I64, c);
                acc = self.bcx.ins().insertlane(acc, n, lane);
            }
            return (acc, Ty::B);
        }
        let r = if a.1 == Ty::I && b.1 == Ty::I {
            self.bcx.ins().icmp(int_cc(op), a.0, b.0)
        } else {
            let x = self.to_f64(a);
            let y = self.to_f64(b);
            self.bcx.ins().fcmp(float_cc(op), x, y)
        };
        let v = self.bcx.ins().uextend(ctypes::I64, r);
        (v, Ty::B)
    }

    fn select_ir(
        &mut self,
        c: (IrValue, Ty),
        t: (IrValue, Ty),
        e: (IrValue, Ty),
    ) -> Result<(IrValue, Ty), String> {
        // Result type unification mirrors binop rules: F wins, then I.
        let rty = if t.1 == Ty::F || e.1 == Ty::F {
            Ty::F
        } else if t.1 == Ty::I || e.1 == Ty::I {
            Ty::I
        } else {
            Ty::B
        };
        let (tv, ev) = if rty == Ty::F {
            (self.to_f64(t), self.to_f64(e))
        } else {
            (t.0, e.0)
        };
        if self.vec2 {
            if c.1 != Ty::F {
                // Vector bitselect: expand 0/1 condition lanes to
                // all-ones/all-zero masks (icmp), then blend. Lowers
                // to pblendvb/and-or on x86 and selects exactly the
                // same lanes as the scalarized form below.
                let z = self.viconst(0);
                let mask = self.bcx.ins().icmp(IntCC::NotEqual, c.0, z);
                let mask = if rty == Ty::F {
                    self.bcx.ins().bitcast(ctypes::F64X2, MemFlags::new(), mask)
                } else {
                    mask
                };
                let r = self.bcx.ins().bitselect(mask, tv, ev);
                return Ok((r, rty));
            }
            // Float conditions keep the scalarized form.
            let mut acc = if rty == Ty::F {
                let z = self.fconst(0.0);
                self.splat1(z, Ty::F)
            } else {
                self.viconst(0)
            };
            for lane in 0..2u8 {
                let cl = self.bcx.ins().extractlane(c.0, lane);
                let tl = self.bcx.ins().extractlane(tv, lane);
                let el = self.bcx.ins().extractlane(ev, lane);
                let s = self.bcx.ins().select(cl, tl, el);
                acc = self.bcx.ins().insertlane(acc, s, lane);
            }
            return Ok((acc, rty));
        }
        let v = self.bcx.ins().select(c.0, tv, ev);
        Ok((v, rty))
    }

    fn sign_ir(&mut self, a: (IrValue, Ty)) -> Result<(IrValue, Ty), String> {
        let x = self.to_f64(a);
        let isnan = self.bcx.ins().fcmp(FloatCC::NotEqual, x, x);
        let nan_block = self.bcx.create_block();
        let main_block = self.bcx.create_block();
        let join_block = self.bcx.create_block();
        let join_param = self.bcx.append_block_param(join_block, ctypes::F64);
        let nan_val = self.fconst(f64::NAN);
        self.bcx.ins().brif(isnan, nan_block, &[], main_block, &[]);
        self.bcx.switch_to_block(nan_block);
        self.bcx.ins().jump(join_block, &[BlockArg::Value(nan_val)]);
        self.bcx.switch_to_block(main_block);
        let zero = self.fconst(0.0);
        let gt = self.bcx.ins().fcmp(FloatCC::GreaterThan, x, zero);
        let lt = self.bcx.ins().fcmp(FloatCC::LessThan, x, zero);
        let g = self.bcx.ins().uextend(ctypes::I64, gt);
        let l = self.bcx.ins().uextend(ctypes::I64, lt);
        let d = self.bcx.ins().isub(g, l);
        let df = self.bcx.ins().fcvt_from_sint(ctypes::F64, d);
        self.bcx.ins().jump(join_block, &[BlockArg::Value(df)]);
        self.bcx.switch_to_block(join_block);
        Ok((join_param, Ty::F))
    }

    fn call_ir(
        &mut self,
        func: u8,
        args: Vec<(IrValue, Ty)>,
    ) -> Result<(IrValue, Ty), String> {
        match func {
            0..=12 => {
                let x = self.to_f64(args[0]);
                if func == 3 {
                    let v = self.bcx.ins().sqrt(x);
                    return Ok((v, Ty::F));
                }
                let name = MATH1_NAMES[func as usize];
                let f = *self.frefs.get(name).ok_or("missing libm symbol")?;
                let c = self.bcx.ins().call(f, &[x]);
                Ok((self.bcx.inst_results(c)[0], Ty::F))
            }
            13 => {
                let x = self.to_f64(args[0]);
                let v = self.bcx.ins().fabs(x);
                Ok((v, Ty::F))
            }
            14 => self.sign_ir(args[0]),
            15 => {
                let a = self.to_f64(args[0]);
                let lo = self.to_f64(args[1]);
                let hi = self.to_f64(args[2]);
                let c1 = self.bcx.ins().fcmp(FloatCC::LessThan, a, lo);
                let t = self.bcx.ins().select(c1, lo, a);
                let c2 = self.bcx.ins().fcmp(FloatCC::GreaterThan, t, hi);
                let v = self.bcx.ins().select(c2, hi, t);
                Ok((v, Ty::F))
            }
            16 => {
                let v = self.to_i64(args[0]);
                Ok((v, Ty::I))
            }
            17 => {
                let x = self.to_f64(args[0]);
                let v = self.bcx.ins().ceil(x);
                Ok((v, Ty::F))
            }
            18 => {
                let x = self.to_f64(args[0]);
                let v = self.bcx.ins().floor(x);
                Ok((v, Ty::F))
            }
            19 => {
                let t = self.to_f64(args[0]);
                let dt = self.to_f64(args[1]);
                let c0 = self.fconst(1e-3);
                let c = self.splat1(c0, Ty::F);
                let scaled = self.bcx.ins().fmul(c, dt);
                let num = self.bcx.ins().fadd(t, scaled);
                let q = self.bcx.ins().fdiv(num, dt);
                if self.vec2 {
                    // Vector fcvt_to_sint is unsupported; scalarize.
                    let mut acc = self.viconst(0);
                    for lane in 0..2u8 {
                        let lq = self.bcx.ins().extractlane(q, lane);
                        let lv = self.bcx.ins().fcvt_to_sint_sat(ctypes::I64, lq);
                        acc = self.bcx.ins().insertlane(acc, lv, lane);
                    }
                    return Ok((acc, Ty::I));
                }
                let v = self.bcx.ins().fcvt_to_sint_sat(ctypes::I64, q);
                Ok((v, Ty::I))
            }
            20 | 21 => {
                let f = *self.frefs.get("brian_rand_draw").ok_or("missing rand symbol")?;
                let prand = self.p_rand;
                let which = self.iconst(if func == 20 { 1 } else { 0 });
                let c = self.bcx.ins().call(f, &[prand, which]);
                Ok((self.bcx.inst_results(c)[0], Ty::F))
            }
            22 | 23 => {
                let x = self.to_f64(args[0]);
                let name = if func == 22 { "log1p" } else { "expm1" };
                let f = *self.frefs.get(name).ok_or("missing libm symbol")?;
                let c = self.bcx.ins().call(f, &[x]);
                Ok((self.bcx.inst_results(c)[0], Ty::F))
            }
            24 => {
                // exprel: scipy/Brian2 semantics (see exprel_fn).
                let x = self.to_f64(args[0]);
                let ax = self.bcx.ins().fabs(x);
                let eps = self.fconst(1e-16);
                let small = self.bcx.ins().fcmp(FloatCC::LessThan, ax, eps);
                let big_limit = self.fconst(717.0);
                let big = self.bcx.ins().fcmp(FloatCC::GreaterThan, x, big_limit);
                let f = *self.frefs.get("expm1").ok_or("missing libm symbol")?;
                let c = self.bcx.ins().call(f, &[x]);
                let e = self.bcx.inst_results(c)[0];
                let mid = self.bcx.ins().fdiv(e, x);
                let one = self.fconst(1.0);
                let r1 = self.bcx.ins().select(small, one, mid);
                let inf = self.fconst(f64::INFINITY);
                let v = self.bcx.ins().select(big, inf, r1);
                Ok((v, Ty::F))
            }
            _ => Err(format!("unknown func {func}")),
        }
    }

    fn call_ta_ir(
        &mut self,
        slot: usize,
        args: Vec<(IrValue, Ty)>,
    ) -> Result<(IrValue, Ty), String> {
        let (rows, cols, epsilon, k) = match &self.slots[slot] {
            Slot::TimedArray {
                rows,
                cols,
                epsilon,
                k,
                ..
            } => (*rows, *cols, *epsilon, *k),
            _ => return Err("call_ta on non-TimedArray slot".into()),
        };
        if cols == 0 && args.len() != 1 {
            return Err("TimedArray 1-D expects 1 arg".into());
        }
        if cols != 0 && args.len() != 2 {
            return Err("TimedArray 2-D expects 2 args".into());
        }
        let values = self.slot_ptr(slot);
        let t = self.to_f64(args[0]);
        let eps = self.fconst(epsilon);
        let ts0 = self.bcx.ins().fdiv(t, eps);
        let half = self.fconst(0.5);
        let ts1 = self.bcx.ins().fadd(ts0, half);
        let kk = self.fconst(k);
        let ts2f = self.bcx.ins().fdiv(ts1, kk);
        let ts = self.bcx.ins().fcvt_to_sint_sat(ctypes::I64, ts2f);
        let zero = self.iconst(0);
        let c_lo = self.bcx.ins().icmp(IntCC::SignedLessThan, ts, zero);
        let ts_lo = self.bcx.ins().select(c_lo, zero, ts);
        let maxv = self.iconst(rows as i64 - 1);
        let c_hi = self.bcx.ins().icmp(IntCC::SignedGreaterThan, ts_lo, maxv);
        let ts_c = self.bcx.ins().select(c_hi, maxv, ts_lo);
        if cols == 0 {
            let eight = self.iconst(8);
            let off = self.bcx.ins().imul(ts_c, eight);
            let addr = self.bcx.ins().iadd(values, off);
            let v = self.bcx.ins().load(ctypes::F64, MemFlags::new(), addr, 0);
            Ok((v, Ty::F))
        } else {
            let i = self.to_i64(args[1]);
            let zero = self.iconst(0);
            let c1 = self.bcx.ins().icmp(IntCC::SignedLessThan, i, zero);
            let i1 = self.bcx.ins().select(c1, zero, i);
            let maxc = self.iconst(cols as i64 - 1);
            let c2 = self.bcx.ins().icmp(IntCC::SignedGreaterThan, i1, maxc);
            let i_c = self.bcx.ins().select(c2, maxc, i1);
            let cc = self.iconst(cols as i64);
            let base = self.bcx.ins().imul(ts_c, cc);
            let idx = self.bcx.ins().iadd(base, i_c);
            let eight = self.iconst(8);
            let off = self.bcx.ins().imul(idx, eight);
            let addr = self.bcx.ins().iadd(values, off);
            let loaded = self.bcx.ins().load(ctypes::F64, MemFlags::new(), addr, 0);
            let v_lo = self.bcx.ins().icmp(IntCC::SignedGreaterThanOrEqual, i, zero);
            let v_hi = self.bcx.ins().icmp(IntCC::SignedLessThanOrEqual, i, maxc);
            let valid = self.bcx.ins().band(v_lo, v_hi);
            let nan = self.fconst(f64::NAN);
            let v = self.bcx.ins().select(valid, loaded, nan);
            Ok((v, Ty::F))
        }
    }
}

extern "C" {
    fn exp(x: f64) -> f64;
    fn log(x: f64) -> f64;
    fn log10(x: f64) -> f64;
    fn sin(x: f64) -> f64;
    fn cos(x: f64) -> f64;
    fn tan(x: f64) -> f64;
    fn sinh(x: f64) -> f64;
    fn cosh(x: f64) -> f64;
    fn tanh(x: f64) -> f64;
    fn asin(x: f64) -> f64;
    fn acos(x: f64) -> f64;
    fn atan(x: f64) -> f64;
    fn pow(x: f64, y: f64) -> f64;
}

unsafe extern "C" fn log1p_c(x: f64) -> f64 {
    x.ln_1p()
}

unsafe extern "C" fn expm1_c(x: f64) -> f64 {
    x.exp_m1()
}

fn reg_fn1(b: &mut JITBuilder, name: &str, f: unsafe extern "C" fn(f64) -> f64) {
    b.symbol(name, f as usize as *const u8);
}
fn reg_fn2(b: &mut JITBuilder, name: &str, f: unsafe extern "C" fn(f64, f64) -> f64) {
    b.symbol(name, f as usize as *const u8);
}

fn make_jit_module() -> Result<JITModule, String> {
    let mut flag_builder = cranelift::settings::builder();
    flag_builder
        .set("use_colocated_libcalls", "false")
        .map_err(|e| format!("{e}"))?;
    flag_builder
        .set("is_pic", "false")
        .map_err(|e| format!("{e}"))?;
    // Cranelift defaults to opt_level="none" (completely unoptimized);
    // speed optimization is essential for competitive kernels.
    flag_builder
        .set("opt_level", "speed")
        .map_err(|e| format!("{e}"))?;
    flag_builder
        .set("enable_verifier", "false")
        .map_err(|e| format!("{e}"))?;
    let flags = cranelift::settings::Flags::new(flag_builder);
    let isa_builder = cranelift_native::builder().map_err(|msg| msg.to_string())?;
    let isa = isa_builder
        .finish(flags.clone())
        .map_err(|e| format!("{e}"))?;
    let mut builder = JITBuilder::with_isa(isa, default_libcall_names());
    reg_fn1(&mut builder, "exp", exp);
    reg_fn1(&mut builder, "log", log);
    reg_fn1(&mut builder, "log10", log10);
    reg_fn1(&mut builder, "sin", sin);
    reg_fn1(&mut builder, "cos", cos);
    reg_fn1(&mut builder, "tan", tan);
    reg_fn1(&mut builder, "sinh", sinh);
    reg_fn1(&mut builder, "cosh", cosh);
    reg_fn1(&mut builder, "tanh", tanh);
    reg_fn1(&mut builder, "asin", asin);
    reg_fn1(&mut builder, "acos", acos);
    reg_fn1(&mut builder, "atan", atan);
    reg_fn1(&mut builder, "log1p", log1p_c);
    reg_fn1(&mut builder, "expm1", expm1_c);
    reg_fn2(&mut builder, "pow", pow);
    {
        let f: unsafe extern "C" fn(*mut RandState, i64) -> f64 = brian_rand_draw;
        builder.symbol("brian_rand_draw", f as usize as *const u8);
    }
    Ok(JITModule::new(builder))
}

/// Minimum domain length for parallel JIT execution. Below this the
/// work per operation does not amortise dispatch latency.
const PAR_MIN: usize = 16384;

/// Parallel JIT execution is opt-in (env `BRIAN_RUST_PARALLEL=1`) until
/// single-core performance and synapses are in shape; see DECISIONS.md.
fn parallel_enabled() -> bool {
    // Read per call (cheap relative to an execute) so tests and users
    // can toggle it without restarting the process.
    std::env::var_os("BRIAN_RUST_PARALLEL").is_some()
}

fn vec2_enabled() -> bool {
    std::env::var_os("BRIAN_RUST_NO_VEC2").is_none()
}

/// AVX2/AVX-512 IR emitter (Bet A). Kill switch: BRIAN_RUST_NO_AVX=1.
fn avx_enabled() -> bool {
    std::env::var_os("BRIAN_RUST_NO_AVX").is_none()
}

/// Direct spike emission in the fused AVX kernel. Kill switch:
/// BRIAN_RUST_NO_DIRECT=1 (falls back to _cond + compaction).
fn direct_disabled() -> bool {
    std::env::var_os("BRIAN_RUST_NO_DIRECT").is_some()
}

/// Opt-in fast-math mode (BRIAN_RUST_FASTMATH=1): polynomial
/// vector `exp` (~1 ulp, not bit-identical to libm) and
/// constant-exponent `Pow` in the AVX path. Off by default;
/// strict mode calls libm scalar exp/pow and stays bit-identical
/// to strict Cython.
fn fastmath_enabled() -> bool {
    std::env::var_os("BRIAN_RUST_FASTMATH").is_some()
}

/// Opt-in FMA contraction for the IR path (BRIAN_RUST_FMA=1). Fusing
/// mul+add changes rounding vs strict-IEEE Cython (-ffp-contract=off),
/// so it is off by default; results stay deterministic and match
/// default (-ffast-math) Cython much more closely. IR path only.
fn fma_enabled() -> bool {
    std::env::var_os("BRIAN_RUST_FMA").is_some()
}

fn cached_parallelism() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
    })
}

#[allow(clippy::too_many_arguments)]
fn call_jit_addr(
    func_addr: usize,
    rand_state: i64,
    len: i64,
    pos_offset: i64,
    slot_ptrs: &[i64],
    ftemps: &mut [f64],
    itemps: &mut [i64],
    domain_ptr: i64,
    mat_ptrs: &[i64],
) {
    let f: unsafe extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64) =
        unsafe { std::mem::transmute(func_addr) };
    unsafe {
        f(
            len,
            slot_ptrs.as_ptr() as i64,
            ftemps.as_mut_ptr() as i64,
            itemps.as_mut_ptr() as i64,
            domain_ptr,
            rand_state,
            mat_ptrs.as_ptr() as i64,
            pos_offset,
        )
    }
}

/// Whether the vector program may run concurrently over disjoint domain
/// chunks: no random draws (order-sensitive), no scalar-array stores
/// (cross-element races), and no stores through index arrays (positions
/// may alias). Temp-slot stores and materialized-temp writes are
/// per-position and safe; every other slot access is read-only or
/// position-disjoint for range domains.
/// Whether the program draws randomness (funcs 20 = rand, 21 = randn).
fn prog_has_rand(prog: &[Instr]) -> bool {
    prog.iter().any(|i| matches!(i, Instr::Call { func, .. } if *func == 20 || *func == 21))
}

fn prog_parallel_ok(prog: &[Instr], slots: &[Slot]) -> bool {
    for instr in prog {
        match instr {
            Instr::Call { func, .. } if *func == 20 || *func == 21 => return false,
            Instr::Store { slot, .. } | Instr::StoreOp { slot, .. } => match &slots[*slot] {
                Slot::ScalarArray { .. } => return false,
                Slot::Array { index_slot, .. } if *index_slot >= 0 => return false,
                _ => {}
            },
            _ => {}
        }
    }
    true
}

/// A spin-then-park thread pool for parallel JIT execution. Workers
/// busy-wait briefly between timesteps (so back-to-back dispatches have
/// near-zero wake latency) and park during longer Python phases. The
/// pool is created lazily on first parallel dispatch and lives for the
/// process lifetime; there is no shutdown path (workers are detached).
/// Per-range private event buffers for parallel direct emission.
#[derive(Clone)]
struct DirectPatch {
    ev_idx: usize,
    count_idx: usize,
    buffers: std::sync::Arc<Vec<usize>>, // per-range ev base ptrs
    counts: std::sync::Arc<Vec<std::sync::atomic::AtomicI64>>,
}

impl DirectPatch {
    fn patched(&self, mat_ptrs: &[i64], slot: usize) -> Vec<i64> {
        let mut m = mat_ptrs.to_vec();
        m[self.ev_idx] = self.buffers[slot] as i64;
        m[self.count_idx] = &self.counts[slot] as *const std::sync::atomic::AtomicI64 as i64;
        m
    }
}

#[derive(Clone)]
enum ParJobKind {
    /// Run a JIT kernel over each range chunk (range or index domains;
    /// `domain_ptr` is the index-array base, 0 for range domains).
    Kernel {
        func_addr: usize,
        rand_state: i64,
        slot_ptrs: std::sync::Arc<Vec<i64>>,
        mat_ptrs: std::sync::Arc<Vec<i64>>,
        seed_f: std::sync::Arc<Vec<f64>>,
        seed_i: std::sync::Arc<Vec<i64>>,
        domain_ptr: i64,
        // Direct-emission patch: per-range private event buffers +
        // count cells substituted into mat_ptrs[ev_idx/count_idx]
        // by each worker (dispatcher merges in range order).
        direct_patch: Option<DirectPatch>,
    },
    /// Threshold compaction scan over each range chunk: collects the
    /// spiking positions (inline nr/lastspike side effects, exactly as
    /// the serial pass does) into per-chunk result slots the dispatcher
    /// merges in chunk order (bit-identical to the serial scan).
    Compact {
        cond_ptr: usize,
        cond_dtype: DType,
        nr: Option<(usize, DType)>,
        lastspike: Option<usize>,
        t: f64,
        results: std::sync::Arc<Vec<std::sync::Mutex<Vec<i32>>>>,
    },
}

struct ParJob {
    kind: ParJobKind,
    ranges: Vec<(i64, i64)>, // per worker; caller takes ranges[workers]
}

/// One chunk of the parallel compaction scan; shared by pool workers
/// and the dispatching thread so both paths are identical.
#[allow(clippy::too_many_arguments)]
fn compact_chunk(
    cond_ptr: usize,
    cond_dtype: DType,
    nr: Option<(usize, DType)>,
    lastspike: Option<usize>,
    t: f64,
    start: i64,
    len: i64,
    results: &[std::sync::Mutex<Vec<i32>>],
    slot: usize,
) {
    let mut local: Vec<i32> = Vec::new();
    for i in start..start + len {
        let idx = i as usize;
        if read_value(cond_ptr as *mut u8, cond_dtype, idx).to_bool() {
            if let (Some((nr_ptr, nr_dtype)), Some(lsp)) = (nr, lastspike) {
                write_value(nr_ptr as *mut u8, nr_dtype, idx, Value::B(false));
                unsafe {
                    *(lsp as *mut f64).add(idx) = t;
                }
            }
            local.push(i as i32);
        }
    }
    if let Some(cell) = results.get(slot) {
        *cell.lock().unwrap() = local;
    }
}

struct Pool {
    gen: std::sync::atomic::AtomicU64,
    done: std::sync::atomic::AtomicUsize,
    error: std::sync::atomic::AtomicBool,
    // Written by the dispatching thread before the Release bump of
    // `gen`, read by workers after an Acquire load observes the new
    // generation; overwritten only after every worker reported done.
    // This lock-free publication avoids a mutex collision chain when
    // all workers wake simultaneously.
    job: std::cell::UnsafeCell<Option<ParJob>>,
    handles: std::sync::Mutex<Vec<std::thread::Thread>>,
    workers: usize,
}

// SAFETY: `job` is only written by the dispatching thread under the
// release/acquire protocol on `gen` described above.
unsafe impl Sync for Pool {}

/// Physical core count (SMT siblings share AVX units; oversubscribing
/// them with chunk workers actively hurts). Reads sysfs topology on
/// Linux, falling back to logical CPUs / 2.
fn physical_cores() -> usize {
    #[cfg(target_os = "linux")]
    {
        use std::collections::HashSet;
        let mut cores: HashSet<(String, String)> = HashSet::new();
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if !name.starts_with("cpu") || !name[3..].chars().all(|c| c.is_ascii_digit()) {
                    continue;
                }
                let base = entry.path();
                let pkg = std::fs::read_to_string(base.join("topology/physical_package_id"))
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                let core = std::fs::read_to_string(base.join("topology/core_id"))
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                if !core.is_empty() {
                    cores.insert((pkg, core));
                }
            }
        }
        if cores.len() >= 2 {
            return cores.len();
        }
    }
    (cached_parallelism() / 2).max(1)
}

fn par_pool() -> &'static std::sync::Arc<Pool> {
    static POOL: std::sync::OnceLock<std::sync::Arc<Pool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        // Workers = physical cores - 1 (the dispatching thread also
        // runs a chunk). BRIAN_RUST_WORKERS overrides for tuning.
        let nworkers = std::env::var("BRIAN_RUST_WORKERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| physical_cores().saturating_sub(1).max(1));
        let pool = std::sync::Arc::new(Pool {
            gen: std::sync::atomic::AtomicU64::new(0),
            done: std::sync::atomic::AtomicUsize::new(0),
            error: std::sync::atomic::AtomicBool::new(false),
            job: std::cell::UnsafeCell::new(None),
            handles: std::sync::Mutex::new(Vec::new()),
            workers: nworkers,
        });
        for idx in 0..nworkers {
            let p = pool.clone();
            let h = std::thread::spawn(move || pool_worker(p, idx));
            pool.handles.lock().unwrap().push(h.thread().clone());
        }
        pool
    })
}

fn pool_worker(pool: std::sync::Arc<Pool>, idx: usize) {
    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
    let mut seen = 0u64;
    loop {
        let g = pool.gen.load(Acquire);
        if g != seen {
            seen = g;
            // SAFETY: the dispatching thread wrote the job before the
            // Release bump of `gen` that we just observed with Acquire,
            // and it does not overwrite it until we report done.
            let job = unsafe {
                (*pool.job.get())
                    .as_ref()
                    .map(|j| (j.kind.clone(), j.ranges.get(idx).copied()))
            };
            if let Some((kind, range)) = job {
                if let Some((start, len)) = range {
                    // A panicking worker must still acknowledge the
                    // generation, or the dispatcher would wait forever.
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        match &kind {
                            ParJobKind::Kernel {
                                func_addr,
                                rand_state,
                                slot_ptrs,
                                mat_ptrs,
                                seed_f,
                                seed_i,
                                domain_ptr,
                                direct_patch,
                            } => {
                                let mut ft = (**seed_f).clone();
                                let mut it = (**seed_i).clone();
                                let patched;
                                let mp: &[i64] = match direct_patch {
                                    Some(p) => {
                                        patched = p.patched(mat_ptrs, idx);
                                        &patched
                                    }
                                    None => mat_ptrs,
                                };
                                call_jit_addr(
                                    *func_addr,
                                    *rand_state,
                                    len,
                                    start,
                                    slot_ptrs,
                                    &mut ft,
                                    &mut it,
                                    *domain_ptr,
                                    mp,
                                );
                            }
                            ParJobKind::Compact {
                                cond_ptr,
                                cond_dtype,
                                nr,
                                lastspike,
                                t,
                                results,
                            } => {
                                compact_chunk(
                                    *cond_ptr,
                                    *cond_dtype,
                                    *nr,
                                    *lastspike,
                                    *t,
                                    start,
                                    len,
                                    results,
                                    idx,
                                );
                            }
                        }
                    }));
                    if result.is_err() {
                        pool.error.store(true, Release);
                    }
                }
            }
            // Every worker acknowledges every generation after reading
            // the job fields, so the dispatcher never overwrites the
            // job while a worker could still be reading it.
            pool.done.fetch_add(1, Release);
            continue;
        }
        // Idle: spin ~1ms (covers inter-dispatch gaps such as serial
        // compaction between SU and threshold dispatches, which
        // otherwise park/unpark all workers 400+ times per segment),
        // then park.
        for _ in 0..200_000 {
            std::hint::spin_loop();
            if pool.gen.load(Relaxed) != seen {
                break;
            }
        }
        if pool.gen.load(Acquire) == seen {
            std::thread::park();
        }
    }
}

impl Program {
    /// Run the IR vector kernel (`func_addr`) over disjoint chunks in
    /// parallel, each with its own temp buffers seeded from the scalar
    /// program's outcome. Caller guarantees the program is
    /// chunk-parallel-safe (`vector_parallel_ok` for range domains;
    /// the resetter gate for index domains); `domain_ptr` is the
    /// index-array base for index domains, 0 for range domains.
    fn run_jit_parallel(
        &self,
        func_addr: usize,
        n: i64,
        slot_ptrs: &[i64],
        seed_f: &[f64],
        seed_i: &[i64],
        mat_ptrs: &[i64],
        align: i64,
        domain_ptr: i64,
        // Direct emission: Some(mat_base) where mat_ptrs[mat_base]
        // is the real eventspace and [mat_base+1] its count slot;
        // each range gets a private buffer + count cell, merged
        // here in range order. Returns the total spike count.
        // None: returns -1.
        direct_base: Option<usize>,
        ev_es: usize,
    ) -> PyResult<i64> {
        use std::sync::atomic::Ordering::{Acquire, Release};
        let pool = par_pool();
        let nworkers = pool.workers as i64;
        let parts = nworkers + 1;
        let mut chunk = (n + parts - 1) / parts;
        if align > 1 {
            // Lane-aligned chunk boundaries (AVX kernels require
            // per-chunk lengths that are multiples of the lane count).
            chunk = ((chunk + align - 1) / align) * align;
        }
        let mut ranges: Vec<(i64, i64)> = Vec::new();
        let mut start = 0i64;
        while start < n {
            let len = chunk.min(n - start);
            ranges.push((start, len));
            start += len;
        }
        let active_workers = pool.workers;
        let main_range = ranges.get(pool.workers).copied();
        // Direct emission: private per-range buffers (capacity =
        // range length; only the first count*es bytes are written
        // by the kernel and read back here, so uninitialized tail
        // bytes are never observed) + zeroed count cells.
        let mut direct_storage: Vec<Vec<u8>> = Vec::new();
        let direct_patch: Option<DirectPatch> = direct_base.map(|base| {
            let mut ptrs: Vec<usize> = Vec::with_capacity(ranges.len());
            for &(_s, len) in ranges.iter() {
                let cap = (len as usize) * ev_es;
                let mut buf: Vec<u8> = Vec::with_capacity(cap);
                // SAFETY: capacity cap bytes allocated; kernel
                // writes at most cap bytes (count <= range length),
                // dispatcher reads only count*es bytes.
                unsafe {
                    buf.set_len(cap);
                }
                ptrs.push(buf.as_mut_ptr() as usize);
                direct_storage.push(buf);
            }
            DirectPatch {
                ev_idx: base,
                count_idx: base + 1,
                buffers: std::sync::Arc::new(ptrs),
                counts: std::sync::Arc::new(
                    ranges
                        .iter()
                        .map(|_| std::sync::atomic::AtomicI64::new(0))
                        .collect(),
                ),
            }
        });
        {
            // SAFETY: previous generation's workers have all reported
            // done (observed below on the previous dispatch), and the
            // Release bump of `gen` after this write publishes it.
            let inner = unsafe { &mut *pool.job.get() };
            *inner = Some(ParJob {
                kind: ParJobKind::Kernel {
                    func_addr,
                    rand_state: &self.rand as *const RandState as i64,
                    slot_ptrs: std::sync::Arc::new(slot_ptrs.to_vec()),
                    mat_ptrs: std::sync::Arc::new(mat_ptrs.to_vec()),
                    seed_f: std::sync::Arc::new(seed_f.to_vec()),
                    seed_i: std::sync::Arc::new(seed_i.to_vec()),
                    domain_ptr,
                    direct_patch: direct_patch.clone(),
                },
                ranges,
            });
        }
        pool.done.store(0, Release);
        pool.gen.fetch_add(1, Release);
        for h in pool.handles.lock().unwrap().iter() {
            h.unpark();
        }
        if let Some((start, len)) = main_range {
            let mut ft = seed_f.to_vec();
            let mut it = seed_i.to_vec();
            let patched;
            let mp: &[i64] = match &direct_patch {
                Some(p) => {
                    patched = p.patched(mat_ptrs, pool.workers);
                    &patched
                }
                None => mat_ptrs,
            };
            call_jit_addr(
                func_addr,
                &self.rand as *const RandState as i64,
                len,
                start,
                slot_ptrs,
                &mut ft,
                &mut it,
                domain_ptr,
                mp,
            );
        }
        let mut spins = 0u32;
        while pool.done.load(Acquire) < active_workers {
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins % 100000 == 0 {
                std::thread::yield_now();
            }
        }
        if pool.error.swap(false, Release) {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "worker thread panicked during parallel JIT execution",
            ));
        }
        // Direct-emission merge in range order (bit-identical to
        // the serial direct kernel): prefix-copy each private
        // buffer into the real eventspace at mat_ptrs[ev_idx].
        if let (Some(patch), Some(base)) = (&direct_patch, direct_base) {
            let ev = mat_ptrs[base] as *mut u8;
            let mut offset: usize = 0;
            for (i, buf) in direct_storage.iter().enumerate() {
                let cnt = patch.counts[i].load(std::sync::atomic::Ordering::Relaxed) as usize;
                if cnt > 0 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            buf.as_ptr(),
                            ev.add(offset * ev_es),
                            cnt * ev_es,
                        );
                    }
                    offset += cnt;
                }
            }
            return Ok(offset as i64);
        }
        Ok(-1)
    }

    /// Parallel threshold compaction: chunked scan via the pool,
    /// merged in chunk order, so the eventspace contents (and the
    /// trailing count) are bit-identical to the serial `compact` pass.
    fn run_compact_parallel(&self, c: &CompactInfo) -> PyResult<()> {
        use std::sync::atomic::Ordering::{Acquire, Release};
        let pool = par_pool();
        let nworkers = pool.workers as i64;
        let n = c.cond_len as i64;
        let parts = nworkers + 1;
        let chunk = (n + parts - 1) / parts;
        let mut ranges: Vec<(i64, i64)> = Vec::new();
        let mut start = 0i64;
        while start < n {
            let len = chunk.min(n - start);
            ranges.push((start, len));
            start += len;
        }
        let results: std::sync::Arc<Vec<std::sync::Mutex<Vec<i32>>>> =
            std::sync::Arc::new((0..ranges.len()).map(|_| std::sync::Mutex::new(Vec::new())).collect());
        let active_workers = pool.workers;
        let main_range = ranges.get(pool.workers).copied();
        {
            let inner = unsafe { &mut *pool.job.get() };
            *inner = Some(ParJob {
                kind: ParJobKind::Compact {
                    cond_ptr: c.cond_ptr as usize,
                    cond_dtype: c.cond_dtype,
                    nr: c.not_refr.map(|(p, d)| (p as usize, d)),
                    lastspike: c.lastspike.map(|p| p as usize),
                    t: c.t,
                    results: results.clone(),
                },
                ranges,
            });
        }
        pool.done.store(0, Release);
        pool.gen.fetch_add(1, Release);
        for h in pool.handles.lock().unwrap().iter() {
            h.unpark();
        }
        if let Some((start, len)) = main_range {
            compact_chunk(
                c.cond_ptr as usize,
                c.cond_dtype,
                c.not_refr.map(|(p, d)| (p as usize, d)),
                c.lastspike.map(|p| p as usize),
                c.t,
                start,
                len,
                &results,
                pool.workers,
            );
        }
        let mut spins = 0u32;
        while pool.done.load(Acquire) < active_workers {
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins % 100000 == 0 {
                std::thread::yield_now();
            }
        }
        if pool.error.swap(false, Release) {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "worker thread panicked during parallel compaction",
            ));
        }
        // Deterministic merge in chunk order.
        let mut offset = 0usize;
        for cell in results.iter() {
            let v = cell.lock().unwrap();
            for &idx in v.iter() {
                write_value(c.ev_ptr, c.ev_dtype, offset, Value::I(idx as i64));
                offset += 1;
            }
        }
        write_value(c.ev_ptr, c.ev_dtype, c.ev_len - 1, Value::I(offset as i64));
        Ok(())
    }

    // Sync VM temp values into the vec2 (16-byte stride) buffers,
    // broadcasting scalar-phase temps into both lanes.
    fn sync_state_to_buffers_vec2(
        &self,
        state: &ExecState,
        ftemps: &mut [f64],
        itemps: &mut [i64],
    ) {
        self.sync_state_to_buffers_lanes(state, ftemps, itemps, 2);
    }

    fn sync_state_to_buffers_lanes(
        &self,
        state: &ExecState,
        ftemps: &mut [f64],
        itemps: &mut [i64],
        lanes: usize,
    ) {
        for slot in 0..self.slots.len() {
            if state.cur_kind[slot] == 3 {
                match state.temps[slot] {
                    Value::F(x) => {
                        for l in 0..lanes {
                            ftemps[slot * lanes + l] = x;
                        }
                    }
                    Value::I(x) => {
                        for l in 0..lanes {
                            itemps[slot * lanes + l] = x;
                        }
                    }
                    Value::B(b) => {
                        let v = if b { 1 } else { 0 };
                        for l in 0..lanes {
                            itemps[slot * lanes + l] = v;
                        }
                    }
                }
            }
        }
    }

    fn sync_state_to_buffers(&self, state: &ExecState, ftemps: &mut [f64], itemps: &mut [i64]) {
        for slot in 0..self.slots.len() {
            if state.cur_kind[slot] == 3 {
                match state.temps[slot] {
                    Value::F(x) => ftemps[slot] = x,
                    Value::I(x) => itemps[slot] = x,
                    Value::B(b) => itemps[slot] = if b { 1 } else { 0 },
                }
            }
        }
    }

    fn sync_buffers_to_state(&self, ftemps: &[f64], itemps: &[i64], state: &mut ExecState) {
        for slot in 0..self.slots.len() {
            if state.cur_kind[slot] == 3 {
                match self.temp_types.get(slot).copied().flatten() {
                    Some(Ty::F) => state.temps[slot] = Value::F(ftemps[slot]),
                    Some(Ty::I) => state.temps[slot] = Value::I(itemps[slot]),
                    Some(Ty::B) => state.temps[slot] = Value::B(itemps[slot] != 0),
                    None => {}
                }
            }
        }
    }
}

#[pymodule]
fn _rustrt(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compile_program, m)?)?;
    m.add_class::<Program>()?;
    m.add_class::<SpanSession>()?;
    Ok(())
}
