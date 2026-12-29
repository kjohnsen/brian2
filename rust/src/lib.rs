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

use numpy::{PyArray, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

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
    ScalarArray { ptr: *mut u8, dtype: DType },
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
            (Value::I(x), Value::I(y)) => Value::I(x.wrapping_rem(y)),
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
}

#[pyclass(unsendable)]
struct Program {
    scalar_prog: Vec<Instr>,
    vector_prog: Vec<Instr>,
    // Columnar (whole-array) translation of the vector program, if the
    // program is eligible; otherwise execution uses the scalar vector_prog.
    columnar_prog: Option<Vec<Instr>>,
    slots: Vec<Slot>,
    rand: RandState,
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
                if kind == "scalar_array" {
                    Slot::ScalarArray { ptr, dtype }
                } else {
                    Slot::Array {
                        ptr,
                        dtype,
                        dynamic: t.get_item(3)?.extract()?,
                        index_slot: t.get_item(4)?.extract()?,
                        py_obj: arr.unbind(),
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

#[pyfunction]
fn compile_program(
    scalar_prog: &Bound<'_, PyAny>,
    vector_prog: &Bound<'_, PyAny>,
    columnar_prog: Option<&Bound<'_, PyAny>>,
    slots: &Bound<'_, PyAny>,
    rand_buffer: &Bound<'_, PyAny>,
    rand_buffer_index: &Bound<'_, PyAny>,
    randn_buffer: &Bound<'_, PyAny>,
    randn_buffer_index: &Bound<'_, PyAny>,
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
    Ok(Program {
        scalar_prog: decode_instrs(scalar_prog)?,
        vector_prog: decode_instrs(vector_prog)?,
        columnar_prog: match columnar_prog {
            Some(p) => Some(decode_instrs(p)?),
            None => None,
        },
        slots: decode_slots(slots)?,
        rand: RandState {
            rand_ptr: rand_ptr as *mut f64,
            rand_idx: rand_idx as *mut i32,
            randn_ptr: randn_ptr as *mut f64,
            randn_idx: randn_idx as *mut i32,
            size,
        },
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

    fn draw(&self, py: Python<'_>, rand: bool) -> PyResult<f64> {
        let (ptr, idx_ptr) = if rand {
            (self.rand.rand_ptr, self.rand.rand_idx)
        } else {
            (self.rand.randn_ptr, self.rand.randn_idx)
        };
        unsafe {
            let mut idx = *idx_ptr as usize;
            if idx == 0 {
                self.refill(py, rand)?;
            }
            let val = *ptr.add(idx);
            idx += 1;
            if idx == self.rand.size {
                idx = 0;
            }
            *idx_ptr = idx as i32;
            Ok(val)
        }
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
            17 => Value::I(f(0).ceil() as i64),
            18 => Value::I(f(0).floor() as i64),
            19 => {
                let (t, dt) = (args[0].to_f64(), args[1].to_f64());
                Value::I(((t + 1e-3 * dt) / dt) as i64)
            }
            20 => Value::F(self.draw(py, true)?),
            21 => Value::F(self.draw(py, false)?),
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
                    let v = self.call_timedarray(slot, &[a0, a1][..argc]);
                    state.sp -= argc;
                    state.push(v);
                }
                Instr::Band
                | Instr::Bor
                | Instr::Select
                | Instr::BinOpSlotL { .. }
                | Instr::BinOpSlotR { .. }
                | Instr::CmpSlotL { .. }
                | Instr::CmpSlotR { .. }
                | Instr::NegSlot { .. }
                | Instr::NotSlot { .. }
                | Instr::Call1Slot { .. } => {
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(
                        "columnar instruction in scalar program",
                    ))
                }
            }
            pc += 1;
        }
        Ok(())
    }

    fn call_timedarray(&self, slot_id: usize, args: &[Value]) -> Value {
        let (ptr, rows, cols, epsilon, k) = match &self.slots[slot_id] {
            Slot::TimedArray {
                ptr,
                rows,
                cols,
                epsilon,
                k,
            } => (*ptr, *rows, *cols, *epsilon, *k),
            _ => return Value::F(f64::NAN),
        };
        let i = if cols == 0 { None } else { Some(args[1].to_i64()) };
        Value::F(ta_lookup(ptr, rows, cols, epsilon, k, args[0].to_f64(), i))
    }
}

/// A whole-array column in columnar execution. `Const` is a broadcast scalar.
#[derive(Clone)]
enum Col {
    F(Vec<f64>),
    I(Vec<i64>),
    B(Vec<u8>),
    Const(Value),
}

fn col_value(col: &Col, i: usize) -> Value {
    match col {
        Col::F(v) => Value::F(v[i]),
        Col::I(v) => Value::I(v[i]),
        Col::B(v) => Value::B(v[i] != 0),
        Col::Const(v) => *v,
    }
}

fn col_f64(col: &Col, i: usize) -> f64 {
    match col {
        Col::F(v) => v[i],
        Col::I(v) => v[i] as f64,
        Col::B(v) => (v[i] != 0) as u8 as f64,
        Col::Const(v) => v.to_f64(),
    }
}

fn col_i64(col: &Col, i: usize) -> i64 {
    match col {
        Col::F(v) => v[i] as i64,
        Col::I(v) => v[i],
        Col::B(v) => (v[i] != 0) as i64,
        Col::Const(v) => v.to_i64(),
    }
}

fn col_bool(col: &Col, i: usize) -> bool {
    match col {
        Col::F(v) => v[i] != 0.0,
        Col::I(v) => v[i] != 0,
        Col::B(v) => v[i] != 0,
        Col::Const(v) => v.to_bool(),
    }
}

fn is_int_kind(col: &Col) -> bool {
    matches!(col, Col::I(_) | Col::Const(Value::I(_)))
}

fn is_float_kind(col: &Col) -> bool {
    matches!(col, Col::F(_) | Col::Const(Value::F(_)))
}

struct ColState {
    temps: Vec<Col>,
    stack: Vec<Col>,
    free_f: Vec<Vec<f64>>,
    free_i: Vec<Vec<i64>>,
    free_b: Vec<Vec<u8>>,
    domain_len: usize,
}

impl ColState {
    fn take_f(&mut self) -> Vec<f64> {
        match self.free_f.pop() {
            Some(mut v) => {
                v.resize(self.domain_len, 0.0);
                v
            }
            None => vec![0.0; self.domain_len],
        }
    }
    fn take_i(&mut self) -> Vec<i64> {
        match self.free_i.pop() {
            Some(mut v) => {
                v.resize(self.domain_len, 0);
                v
            }
            None => vec![0; self.domain_len],
        }
    }
    fn take_b(&mut self) -> Vec<u8> {
        match self.free_b.pop() {
            Some(mut v) => {
                v.resize(self.domain_len, 0);
                v
            }
            None => vec![0; self.domain_len],
        }
    }
    fn recycle(&mut self, col: Col) {
        match col {
            Col::F(v) => self.free_f.push(v),
            Col::I(v) => self.free_i.push(v),
            Col::B(v) => self.free_b.push(v),
            Col::Const(_) => {}
        }
    }
    fn push(&mut self, col: Col) {
        self.stack.push(col);
    }
    fn pop(&mut self) -> Col {
        self.stack.pop().expect("columnar stack underflow")
    }
}

impl Program {
    fn load_col(
        &self,
        slot_id: usize,
        state: &ExecState,
        cs: &mut ColState,
    ) -> PyResult<Col> {
        let len = cs.domain_len;
        match state.cur_kind[slot_id] {
            0 => Ok(Col::Const(state.const_vals[slot_id])),
            1 => Ok(Col::Const(read_value(
                state.cur_ptrs[slot_id],
                state.cur_dtype[slot_id],
                0,
            ))),
            3 => Ok(cs.temps[slot_id].clone()),
            2 => {
                let ptr = state.cur_ptrs[slot_id];
                let dtype = state.cur_dtype[slot_id];
                let contiguous = state.domain_is_range && state.cur_index[slot_id] < 0;
                Ok(match dtype {
                    DType::F64 => {
                        let mut out = cs.take_f();
                        if contiguous {
                            let src = unsafe { std::slice::from_raw_parts(ptr as *const f64, len) };
                            out.copy_from_slice(src);
                        } else {
                            for pos in 0..len {
                                out[pos] = unsafe {
                                    *(ptr as *const f64).add(self.eff_at(slot_id, state, pos))
                                };
                            }
                        }
                        Col::F(out)
                    }
                    DType::F32 => {
                        let mut out = cs.take_f();
                        for pos in 0..len {
                            let idx = if contiguous {
                                pos
                            } else {
                                self.eff_at(slot_id, state, pos)
                            };
                            out[pos] = unsafe { *(ptr as *const f32).add(idx) as f64 };
                        }
                        Col::F(out)
                    }
                    DType::Bool => {
                        let mut out = cs.take_b();
                        if contiguous {
                            let src = unsafe { std::slice::from_raw_parts(ptr, len) };
                            out.copy_from_slice(src);
                        } else {
                            for pos in 0..len {
                                out[pos] = unsafe {
                                    *ptr.add(self.eff_at(slot_id, state, pos))
                                };
                            }
                        }
                        Col::B(out)
                    }
                    _ => {
                        let mut out = cs.take_i();
                        for pos in 0..len {
                            let idx = if contiguous {
                                pos
                            } else {
                                self.eff_at(slot_id, state, pos)
                            };
                            out[pos] = read_value(ptr, dtype, idx).to_i64();
                        }
                        Col::I(out)
                    }
                })
            }
            _ => Err(pyo3::exceptions::PyRuntimeError::new_err(
                "cannot load column from this slot",
            )),
        }
    }

    fn store_col(
        &self,
        slot_id: usize,
        col: Col,
        cond: Option<usize>,
        state: &ExecState,
        cs: &mut ColState,
    ) -> PyResult<()> {
        let len = cs.domain_len;
        let cond_col = match cond {
            Some(cond_slot) => Some(self.load_col(cond_slot, state, cs)?),
            None => None,
        };
        match state.cur_kind[slot_id] {
            3 => {
                for (mslot, mptr, mdtype) in &state.materialize {
                    if *mslot == slot_id {
                        for pos in 0..len {
                            write_value(*mptr, *mdtype, pos, col_value(&col, pos));
                        }
                    }
                }
                cs.temps[slot_id] = col;
            }
            1 => {
                if len > 0 {
                    write_value(
                        state.cur_ptrs[slot_id],
                        state.cur_dtype[slot_id],
                        0,
                        col_value(&col, 0),
                    );
                }
                cs.recycle(col);
            }
            2 => {
                let ptr = state.cur_ptrs[slot_id];
                let dtype = state.cur_dtype[slot_id];
                let contiguous = state.domain_is_range && state.cur_index[slot_id] < 0;
                let cond_ok = |pos: usize| match &cond_col {
                    Some(c) => col_bool(c, pos),
                    None => true,
                };
                if cond_col.is_none() && contiguous {
                    match (&col, dtype) {
                        (Col::F(v), DType::F64) => {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(ptr as *mut f64, len)
                            };
                            dst.copy_from_slice(v);
                        }
                        (Col::I(v), DType::I64) => {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(ptr as *mut i64, len)
                            };
                            dst.copy_from_slice(v);
                        }
                        (Col::B(v), DType::Bool) => {
                            let dst = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
                            dst.copy_from_slice(v);
                        }
                        _ => {
                            for pos in 0..len {
                                write_value(ptr, dtype, pos, col_value(&col, pos));
                            }
                        }
                    }
                } else {
                    for pos in 0..len {
                        if cond_ok(pos) {
                            let idx = self.eff_at(slot_id, state, pos);
                            write_value(ptr, dtype, idx, col_value(&col, pos));
                        }
                    }
                }
                cs.recycle(col);
            }
            _ => cs.recycle(col),
        }
        Ok(())
    }

    fn fill_random(
        &self,
        py: Python<'_>,
        rand: bool,
        out: &mut [f64],
    ) -> PyResult<()> {
        let (ptr, idx_ptr) = if rand {
            (self.rand.rand_ptr, self.rand.rand_idx)
        } else {
            (self.rand.randn_ptr, self.rand.randn_idx)
        };
        let mut done = 0usize;
        while done < out.len() {
            unsafe {
                let mut idx = *idx_ptr as usize;
                if idx == 0 {
                    self.refill(py, rand)?;
                }
                let chunk = std::cmp::min(self.rand.size - idx, out.len() - done);
                std::ptr::copy_nonoverlapping(
                    ptr.add(idx),
                    out.as_mut_ptr().add(done),
                    chunk,
                );
                idx += chunk;
                if idx == self.rand.size {
                    idx = 0;
                }
                *idx_ptr = idx as i32;
                done += chunk;
            }
        }
        Ok(())
    }
}

// Kind-specialized column loops. Matching on operand kinds once, outside
// the loop, lets LLVM autovectorize the plain slice loops; the generic
// `col_value` fallback handles mixed-type combinations.
fn binop_f(op: Arith, a: &[f64], b: &[f64], out: &mut [f64]) {
    match op {
        Arith::Add => { for i in 0..out.len() { out[i] = a[i] + b[i]; } }
        Arith::Sub => { for i in 0..out.len() { out[i] = a[i] - b[i]; } }
        Arith::Mul => { for i in 0..out.len() { out[i] = a[i] * b[i]; } }
        Arith::Div => { for i in 0..out.len() { out[i] = a[i] / b[i]; } }
        Arith::Pow => { for i in 0..out.len() { out[i] = a[i].powf(b[i]); } }
        Arith::Mod => { for i in 0..out.len() { out[i] = a[i] - b[i] * (a[i] / b[i]).floor(); } }
    }
}

fn binop_f_const(op: Arith, a: &[f64], c: f64, out: &mut [f64], a_is_slice: bool) {
    match op {
        Arith::Add => { for i in 0..out.len() { out[i] = a[i] + c; } }
        Arith::Sub => {
            if a_is_slice { for i in 0..out.len() { out[i] = a[i] - c; } }
            else { for i in 0..out.len() { out[i] = c - a[i]; } }
        }
        Arith::Mul => { for i in 0..out.len() { out[i] = a[i] * c; } }
        Arith::Div => {
            if a_is_slice { for i in 0..out.len() { out[i] = a[i] / c; } }
            else { for i in 0..out.len() { out[i] = c / a[i]; } }
        }
        Arith::Pow => {
            if a_is_slice { for i in 0..out.len() { out[i] = a[i].powf(c); } }
            else { for i in 0..out.len() { out[i] = c.powf(a[i]); } }
        }
        Arith::Mod => {
            if a_is_slice { for i in 0..out.len() { let x = a[i]; out[i] = x - c * (x / c).floor(); } }
            else { for i in 0..out.len() { let x = a[i]; out[i] = c - x * (c / x).floor(); } }
        }
    }
}

fn binop_i(op: Arith, a: &[i64], b: &[i64], out: &mut [i64]) {
    match op {
        Arith::Add => { for i in 0..out.len() { out[i] = a[i].wrapping_add(b[i]); } }
        Arith::Sub => { for i in 0..out.len() { out[i] = a[i].wrapping_sub(b[i]); } }
        Arith::Mul => { for i in 0..out.len() { out[i] = a[i].wrapping_mul(b[i]); } }
        Arith::Mod => { for i in 0..out.len() { out[i] = a[i].wrapping_rem(b[i]); } }
        _ => unreachable!(),
    }
}

fn binop_i_const(op: Arith, a: &[i64], c: i64, out: &mut [i64], a_is_slice: bool) {
    match op {
        Arith::Add => { for i in 0..out.len() { out[i] = a[i].wrapping_add(c); } }
        Arith::Sub => {
            if a_is_slice { for i in 0..out.len() { out[i] = a[i].wrapping_sub(c); } }
            else { for i in 0..out.len() { out[i] = c.wrapping_sub(a[i]); } }
        }
        Arith::Mul => { for i in 0..out.len() { out[i] = a[i].wrapping_mul(c); } }
        Arith::Mod => {
            if a_is_slice { for i in 0..out.len() { out[i] = a[i].wrapping_rem(c); } }
            else { for i in 0..out.len() { out[i] = c.wrapping_rem(a[i]); } }
        }
        _ => unreachable!(),
    }
}

fn cmp_f(op: Cmp, a: &[f64], b: &[f64], out: &mut [u8]) {
    match op {
        Cmp::Lt => { for i in 0..out.len() { out[i] = (a[i] < b[i]) as u8; } }
        Cmp::Le => { for i in 0..out.len() { out[i] = (a[i] <= b[i]) as u8; } }
        Cmp::Gt => { for i in 0..out.len() { out[i] = (a[i] > b[i]) as u8; } }
        Cmp::Ge => { for i in 0..out.len() { out[i] = (a[i] >= b[i]) as u8; } }
        Cmp::Eq => { for i in 0..out.len() { out[i] = (a[i] == b[i]) as u8; } }
        Cmp::Ne => { for i in 0..out.len() { out[i] = (a[i] != b[i]) as u8; } }
    }
}

fn cmp_f_const(op: Cmp, a: &[f64], c: f64, out: &mut [u8], a_is_slice: bool) {
    macro_rules! m {
        ($f:expr) => {
            if a_is_slice {
                for i in 0..out.len() { out[i] = ($f(a[i], c)) as u8; }
            } else {
                for i in 0..out.len() { out[i] = ($f(c, a[i])) as u8; }
            }
        };
    }
    match op {
        Cmp::Lt => m!(|x: f64, y: f64| x < y),
        Cmp::Le => m!(|x: f64, y: f64| x <= y),
        Cmp::Gt => m!(|x: f64, y: f64| x > y),
        Cmp::Ge => m!(|x: f64, y: f64| x >= y),
        Cmp::Eq => m!(|x: f64, y: f64| x == y),
        Cmp::Ne => m!(|x: f64, y: f64| x != y),
    }
}

fn cmp_i(op: Cmp, a: &[i64], b: &[i64], out: &mut [u8]) {
    match op {
        Cmp::Lt => { for i in 0..out.len() { out[i] = (a[i] < b[i]) as u8; } }
        Cmp::Le => { for i in 0..out.len() { out[i] = (a[i] <= b[i]) as u8; } }
        Cmp::Gt => { for i in 0..out.len() { out[i] = (a[i] > b[i]) as u8; } }
        Cmp::Ge => { for i in 0..out.len() { out[i] = (a[i] >= b[i]) as u8; } }
        Cmp::Eq => { for i in 0..out.len() { out[i] = (a[i] == b[i]) as u8; } }
        Cmp::Ne => { for i in 0..out.len() { out[i] = (a[i] != b[i]) as u8; } }
    }
}

fn cmp_i_const(op: Cmp, a: &[i64], c: i64, out: &mut [u8], a_is_slice: bool) {
    macro_rules! m {
        ($f:expr) => {
            if a_is_slice {
                for i in 0..out.len() { out[i] = ($f(a[i], c)) as u8; }
            } else {
                for i in 0..out.len() { out[i] = ($f(c, a[i])) as u8; }
            }
        };
    }
    match op {
        Cmp::Lt => m!(|x: i64, y: i64| x < y),
        Cmp::Le => m!(|x: i64, y: i64| x <= y),
        Cmp::Gt => m!(|x: i64, y: i64| x > y),
        Cmp::Ge => m!(|x: i64, y: i64| x >= y),
        Cmp::Eq => m!(|x: i64, y: i64| x == y),
        Cmp::Ne => m!(|x: i64, y: i64| x != y),
    }
}

fn map_f<F: Fn(f64) -> f64>(v: &mut [f64], f: F) {
    for x in v.iter_mut() {
        *x = f(*x);
    }
}

impl Program {
    fn binop_cols(&self, op: Arith, a: Col, b: Col, cs: &mut ColState) -> Col {
        let len = cs.domain_len;
        // Mirrors the scalar VM's typing: integer result only for integer
        // arithmetic (Add/Sub/Mul/Pow/Mod on int-kind operands); Div and
        // anything involving floats is float.
        let int_result = op != Arith::Div && is_int_kind(&a) && is_int_kind(&b);
        // Constant folding (both operands broadcast scalars).
        if let (Col::Const(x), Col::Const(y)) = (&a, &b) {
            let v = arith(op, *x, *y);
            let result = if int_result {
                Col::Const(Value::I(v.to_i64()))
            } else {
                Col::Const(Value::F(v.to_f64()))
            };
            cs.recycle(a);
            cs.recycle(b);
            return result;
        }
        let result = if int_result {
            let mut out = cs.take_i();
            match (&a, &b) {
                (Col::I(x), Col::I(y)) if op != Arith::Pow => {
                    binop_i(op, x, y, &mut out)
                }
                (Col::I(x), Col::Const(Value::I(c))) if op != Arith::Pow => {
                    binop_i_const(op, x, *c, &mut out, true)
                }
                (Col::Const(Value::I(c)), Col::I(y)) if op != Arith::Pow => {
                    binop_i_const(op, y, *c, &mut out, false)
                }
                _ => {
                    for i in 0..len {
                        out[i] = arith(op, col_value(&a, i), col_value(&b, i)).to_i64();
                    }
                }
            }
            Col::I(out)
        } else {
            let mut out = cs.take_f();
            match (&a, &b) {
                (Col::F(x), Col::F(y)) => binop_f(op, x, y, &mut out),
                (Col::F(x), Col::Const(c)) => binop_f_const(op, x, c.to_f64(), &mut out, true),
                (Col::Const(c), Col::F(y)) => binop_f_const(op, y, c.to_f64(), &mut out, false),
                _ => {
                    for i in 0..len {
                        out[i] = arith(op, col_value(&a, i), col_value(&b, i)).to_f64();
                    }
                }
            }
            Col::F(out)
        };
        cs.recycle(a);
        cs.recycle(b);
        result
    }

    fn cmp_cols(&self, op: Cmp, a: Col, b: Col, cs: &mut ColState) -> Col {
        let len = cs.domain_len;
        let mut out = cs.take_b();
        if let (Col::Const(x), Col::Const(y)) = (&a, &b) {
            let v = compare(op, *x, *y).to_bool() as u8;
            for i in 0..len {
                out[i] = v;
            }
        } else if is_int_kind(&a) && is_int_kind(&b) {
            match (&a, &b) {
                (Col::I(x), Col::I(y)) => cmp_i(op, x, y, &mut out),
                (Col::I(x), Col::Const(Value::I(c))) => cmp_i_const(op, x, *c, &mut out, true),
                (Col::Const(Value::I(c)), Col::I(y)) => cmp_i_const(op, y, *c, &mut out, false),
                _ => {
                    for i in 0..len {
                        out[i] = compare(op, col_value(&a, i), col_value(&b, i))
                            .to_bool() as u8;
                    }
                }
            }
        } else {
            match (&a, &b) {
                (Col::F(x), Col::F(y)) => cmp_f(op, x, y, &mut out),
                (Col::F(x), Col::Const(c)) => cmp_f_const(op, x, c.to_f64(), &mut out, true),
                (Col::Const(c), Col::F(y)) => cmp_f_const(op, y, c.to_f64(), &mut out, false),
                _ => {
                    for i in 0..len {
                        out[i] = compare(op, col_value(&a, i), col_value(&b, i))
                            .to_bool() as u8;
                    }
                }
            }
        }
        cs.recycle(a);
        cs.recycle(b);
        Col::B(out)
    }

    fn call_cols(
        &self,
        py: Python<'_>,
        func: u8,
        args: Vec<Col>,
        cs: &mut ColState,
    ) -> PyResult<Col> {
        let len = cs.domain_len;
        match func {
            20 | 21 => {
                let mut out = cs.take_f();
                self.fill_random(py, func == 20, &mut out)?;
                Ok(Col::F(out))
            }
            0..=14 => {
                let arg = args.into_iter().next().unwrap();
                let result = match arg {
                    Col::F(mut v) => {
                        // Match on the function once, outside the loop, so
                        // the loop is a plain monomorphized map.
                        match func {
                            0 => map_f(&mut v, f64::exp),
                            1 => map_f(&mut v, f64::ln),
                            2 => map_f(&mut v, f64::log10),
                            3 => map_f(&mut v, f64::sqrt),
                            4 => map_f(&mut v, f64::sin),
                            5 => map_f(&mut v, f64::cos),
                            6 => map_f(&mut v, f64::tan),
                            7 => map_f(&mut v, f64::sinh),
                            8 => map_f(&mut v, f64::cosh),
                            9 => map_f(&mut v, f64::tanh),
                            10 => map_f(&mut v, f64::asin),
                            11 => map_f(&mut v, f64::acos),
                            12 => map_f(&mut v, f64::atan),
                            13 => map_f(&mut v, f64::abs),
                            _ => map_f(&mut v, |x| math1(14, x)),
                        }
                        Col::F(v)
                    }
                    Col::I(v) => {
                        let mut out = cs.take_f();
                        for (i, x) in v.iter().enumerate() {
                            out[i] = math1(func, *x as f64);
                        }
                        cs.recycle(Col::I(v));
                        Col::F(out)
                    }
                    Col::B(v) => {
                        let mut out = cs.take_f();
                        for (i, x) in v.iter().enumerate() {
                            out[i] = math1(func, (*x != 0) as u8 as f64);
                        }
                        cs.recycle(Col::B(v));
                        Col::F(out)
                    }
                    Col::Const(v) => Col::Const(Value::F(math1(func, v.to_f64()))),
                };
                Ok(result)
            }
            15 => {
                let (a, lo, hi) = (
                    args[0].clone(),
                    args[1].clone(),
                    args[2].clone(),
                );
                let mut out = cs.take_f();
                for i in 0..len {
                    let x = col_f64(&a, i);
                    let lo_i = col_f64(&lo, i);
                    let hi_i = col_f64(&hi, i);
                    out[i] = if x < lo_i {
                        lo_i
                    } else if x > hi_i {
                        hi_i
                    } else {
                        x
                    };
                }
                for arg in args {
                    cs.recycle(arg);
                }
                Ok(Col::F(out))
            }
            16 | 17 | 18 => {
                let arg = args.into_iter().next().unwrap();
                let result = match arg {
                    Col::F(v) => {
                        let mut out = cs.take_i();
                        for (i, x) in v.iter().enumerate() {
                            out[i] = match func {
                                16 => *x as i64,
                                17 => x.ceil() as i64,
                                _ => x.floor() as i64,
                            };
                        }
                        cs.recycle(Col::F(v));
                        Col::I(out)
                    }
                    Col::I(v) => Col::I(v),
                    Col::B(v) => {
                        let mut out = cs.take_i();
                        for (i, x) in v.iter().enumerate() {
                            out[i] = (*x != 0) as i64;
                        }
                        cs.recycle(Col::B(v));
                        Col::I(out)
                    }
                    Col::Const(v) => Col::Const(Value::I(match func {
                        16 => v.to_i64(),
                        17 => v.to_f64().ceil() as i64,
                        _ => v.to_f64().floor() as i64,
                    })),
                };
                Ok(result)
            }
            19 => {
                let (t, dt) = (args[0].clone(), args[1].clone());
                let mut out = cs.take_i();
                for i in 0..len {
                    let (tv, dtv) = (col_f64(&t, i), col_f64(&dt, i));
                    out[i] = ((tv + 1e-3 * dtv) / dtv) as i64;
                }
                for arg in args {
                    cs.recycle(arg);
                }
                Ok(Col::I(out))
            }
            _ => Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "unknown function id {func}"
            ))),
        }
    }

    fn neg_col(&self, col: Col, cs: &mut ColState) -> Col {
        match col {
            Col::F(mut v) => {
                for x in &mut v {
                    *x = -*x;
                }
                Col::F(v)
            }
            Col::I(mut v) => {
                for x in &mut v {
                    *x = x.wrapping_neg();
                }
                Col::I(v)
            }
            Col::B(v) => {
                let mut out = cs.take_i();
                for (i, x) in v.iter().enumerate() {
                    out[i] = -((*x != 0) as i64);
                }
                cs.recycle(Col::B(v));
                Col::I(out)
            }
            Col::Const(v) => Col::Const(match v {
                Value::I(x) => Value::I(x.wrapping_neg()),
                Value::F(x) => Value::F(-x),
                Value::B(b) => Value::I(-(b as i64)),
            }),
        }
    }

    fn not_col(&self, col: Col, cs: &mut ColState) -> Col {
        let len = cs.domain_len;
        let mut out = cs.take_b();
        for i in 0..len {
            out[i] = (!col_bool(&col, i)) as u8;
        }
        cs.recycle(col);
        Col::B(out)
    }

    fn contig_f64<'a>(&self, slot: usize, state: &'a ExecState) -> Option<&'a [f64]> {
        if state.cur_kind[slot] == 2
            && state.cur_dtype[slot] == DType::F64
            && state.domain_is_range
            && state.cur_index[slot] < 0
        {
            Some(unsafe {
                std::slice::from_raw_parts(
                    state.cur_ptrs[slot] as *const f64,
                    state.domain.len(),
                )
            })
        } else {
            None
        }
    }

    fn contig_i64<'a>(&self, slot: usize, state: &'a ExecState) -> Option<&'a [i64]> {
        if state.cur_kind[slot] == 2
            && state.cur_dtype[slot] == DType::I64
            && state.domain_is_range
            && state.cur_index[slot] < 0
        {
            Some(unsafe {
                std::slice::from_raw_parts(
                    state.cur_ptrs[slot] as *const i64,
                    state.domain.len(),
                )
            })
        } else {
            None
        }
    }

    fn binop_slot(
        &self,
        op: Arith,
        slot: usize,
        other: Col,
        cs: &mut ColState,
        state: &ExecState,
        slot_is_left: bool,
    ) -> PyResult<Col> {
        if let Some(src) = self.contig_f64(slot, state) {
            match &other {
                Col::F(y) => {
                    let mut out = cs.take_f();
                    if slot_is_left {
                        binop_f(op, src, y, &mut out)
                    } else {
                        binop_f(op, y, src, &mut out)
                    }
                    cs.recycle(other);
                    return Ok(Col::F(out));
                }
                Col::Const(c) => {
                    let mut out = cs.take_f();
                    binop_f_const(op, src, c.to_f64(), &mut out, slot_is_left);
                    cs.recycle(other);
                    return Ok(Col::F(out));
                }
                _ => {}
            }
        }
        if op != Arith::Div && op != Arith::Pow && is_int_kind(&other) {
            if let Some(src) = self.contig_i64(slot, state) {
                match &other {
                    Col::I(y) => {
                        let mut out = cs.take_i();
                        if slot_is_left {
                            binop_i(op, src, y, &mut out)
                        } else {
                            binop_i(op, y, src, &mut out)
                        }
                        cs.recycle(other);
                        return Ok(Col::I(out));
                    }
                    Col::Const(Value::I(c)) => {
                        let mut out = cs.take_i();
                        binop_i_const(op, src, *c, &mut out, slot_is_left);
                        cs.recycle(other);
                        return Ok(Col::I(out));
                    }
                    _ => {}
                }
            }
        }
        let loaded = self.load_col(slot, state, cs)?;
        Ok(if slot_is_left {
            self.binop_cols(op, loaded, other, cs)
        } else {
            self.binop_cols(op, other, loaded, cs)
        })
    }

    fn cmp_slot(
        &self,
        op: Cmp,
        slot: usize,
        other: Col,
        cs: &mut ColState,
        state: &ExecState,
        slot_is_left: bool,
    ) -> PyResult<Col> {
        if let Some(src) = self.contig_f64(slot, state) {
            match &other {
                Col::F(y) => {
                    let mut out = cs.take_b();
                    if slot_is_left {
                        cmp_f(op, src, y, &mut out)
                    } else {
                        cmp_f(op, y, src, &mut out)
                    }
                    cs.recycle(other);
                    return Ok(Col::B(out));
                }
                Col::Const(c) => {
                    let mut out = cs.take_b();
                    cmp_f_const(op, src, c.to_f64(), &mut out, slot_is_left);
                    cs.recycle(other);
                    return Ok(Col::B(out));
                }
                _ => {}
            }
        }
        if is_int_kind(&other) {
            if let Some(src) = self.contig_i64(slot, state) {
                match &other {
                    Col::I(y) => {
                        let mut out = cs.take_b();
                        if slot_is_left {
                            cmp_i(op, src, y, &mut out)
                        } else {
                            cmp_i(op, y, src, &mut out)
                        }
                        cs.recycle(other);
                        return Ok(Col::B(out));
                    }
                    Col::Const(Value::I(c)) => {
                        let mut out = cs.take_b();
                        cmp_i_const(op, src, *c, &mut out, slot_is_left);
                        cs.recycle(other);
                        return Ok(Col::B(out));
                    }
                    _ => {}
                }
            }
        }
        let loaded = self.load_col(slot, state, cs)?;
        Ok(if slot_is_left {
            self.cmp_cols(op, loaded, other, cs)
        } else {
            self.cmp_cols(op, other, loaded, cs)
        })
    }

    fn neg_slot(&self, slot: usize, state: &ExecState, cs: &mut ColState) -> PyResult<Col> {
        if let Some(src) = self.contig_f64(slot, state) {
            let mut out = cs.take_f();
            for i in 0..out.len() {
                out[i] = -src[i];
            }
            return Ok(Col::F(out));
        }
        if let Some(src) = self.contig_i64(slot, state) {
            let mut out = cs.take_i();
            for i in 0..out.len() {
                out[i] = src[i].wrapping_neg();
            }
            return Ok(Col::I(out));
        }
        let col = self.load_col(slot, state, cs)?;
        Ok(self.neg_col(col, cs))
    }

    fn not_slot(&self, slot: usize, state: &ExecState, cs: &mut ColState) -> PyResult<Col> {
        if let Some(src) = self.contig_f64(slot, state) {
            let mut out = cs.take_b();
            for i in 0..out.len() {
                out[i] = (src[i] == 0.0) as u8;
            }
            return Ok(Col::B(out));
        }
        if let Some(src) = self.contig_i64(slot, state) {
            let mut out = cs.take_b();
            for i in 0..out.len() {
                out[i] = (src[i] == 0) as u8;
            }
            return Ok(Col::B(out));
        }
        let col = self.load_col(slot, state, cs)?;
        Ok(self.not_col(col, cs))
    }

    fn call1_slot(
        &self,
        py: Python<'_>,
        func: u8,
        slot: usize,
        state: &ExecState,
        cs: &mut ColState,
    ) -> PyResult<Col> {
        if func <= 14 {
            if let Some(src) = self.contig_f64(slot, state) {
                let mut out = cs.take_f();
                out.copy_from_slice(src);
                match func {
                    0 => map_f(&mut out, f64::exp),
                    1 => map_f(&mut out, f64::ln),
                    2 => map_f(&mut out, f64::log10),
                    3 => map_f(&mut out, f64::sqrt),
                    4 => map_f(&mut out, f64::sin),
                    5 => map_f(&mut out, f64::cos),
                    6 => map_f(&mut out, f64::tan),
                    7 => map_f(&mut out, f64::sinh),
                    8 => map_f(&mut out, f64::cosh),
                    9 => map_f(&mut out, f64::tanh),
                    10 => map_f(&mut out, f64::asin),
                    11 => map_f(&mut out, f64::acos),
                    12 => map_f(&mut out, f64::atan),
                    13 => map_f(&mut out, f64::abs),
                    _ => map_f(&mut out, |x| math1(14, x)),
                }
                return Ok(Col::F(out));
            }
        } else if let Some(src) = self.contig_f64(slot, state) {
            // int / ceil / floor on a float64 array slot
            let mut out = cs.take_i();
            match func {
                16 => { for i in 0..out.len() { out[i] = src[i] as i64; } }
                17 => { for i in 0..out.len() { out[i] = src[i].ceil() as i64; } }
                _ => { for i in 0..out.len() { out[i] = src[i].floor() as i64; } }
            }
            return Ok(Col::I(out));
        }
        let col = self.load_col(slot, state, cs)?;
        self.call_cols(py, func, vec![col], cs)
    }

    fn run_columnar(
        &self,
        prog: &[Instr],
        state: &ExecState,
        cs: &mut ColState,
        py: Python<'_>,
    ) -> PyResult<()> {
        let len = cs.domain_len;
        for instr in prog {
            match *instr {
                Instr::Const(v) => cs.push(Col::Const(v)),
                Instr::Load(slot) => {
                    let col = self.load_col(slot, state, cs)?;
                    cs.push(col);
                }
                Instr::Store { slot, cond } => {
                    let col = cs.pop();
                    self.store_col(slot, col, cond, state, cs)?;
                }
                Instr::LoadIndex => {
                    let mut out = cs.take_i();
                    for pos in 0..len {
                        out[pos] = state.domain.at(pos);
                    }
                    cs.push(Col::I(out));
                }
                Instr::Dup => {
                    let col = cs.stack.last().expect("columnar stack underflow").clone();
                    cs.push(col);
                }
                Instr::Pop => {
                    let col = cs.pop();
                    cs.recycle(col);
                }
                Instr::Neg => {
                    let col = cs.pop();
                    let result = self.neg_col(col, cs);
                    cs.push(result);
                }
                Instr::Not => {
                    let col = cs.pop();
                    let result = self.not_col(col, cs);
                    cs.push(result);
                }
                Instr::BinOpSlotL { op, slot } => {
                    let other = cs.pop();
                    let col = self.binop_slot(op, slot, other, cs, state, true)?;
                    cs.push(col);
                }
                Instr::BinOpSlotR { op, slot } => {
                    let other = cs.pop();
                    let col = self.binop_slot(op, slot, other, cs, state, false)?;
                    cs.push(col);
                }
                Instr::CmpSlotL { op, slot } => {
                    let other = cs.pop();
                    let col = self.cmp_slot(op, slot, other, cs, state, true)?;
                    cs.push(col);
                }
                Instr::CmpSlotR { op, slot } => {
                    let other = cs.pop();
                    let col = self.cmp_slot(op, slot, other, cs, state, false)?;
                    cs.push(col);
                }
                Instr::NegSlot { slot } => {
                    let col = self.neg_slot(slot, state, cs)?;
                    cs.push(col);
                }
                Instr::NotSlot { slot } => {
                    let col = self.not_slot(slot, state, cs)?;
                    cs.push(col);
                }
                Instr::Call1Slot { func, slot } => {
                    let col = self.call1_slot(py, func, slot, state, cs)?;
                    cs.push(col);
                }
                Instr::BinOp(op) => {
                    let b = cs.pop();
                    let a = cs.pop();
                    let col = self.binop_cols(op, a, b, cs);
                    cs.push(col);
                }
                Instr::Cmp(op) => {
                    let b = cs.pop();
                    let a = cs.pop();
                    let col = self.cmp_cols(op, a, b, cs);
                    cs.push(col);
                }
                Instr::Band | Instr::Bor => {
                    let is_and = matches!(instr, Instr::Band);
                    let b = cs.pop();
                    let a = cs.pop();
                    let mut out = cs.take_b();
                    match (&a, &b) {
                        (Col::B(x), Col::B(y)) => {
                            if is_and {
                                for i in 0..len { out[i] = x[i] & y[i]; }
                            } else {
                                for i in 0..len { out[i] = x[i] | y[i]; }
                            }
                        }
                        _ => {
                            for i in 0..len {
                                out[i] = if is_and {
                                    (col_bool(&a, i) && col_bool(&b, i)) as u8
                                } else {
                                    (col_bool(&a, i) || col_bool(&b, i)) as u8
                                };
                            }
                        }
                    }
                    cs.recycle(a);
                    cs.recycle(b);
                    cs.push(Col::B(out));
                }
                Instr::Select => {
                    let b = cs.pop();
                    let a = cs.pop();
                    let cond = cs.pop();
                    let result = if is_float_kind(&a) || is_float_kind(&b) {
                        let mut out = cs.take_f();
                        match (&cond, &a, &b) {
                            (Col::B(c), Col::F(x), Col::F(y)) => {
                                for i in 0..len {
                                    out[i] = if c[i] != 0 { x[i] } else { y[i] };
                                }
                            }
                            _ => {
                                for i in 0..len {
                                    out[i] = if col_bool(&cond, i) {
                                        col_f64(&a, i)
                                    } else {
                                        col_f64(&b, i)
                                    };
                                }
                            }
                        }
                        Col::F(out)
                    } else if is_int_kind(&a) || is_int_kind(&b) {
                        let mut out = cs.take_i();
                        for i in 0..len {
                            out[i] = if col_bool(&cond, i) {
                                col_i64(&a, i)
                            } else {
                                col_i64(&b, i)
                            };
                        }
                        Col::I(out)
                    } else {
                        let mut out = cs.take_b();
                        for i in 0..len {
                            out[i] = if col_bool(&cond, i) {
                                col_bool(&a, i) as u8
                            } else {
                                col_bool(&b, i) as u8
                            };
                        }
                        Col::B(out)
                    };
                    cs.recycle(cond);
                    cs.recycle(a);
                    cs.recycle(b);
                    cs.push(result);
                }
                Instr::Call { func, argc } => {
                    let mut args: Vec<Col> = Vec::with_capacity(argc as usize);
                    for _ in 0..argc {
                        args.push(cs.pop());
                    }
                    args.reverse();
                    let col = self.call_cols(py, func, args, cs)?;
                    cs.push(col);
                }
                Instr::CallTa { slot, argc } => {
                    let mut args: Vec<Col> = Vec::with_capacity(argc as usize);
                    for _ in 0..argc {
                        args.push(cs.pop());
                    }
                    args.reverse();
                    let (ptr, rows, cols, epsilon, k) = match &self.slots[slot] {
                        Slot::TimedArray {
                            ptr,
                            rows,
                            cols,
                            epsilon,
                            k,
                        } => (*ptr, *rows, *cols, *epsilon, *k),
                        _ => {
                            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                                "call_ta on non-TimedArray slot",
                            ))
                        }
                    };
                    let mut out = cs.take_f();
                    for i in 0..len {
                        let idx = if argc == 2 {
                            Some(col_i64(&args[1], i))
                        } else {
                            None
                        };
                        out[i] = ta_lookup(
                            ptr,
                            rows,
                            cols,
                            epsilon,
                            k,
                            col_f64(&args[0], i),
                            idx,
                        );
                    }
                    for arg in args {
                        cs.recycle(arg);
                    }
                    cs.push(Col::F(out));
                }
                _ => {
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(
                        "instruction not supported in columnar mode",
                    ))
                }
            }
        }
        Ok(())
    }
}

#[pymethods]
impl Program {
    #[pyo3(signature = (domain_n=0, domain_array=None, materialize=None))]
    fn execute(
        &self,
        py: Python<'_>,
        domain_n: i64,
        domain_array: Option<&Bound<'_, PyAny>>,
        materialize: Option<Vec<(usize, Bound<'_, PyAny>)>>,
    ) -> PyResult<()> {
        let domain_is_range = domain_array.is_none();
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
                Slot::ScalarArray { ptr, dtype } => {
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
                Slot::TimedArray { .. } => {
                    cur_ptrs.push(std::ptr::null_mut());
                    cur_kind.push(4);
                    cur_dtype.push(DType::F64);
                    cur_index.push(-1);
                    const_vals.push(Value::F(0.0));
                }
            }
        }
        let mut mats: Vec<(usize, *mut u8, DType)> = Vec::new();
        if let Some(mat) = &materialize {
            for (slot_id, arr) in mat {
                let (p, d, _) = array_ptr(arr)?;
                mats.push((*slot_id, p, d));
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
        self.run_prog(&self.scalar_prog, &mut state, py, true)?;
        if let Some(columnar_prog) = &self.columnar_prog {
            // Seed columnar temps from the scalar program's results (e.g.
            // loop-invariant scalar temps such as ``_lio_*``).
            let mut col_temps: Vec<Col> = Vec::with_capacity(self.slots.len());
            for (slot_id, _) in self.slots.iter().enumerate() {
                if state.cur_kind[slot_id] == 3 {
                    col_temps.push(Col::Const(state.temps[slot_id]));
                } else {
                    col_temps.push(Col::Const(Value::F(0.0)));
                }
            }
            let mut cs = ColState {
                temps: col_temps,
                stack: Vec::with_capacity(16),
                free_f: Vec::new(),
                free_i: Vec::new(),
                free_b: Vec::new(),
                domain_len: state.domain.len(),
            };
            self.run_columnar(columnar_prog, &state, &mut cs, py)?;
        } else {
            let n = state.domain.len();
            for pos in 0..n {
                state.pos = pos;
                self.run_prog(&self.vector_prog, &mut state, py, false)?;
            }
        }
        Ok(())
    }
}

#[pymodule]
fn _rustrt(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compile_program, m)?)?;
    m.add_class::<Program>()?;
    Ok(())
}
