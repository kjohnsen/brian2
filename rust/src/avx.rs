// Straight-line x86-64 AVX2/AVX-512 emitter for the typed IR
// (Bet A). Lowers whole vector programs (range domains, no calls
// beyond sqrt/abs/clip/ceil/floor, no gathers) directly to AVX2
// (4xf64) or AVX-512 (8xf64) machine code with a tiny register
// allocator over expression trees. Anything outside that envelope
// declines (Err) and the caller falls back to the Cranelift vec2
// kernel. IEEE f64/i64 ops are bit-identical at any width, so the
// strict-IEEE bar holds; FMA contraction only under
// BRIAN_RUST_FMA=1, mirroring the Cranelift path.

use iced_x86::code_asm::registers::gpr8::dl;
use iced_x86::code_asm::registers::k::k1;
use iced_x86::code_asm::*;

use crate::{Arith, Cmp, DType, IrExpr, IrStmt, Slot, Ty, binop_result_ty, fma_enabled};

pub struct AvxKernel {
    pub addr: usize,
    pub lanes: usize,
}

struct CpuInfo {
    lanes: usize,
    avx512: bool,
    has_dq: bool,
}

fn detect() -> Option<CpuInfo> {
    #[cfg(target_arch = "x86_64")]
    {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
            return None;
        }
        let mut avx512 = std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl");
        // Debug/tuning override (AVX-512 downclocking can make the
        // 4-wide path faster on some parts): BRIAN_RUST_AVX_LANES=4.
        if let Ok(v) = std::env::var("BRIAN_RUST_AVX_LANES") {
            if v == "4" {
                avx512 = false;
            }
        }
        let has_dq = avx512 && std::is_x86_feature_detected!("avx512dq");
        Some(CpuInfo {
            lanes: if avx512 { 8 } else { 4 },
            avx512,
            has_dq,
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        None
    }
}

// Executable arena: append-only chunks, never freed (kernels must
// outlive their Program handles; same lifetime policy as the
// shared Cranelift JITModule).
struct Arena {
    chunks: Vec<(usize, usize)>, // (ptr, cap)
    cur: usize,
}

impl Arena {
    // Returns (kernel_addr, chunk_ptr, chunk_cap).
    fn alloc(&mut self, size: usize) -> Option<(usize, usize, usize)> {
        let size = (size + 15) & !15;
        if self.chunks.is_empty() || self.cur + size > self.chunks.last().unwrap().1 {
            let cap = 4 * 1024 * 1024;
            let ptr = os_alloc(cap)?;
            self.chunks.push((ptr, cap));
            self.cur = 0;
        }
        let (base, cap) = *self.chunks.last().unwrap();
        let at = self.cur;
        self.cur += size;
        Some((base + at, base, cap))
    }
}

thread_local! {
    static ARENA: std::cell::RefCell<Arena> = std::cell::RefCell::new(Arena {
        chunks: Vec::new(),
        cur: 0,
    });
}

#[cfg(target_os = "linux")]
fn os_alloc(cap: usize) -> Option<usize> {
    extern "C" {
        fn mmap(
            addr: *mut u8,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut u8;
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    }
    let ptr = unsafe { mmap(std::ptr::null_mut(), cap, 0x1 | 0x2, 0x2 | 0x20, -1, 0) };
    if ptr == usize::MAX as *mut u8 || ptr.is_null() {
        return None;
    }
    Some(ptr as usize)
}

#[cfg(target_os = "linux")]
fn os_protect(ptr: usize, cap: usize, exec: bool) {
    extern "C" {
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    }
    let prot = if exec { 0x1 | 0x4 } else { 0x1 | 0x2 };
    unsafe {
        mprotect(ptr as *mut u8, cap, prot);
    }
}

#[cfg(target_os = "windows")]
fn os_alloc(cap: usize) -> Option<usize> {
    extern "system" {
        fn VirtualAlloc(
            addr: *mut u8,
            size: usize,
            alloc_type: u32,
            protect: u32,
        ) -> *mut u8;
        fn VirtualProtect(
            addr: *mut u8,
            size: usize,
            new_protect: u32,
            old: *mut u32,
        ) -> i32;
    }
    let ptr = unsafe { VirtualAlloc(std::ptr::null_mut(), cap, 0x3000, 0x04) };
    if ptr.is_null() {
        return None;
    }
    Some(ptr as usize)
}

#[cfg(target_os = "windows")]
fn os_protect(ptr: usize, cap: usize, exec: bool) {
    extern "system" {
        fn VirtualProtect(
            addr: *mut u8,
            size: usize,
            new_protect: u32,
            old: *mut u32,
        ) -> i32;
    }
    let mut old = 0u32;
    unsafe {
        VirtualProtect(ptr as *mut u8, cap, if exec { 0x20 } else { 0x04 }, &mut old);
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn os_alloc(_cap: usize) -> Option<usize> {
    None
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn os_protect(_ptr: usize, _cap: usize, _exec: bool) {}

fn yr(i: usize) -> AsmRegisterYmm {
    const R: [AsmRegisterYmm; 16] = [
        ymm0, ymm1, ymm2, ymm3, ymm4, ymm5, ymm6, ymm7, ymm8, ymm9, ymm10, ymm11, ymm12, ymm13,
        ymm14, ymm15,
    ];
    R[i]
}

fn zr(i: usize) -> AsmRegisterZmm {
    const R: [AsmRegisterZmm; 32] = [
        zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7, zmm8, zmm9, zmm10, zmm11, zmm12, zmm13,
        zmm14, zmm15, zmm16, zmm17, zmm18, zmm19, zmm20, zmm21, zmm22, zmm23, zmm24, zmm25, zmm26,
        zmm27, zmm28, zmm29, zmm30, zmm31,
    ];
    R[i]
}

fn xr(i: usize) -> AsmRegisterXmm {
    const R: [AsmRegisterXmm; 16] = [
        xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13,
        xmm14, xmm15,
    ];
    R[i]
}

type ER = Result<(), String>;

fn cv(r: Result<(), IcedError>) -> ER {
    r.map_err(|e| format!("iced: {e:?}"))
}

// GP register assignment (both ABIs; everything pushed is restored):
//   rbx = slot_ptrs, r12 = ftemps, r13 = itemps, rsi = idx (pos+offset)
//   r10 = pos, r11 = len, r9 = pos_offset; scratch: rax, rcx, rdx, r8.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum ConstKey {
    F(u64),
    I(i64),
    Scalar(usize),
    Temp(usize),
}

/// Direct spike emission: instead of materializing `_cond` for a
/// later compaction pass, the store to `cond_slot` appends spiking
/// indices straight into the eventspace. Extra `mat_ptrs` entries
/// appended after the slot-indexed ones (base = slots.len()):
/// [ev_ptr, count_ptr, lastspike_ptr, t_ptr, not_refr_ptr].
/// `ev_es` is the eventspace element size in bytes (4 or 8). The
/// count slot (`ev_ptr + (ev_len-1)*ev_es`, passed via count_ptr)
/// is loaded at entry and stored back at exit; the caller zeroes
/// it beforehand. Null lastspike/not_refr pointers skip those
/// side effects (mirroring the serial compaction's paired check).
#[derive(Clone, Copy)]
pub struct DirectInfo {
    pub cond_slot: usize,
    pub ev_es: usize,
}

struct Emit<'a> {
    asm: CodeAssembler,
    lanes: usize,
    avx512: bool,
    has_dq: bool,
    direct: Option<DirectInfo>,
    slots: &'a [Slot],
    temp_tys: Vec<Option<Ty>>,
    mat_dtypes: Vec<Option<crate::DType>>,
    free: Vec<usize>,
    // Loop-invariant constants/scalar broadcasts hoisted into
    // reserved physical registers (materialised in the prologue).
    const_regs: std::collections::HashMap<ConstKey, usize>,
    pinned_slot: Option<usize>,
    // Per-statement load cache (slot -> pristine register). Cleared
    // at statement boundaries; regs are returned to the free list
    // on clear. writable() copies before any in-place mutation.
    cache: std::collections::HashMap<usize, usize>,
    // Keep Temp-slot cache entries across statement boundaries
    // within an iteration (kill switch BRIAN_RUST_NO_TEMPPERSIST=1).
    temp_persist: bool,
}

impl<'a> Emit<'a> {
    fn alloc(&mut self) -> Result<usize, String> {
        self.free.pop().ok_or_else(|| "avx reg pressure".to_string())
    }
    // Allocate a register < 16 (usable in xmm legacy encodings).
    fn alloc_xmm(&mut self) -> Result<usize, String> {
        if let Some(pos) = self.free.iter().position(|&r| r < 16) {
            Ok(self.free.remove(pos))
        } else {
            Err("avx xmm reg pressure".into())
        }
    }
    fn release(&mut self, r: usize) {
        // Reserved const registers stay allocated for the whole
        // kernel; cached loads stay allocated until statement end.
        if !self.is_reserved(r) && !self.cache.values().any(|&x| x == r) {
            self.free.push(r);
        }
    }
    fn cache_clear(&mut self) {
        let regs: Vec<usize> = self.cache.values().copied().collect();
        self.cache.clear();
        for r in regs {
            if !self.is_reserved(r) {
                self.free.push(r);
            }
        }
    }
    // Statement-boundary cache policy. With temp persistence,
    // Temp-slot entries survive across statements within one loop
    // iteration (their values are iteration-local SSA temps;
    // writable() protects them from in-place mutation), while
    // Array-load entries are dropped (arrays may be stored to by
    // later statements). Without it, everything clears (legacy).
    fn cache_boundary(&mut self) {
        if !self.temp_persist {
            self.cache_clear();
            return;
        }
        let retained: Vec<usize> = self
            .cache
            .iter()
            .filter(|(&slot, _)| matches!(self.slots[slot], Slot::Temp))
            .map(|(&_, &r)| r)
            .collect();
        let mut freed: Vec<usize> = Vec::new();
        self.cache.retain(|&slot, r| {
            if matches!(self.slots[slot], Slot::Temp) {
                true
            } else {
                freed.push(*r);
                false
            }
        });
        for r in freed {
            if !self.is_reserved(r) && !retained.contains(&r) {
                self.free.push(r);
            }
        }
    }
    fn const_reg(&self, k: ConstKey) -> Option<usize> {
        self.const_regs.get(&k).copied()
    }
    fn is_reserved(&self, r: usize) -> bool {
        self.const_regs.values().any(|&x| x == r)
    }
    // Copy a reserved const or cached-load register before an
    // in-place write would corrupt the pristine value. No-op for
    // ordinary registers.
    fn writable(&mut self, r: usize) -> Result<usize, String> {
        if self.is_reserved(r) || self.cache.values().any(|&x| x == r) {
            let n = self.alloc()?;
            if self.avx512 {
                cv(self.asm.vmovupd(zr(n), zr(r)))?;
            } else {
                cv(self.asm.vmovupd(yr(n), yr(r)))?;
            }
            Ok(n)
        } else {
            Ok(r)
        }
    }
    fn nregs(&self) -> usize {
        if self.avx512 { 32 } else { 16 }
    }

    // Materialise a 64-bit immediate into a GP register via two
    // zero-extending imm32 halves. (An `or rax, imm32` would
    // sign-extend a negative low half and poison the high half.)
    fn movabs64(&mut self, dst: AsmRegister64, v: u64) -> ER {
        cv(self.asm.mov(eax, (v >> 32) as i32))?;
        cv(self.asm.shl(rax, 32))?;
        cv(self.asm.mov(ecx, (v & 0xffff_ffff) as i32))?;
        cv(self.asm.or(rax, rcx))?;
        if dst != rax {
            cv(self.asm.mov(dst, rax))?;
        }
        Ok(())
    }

    fn const_i64(&mut self, dst: usize, v: i64) -> ER {
        self.movabs64(rax, v as u64)?;
        if self.avx512 {
            cv(self.asm.vpbroadcastq(zr(dst), rax))
        } else {
            cv(self.asm.vpbroadcastq(yr(dst), rax))
        }
    }

    fn const_f64(&mut self, dst: usize, x: f64) -> ER {
        self.movabs64(rax, x.to_bits())?;
        if self.avx512 && dst >= 16 {
            // No zmm vmovq-from-GPR in iced code_asm: stage via a low
            // register, broadcast, then copy.
            let t = self.alloc_xmm()?;
            cv(self.asm.vmovq(xr(t), rax))?;
            cv(self.asm.vbroadcastsd(zr(t), xr(t)))?;
            self.mov_reg(dst, t)?;
            self.release(t);
            Ok(())
        } else if self.avx512 {
            cv(self.asm.vmovq(xr(dst), rax))?;
            cv(self.asm.vbroadcastsd(zr(dst), xr(dst)))
        } else {
            cv(self.asm.vmovq(xr(dst), rax))?;
            cv(self.asm.vbroadcastsd(yr(dst), xr(dst)))
        }
    }

    fn zero_reg(&mut self, dst: usize) -> ER {
        if self.avx512 {
            cv(self.asm.vpxorq(zr(dst), zr(dst), zr(dst)))
        } else {
            cv(self.asm.vpxorq(yr(dst), yr(dst), yr(dst)))
        }
    }

    fn load_vec(&mut self, dst: usize, mem: AsmMemoryOperand) -> ER {
        if self.avx512 {
            cv(self.asm.vmovupd(zr(dst), mem))
        } else {
            cv(self.asm.vmovupd(yr(dst), mem))
        }
    }

    fn store_vec(&mut self, mem: AsmMemoryOperand, src: usize) -> ER {
        if self.avx512 {
            cv(self.asm.vmovupd(mem, zr(src)))
        } else {
            cv(self.asm.vmovupd(mem, yr(src)))
        }
    }

    fn add_pd(&mut self, d: usize, a: usize, b: usize) -> ER {
        if self.avx512 { cv(self.asm.vaddpd(zr(d), zr(a), zr(b))) } else { cv(self.asm.vaddpd(yr(d), yr(a), yr(b))) }
    }
    fn sub_pd(&mut self, d: usize, a: usize, b: usize) -> ER {
        if self.avx512 { cv(self.asm.vsubpd(zr(d), zr(a), zr(b))) } else { cv(self.asm.vsubpd(yr(d), yr(a), yr(b))) }
    }
    fn mul_pd(&mut self, d: usize, a: usize, b: usize) -> ER {
        if self.avx512 { cv(self.asm.vmulpd(zr(d), zr(a), zr(b))) } else { cv(self.asm.vmulpd(yr(d), yr(a), yr(b))) }
    }
    fn div_pd(&mut self, d: usize, a: usize, b: usize) -> ER {
        if self.avx512 { cv(self.asm.vdivpd(zr(d), zr(a), zr(b))) } else { cv(self.asm.vdivpd(yr(d), yr(a), yr(b))) }
    }
    fn max_pd(&mut self, d: usize, a: usize, b: usize) -> ER {
        if self.avx512 { cv(self.asm.vmaxpd(zr(d), zr(a), zr(b))) } else { cv(self.asm.vmaxpd(yr(d), yr(a), yr(b))) }
    }
    fn min_pd(&mut self, d: usize, a: usize, b: usize) -> ER {
        if self.avx512 { cv(self.asm.vminpd(zr(d), zr(a), zr(b))) } else { cv(self.asm.vminpd(yr(d), yr(a), yr(b))) }
    }
    fn add_q(&mut self, d: usize, a: usize, b: usize) -> ER {
        if self.avx512 { cv(self.asm.vpaddq(zr(d), zr(a), zr(b))) } else { cv(self.asm.vpaddq(yr(d), yr(a), yr(b))) }
    }
    fn sub_q(&mut self, d: usize, a: usize, b: usize) -> ER {
        if self.avx512 { cv(self.asm.vpsubq(zr(d), zr(a), zr(b))) } else { cv(self.asm.vpsubq(yr(d), yr(a), yr(b))) }
    }
    fn mul_q(&mut self, d: usize, a: usize, b: usize) -> ER {
        if self.avx512 {
            cv(self.asm.vpmullq(zr(d), zr(a), zr(b)))
        } else {
            Err("avx2 i64 mul".into())
        }
    }
    fn and_q(&mut self, d: usize, a: usize, b: usize) -> ER {
        if self.avx512 { cv(self.asm.vpandq(zr(d), zr(a), zr(b))) } else { cv(self.asm.vpandq(yr(d), yr(a), yr(b))) }
    }
    fn or_q(&mut self, d: usize, a: usize, b: usize) -> ER {
        if self.avx512 { cv(self.asm.vporq(zr(d), zr(a), zr(b))) } else { cv(self.asm.vporq(yr(d), yr(a), yr(b))) }
    }
    fn xor_q(&mut self, d: usize, a: usize, b: usize) -> ER {
        if self.avx512 { cv(self.asm.vpxorq(zr(d), zr(a), zr(b))) } else { cv(self.asm.vpxorq(yr(d), yr(a), yr(b))) }
    }
    fn andn_q(&mut self, d: usize, a: usize, b: usize) -> ER {
        if self.avx512 { cv(self.asm.vpandnq(zr(d), zr(a), zr(b))) } else { cv(self.asm.vpandnq(yr(d), yr(a), yr(b))) }
    }
    fn xor_pd(&mut self, d: usize, a: usize, b: usize) -> ER {
        if self.avx512 { cv(self.asm.vxorpd(zr(d), zr(a), zr(b))) } else { cv(self.asm.vxorpd(yr(d), yr(a), yr(b))) }
    }
    fn and_pd(&mut self, d: usize, a: usize, b: usize) -> ER {
        if self.avx512 { cv(self.asm.vpandd(zr(d), zr(a), zr(b))) } else { cv(self.asm.vpandd(yr(d), yr(a), yr(b))) }
    }
    fn cmp_pd(&mut self, d: usize, a: usize, b: usize, imm: u32) -> ER {
        if self.avx512 {
            // EVEX compares write a k mask; expand to a vector mask.
            // imm: 0 eq_oq, 1 lt_oq, 2 le_oq, 4 ne (neq_uq).
            match imm {
                0 => cv(self.asm.vcmpeqpd(k1, zr(a), zr(b)))?,
                1 => cv(self.asm.vcmplt_oqpd(k1, zr(a), zr(b)))?,
                2 => cv(self.asm.vcmple_oqpd(k1, zr(a), zr(b)))?,
                4 => {
                    cv(self.asm.vcmpeqpd(k1, zr(a), zr(b)))?;
                    cv(self.asm.kxnorq(k1, k1, k1))?;
                }
                _ => return Err("avx512 cmp imm".into()),
            }
            cv(self.asm.vpmovm2q(zr(d), k1))
        } else {
            cv(self.asm.vcmppd(yr(d), yr(a), yr(b), imm))
        }
    }
    fn blend_pd(&mut self, d: usize, f: usize, t: usize, m: usize) -> ER {
        if self.avx512 {
            self.blend_bits(d, f, t, m)
        } else {
            cv(self.asm.vblendvpd(yr(d), yr(f), yr(t), yr(m)))
        }
    }
    fn blend_q(&mut self, d: usize, f: usize, t: usize, m: usize) -> ER {
        if self.avx512 {
            self.blend_bits(d, f, t, m)
        } else {
            cv(self.asm.vpblendvb(yr(d), yr(f), yr(t), yr(m)))
        }
    }
    // AVX-512 bitwise blend (no vmovm2q in iced code_asm):
    // d = (t & m) | (f & ~m). Works for d != f (f is read before d
    // is written) as well as the aliased d == f callers.
    fn blend_bits(&mut self, d: usize, f: usize, t: usize, m: usize) -> ER {
        let tmp = self.alloc()?;
        self.and_q(tmp, t, m)?;
        self.andn_q(d, m, f)?;
        self.or_q(d, d, tmp)?;
        self.release(tmp);
        Ok(())
    }
    fn shl_q(&mut self, d: usize, a: usize, imm: u32) -> ER {
        if self.avx512 { cv(self.asm.vpsllq(zr(d), zr(a), imm)) } else { cv(self.asm.vpsllq(yr(d), yr(a), imm)) }
    }
    fn sra_q(&mut self, d: usize, a: usize, imm: u32) -> ER {
        if self.avx512 { cv(self.asm.vpsraq(zr(d), zr(a), imm)) } else { cv(self.asm.vpsraq(yr(d), yr(a), imm)) }
    }
    fn sqrt_pd(&mut self, d: usize, a: usize) -> ER {
        if self.avx512 { cv(self.asm.vsqrtpd(zr(d), zr(a))) } else { cv(self.asm.vsqrtpd(yr(d), yr(a))) }
    }
    fn round_pd(&mut self, d: usize, a: usize, imm: u32) -> ER {
        if self.avx512 {
            // AVX-512F has no vroundpd (vrangepd is a clamp, not a
            // round); decline so the kernel falls back to Cranelift.
            let _ = (d, a, imm);
            Err("avx512 round".into())
        } else {
            cv(self.asm.vroundpd(yr(d), yr(a), imm))
        }
    }
    fn cvt_q2pd(&mut self, d: usize, a: usize) -> ER {
        if self.has_dq {
            cv(self.asm.vcvtqq2pd(zr(d), zr(a)))
        } else {
            Err("avx i64->f64".into())
        }
    }
    fn cmp_q_512(&mut self, d: usize, a: usize, b: usize, pred: u32) -> ER {
        // AVX-512: vpcmpq k1, a, b, pred; vpmovm2q d, k1.
        cv(self.asm.vpcmpq(k1, zr(a), zr(b), pred))?;
        cv(self.asm.vpmovm2q(zr(d), k1))
    }
    fn fma231(&mut self, d: usize, a: usize, b: usize, neg: bool) -> ER {
        if self.avx512 {
            if neg {
                cv(self.asm.vfnmadd231pd(zr(d), zr(a), zr(b)))
            } else {
                cv(self.asm.vfmadd231pd(zr(d), zr(a), zr(b)))
            }
        } else if neg {
            cv(self.asm.vfnmadd231pd(yr(d), yr(a), yr(b)))
        } else {
            cv(self.asm.vfmadd231pd(yr(d), yr(a), yr(b)))
        }
    }

    fn to_f64(&mut self, v: (usize, Ty)) -> Result<(usize, Ty), String> {
        if v.1 == Ty::F {
            Ok(v)
        } else {
            // Copy first if reserved: the convert is in-place and
            // must not corrupt a hoisted constant.
            let r = self.writable(v.0)?;
            self.cvt_q2pd(r, r)?;
            Ok((r, Ty::F))
        }
    }

    // Expand a 0/1 bool vector (Ty::B) into sign mask lanes in place.
    fn expand_bool_mask(&mut self, r: usize) -> ER {
        self.shl_q(r, r, 63)?;
        self.sra_q(r, r, 63)
    }

    // band with constant 1 (normalise mask lanes to 0/1).
    fn band_one(&mut self, r: usize) -> ER {
        let t = self.alloc()?;
        self.const_i64(t, 1)?;
        self.and_q(r, r, t)?;
        self.release(t);
        Ok(())
    }

    // All-ones constant into a fresh register (caller frees).
    fn ones_reg(&mut self) -> Result<usize, String> {
        let t = self.alloc()?;
        self.const_i64(t, -1)?;
        Ok(t)
    }

    fn zero_f64_reg(&mut self) -> Result<usize, String> {
        let t = self.alloc()?;
        self.const_f64(t, 0.0)?;
        Ok(t)
    }

    fn mov_reg(&mut self, d: usize, a: usize) -> ER {
        if self.avx512 {
            cv(self.asm.vmovupd(zr(d), zr(a)))
        } else {
            cv(self.asm.vmovupd(yr(d), yr(a)))
        }
    }

    fn alloc_const_f64(&mut self, x: f64) -> Result<usize, String> {
        let r = self.alloc()?;
        self.const_f64(r, x)?;
        Ok(r)
    }

    fn alloc_const_i64(&mut self, v: i64) -> Result<usize, String> {
        let r = self.alloc()?;
        self.const_i64(r, v)?;
        Ok(r)
    }

    // a = max(a, b) / min(a, b) on i64 lanes (b unchanged).
    fn imax_q(&mut self, a: usize, b: usize) -> ER {
        if self.avx512 {
            cv(self.asm.vpmaxsq(zr(a), zr(a), zr(b)))
        } else {
            let t = self.alloc()?;
            cv(self.asm.vpcmpgtd(yr(t), yr(b), yr(a)))?;
            self.blend_q(a, a, b, t)?;
            self.release(t);
            Ok(())
        }
    }
    fn imin_q(&mut self, a: usize, b: usize) -> ER {
        if self.avx512 {
            cv(self.asm.vpminsq(zr(a), zr(a), zr(b)))
        } else {
            let t = self.alloc()?;
            cv(self.asm.vpcmpgtd(yr(t), yr(a), yr(b)))?;
            self.blend_q(a, a, b, t)?;
            self.release(t);
            Ok(())
        }
    }

    // Convert f64 lanes in r to truncating i64 lanes (in place).
    fn cvt_pd2q(&mut self, r: usize) -> ER {
        if self.avx512 {
            if !self.has_dq {
                return Err("avx512dq cvt".into());
            }
            cv(self.asm.vcvttpd2qq(zr(r), zr(r)))
        } else {
            let fscr = (self.slots.len() * self.lanes * 8) as i64;
            let iscr = ((self.slots.len() + 1) * self.lanes * 8) as i64;
            self.store_vec(r12 + fscr, r)?;
            for k in 0..self.lanes {
                cv(self.asm.vcvttsd2si(rax, r12 + fscr + (k * 8) as i64))?;
                cv(self.asm.mov(r13 + iscr + (k * 8) as i64, rax))?;
            }
            self.load_vec(r, r13 + iscr)
        }
    }

    // Fast-math polynomial exp (opt-in): range reduction
    // k = nearbyint(x*log2e) via the 2^52 magic trick, r = x -
    // k*ln2_hi - k*ln2_lo, degree-13 Horner, scale = 2^k built
    // from biased exponent bits (k clamped to [-1022, 1023] with
    // a correction factor for the clamped remainder). Accurate
    // to ~1 ulp for |x| <= 709; inputs clamped to [-745, 709.78]
    // so +/-inf and NaN are not preserved (documented FASTMATH
    // behaviour; strict mode uses libm).
    fn exp_pd(&mut self, r: usize) -> ER {
        const LN2_HI_BITS: u64 = 0x3FE62E42_FEFA0000;
        // ln2 - HI exactly (HI keeps the top 32 mantissa bits).
        const LN2_LO: f64 = 1.6465717678215697e-12;
        const LOG2E: f64 = 1.4426950408889634;
        const MAGIC: f64 = 6755399441055744.0;
        // Clamp x.
        let t = self.alloc_const_f64(-745.0)?;
        self.max_pd(r, r, t)?;
        self.release(t);
        let t = self.alloc_const_f64(709.782712893384)?;
        self.min_pd(r, r, t)?;
        self.release(t);
        // k (float lanes) = nearbyint(x * log2e).
        let k = self.alloc()?;
        let c = self.alloc_const_f64(LOG2E)?;
        self.mul_pd(k, r, c)?;
        self.release(c);
        let m = self.alloc_const_f64(MAGIC)?;
        self.add_pd(k, k, m)?;
        self.sub_pd(k, k, m)?;
        self.release(m);
        // ki = (i64 lanes) k, in the same register.
        self.cvt_pd2q(k)?;
        // kf = (f64 lanes) ki, for the range reduction.
        let kf = self.alloc()?;
        self.cvt_q2pd(kf, k)?;
        let t = self.alloc_const_f64(f64::from_bits(LN2_HI_BITS))?;
        self.mul_pd(t, kf, t)?;
        self.sub_pd(r, r, t)?;
        self.release(t);
        let t = self.alloc_const_f64(LN2_LO)?;
        self.mul_pd(t, kf, t)?;
        self.sub_pd(r, r, t)?;
        self.release(t);
        self.release(kf);
        // Horner polynomial for exp(r), |r| <= 0.347.
        const COEF: [f64; 14] = [
            1.0,
            1.0,
            0.5,
            1.0 / 6.0,
            1.0 / 24.0,
            1.0 / 120.0,
            1.0 / 720.0,
            1.0 / 5040.0,
            1.0 / 40320.0,
            1.0 / 362880.0,
            1.0 / 3628800.0,
            1.0 / 39916800.0,
            1.0 / 479001600.0,
            1.0 / 6227020800.0,
        ];
        let p = self.alloc_const_f64(COEF[13])?;
        for i in (0..13).rev() {
            self.mul_pd(p, p, r)?;
            let t = self.alloc_const_f64(COEF[i])?;
            self.add_pd(p, p, t)?;
            self.release(t);
        }
        // Scale: main = 2^clamp(ki), factor = 2^(ki - clamp(ki)).
        let km = self.alloc()?;
        self.mov_reg(km, k)?;
        let t = self.alloc_const_i64(-1022)?;
        self.imax_q(km, t)?;
        self.release(t);
        let t = self.alloc_const_i64(1023)?;
        self.imin_q(km, t)?;
        self.release(t);
        let diff = self.alloc()?;
        self.sub_q(diff, k, km)?;
        self.release(k);
        let scale = self.alloc_const_i64(1023)?;
        self.add_q(scale, km, scale)?;
        self.shl_q(scale, scale, 52)?;
        self.release(km);
        self.mul_pd(p, p, scale)?;
        self.release(scale);
        let factor = self.alloc_const_i64(1023)?;
        self.add_q(factor, diff, factor)?;
        self.shl_q(factor, factor, 52)?;
        self.release(diff);
        self.mul_pd(p, p, factor)?;
        self.release(factor);
        self.mov_reg(r, p)?;
        self.release(p);
        Ok(())
    }

    fn slot_ptr(&mut self, slot: usize) -> ER {
        if self.pinned_slot == Some(slot) {
            cv(self.asm.mov(rax, r8))
        } else {
            cv(self.asm.mov(rax, rbx + (slot * 8) as i64))
        }
    }

    // Broadcast a scalar-array slot value (ptr currently in rax)
    // into register r. Used by load_slot and prologue hoisting.
    fn broadcast_scalar(&mut self, r: usize, dtype: DType) -> Result<Ty, String> {
        match dtype {
            DType::F64 => {
                if self.avx512 {
                    cv(self.asm.vbroadcastsd(zr(r), rax + 0))?;
                } else {
                    cv(self.asm.vbroadcastsd(yr(r), rax + 0))?;
                }
                Ok(Ty::F)
            }
            DType::I64 | DType::U64 => {
                if self.avx512 {
                    cv(self.asm.vpbroadcastq(zr(r), rax + 0))?;
                } else {
                    cv(self.asm.vpbroadcastq(yr(r), rax + 0))?;
                }
                Ok(Ty::I)
            }
            DType::Bool => {
                cv(self.asm.movzx(rax, byte_ptr(rax)))?;
                if self.avx512 {
                    cv(self.asm.vpbroadcastq(zr(r), rax))?;
                } else {
                    cv(self.asm.vpbroadcastq(yr(r), rax))?;
                }
                Ok(Ty::B)
            }
            _ => Err("avx scalar load dtype".into()),
        }
    }

    // Materialise all hoisted constants into their reserved regs.
    // Runs in the prologue after GP bases are assigned.
    fn emit_consts(&mut self) -> ER {
        if let Some(slot) = self.pinned_slot {
            cv(self.asm.mov(r8, rbx + (slot * 8) as i64))?;
        }
        let mut items: Vec<(ConstKey, usize)> =
            self.const_regs.iter().map(|(k, &r)| (*k, r)).collect();
        items.sort_by_key(|(_, r)| *r);
        for (k, r) in items {
            match k {
                ConstKey::F(bits) => self.const_f64(r, f64::from_bits(bits))?,
                ConstKey::I(v) => self.const_i64(r, v)?,
                ConstKey::Scalar(slot) => {
                    let dtype = match &self.slots[slot] {
                        Slot::ScalarArray { dtype, .. } => *dtype,
                        _ => return Err("avx hoist non-scalar".into()),
                    };
                    self.slot_ptr(slot)?;
                    self.broadcast_scalar(r, dtype)?;
                }
                ConstKey::Temp(slot) => {
                    let ty = self.temp_tys[slot].ok_or("avx hoist temp type")?;
                    let disp = (slot * self.lanes * 8) as i64;
                    if ty == Ty::F {
                        self.load_vec(r, r12 + disp)?;
                    } else {
                        self.load_vec(r, r13 + disp)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn load_slot(&mut self, slot: usize) -> Result<(usize, Ty), String> {
        match &self.slots[slot] {
            Slot::Const(v) => {
                let (key, ty) = match v {
                    crate::Value::F(x) => (ConstKey::F(x.to_bits()), Ty::F),
                    crate::Value::I(x) => (ConstKey::I(*x), Ty::I),
                    crate::Value::B(b) => (ConstKey::I(if *b { 1 } else { 0 }), Ty::B),
                };
                if let Some(r) = self.const_reg(key) {
                    return Ok((r, ty));
                }
                let r = self.alloc()?;
                match v {
                    crate::Value::F(x) => self.const_f64(r, *x)?,
                    crate::Value::I(x) => self.const_i64(r, *x)?,
                    crate::Value::B(b) => self.const_i64(r, if *b { 1 } else { 0 })?,
                }
                Ok((r, ty))
            }
            Slot::ScalarArray { dtype, .. } => {
                if let Some(r) = self.const_reg(ConstKey::Scalar(slot)) {
                    let ty = match dtype {
                        DType::F64 => Ty::F,
                        DType::I64 | DType::U64 => Ty::I,
                        _ => Ty::B,
                    };
                    return Ok((r, ty));
                }
                self.slot_ptr(slot)?;
                let r = self.alloc()?;
                let ty = self.broadcast_scalar(r, *dtype)?;
                Ok((r, ty))
            }
            Slot::Array { dtype, index_slot, .. } => {
                if *index_slot >= 0 {
                    return Err("avx gather".into());
                }
                if let Some(&r) = self.cache.get(&slot) {
                    let ty = match dtype {
                        DType::F64 => Ty::F,
                        DType::I64 | DType::U64 => Ty::I,
                        DType::Bool => Ty::B,
                        _ => return Err("avx array load dtype".into()),
                    };
                    return Ok((r, ty));
                }
                self.slot_ptr(slot)?;
                match dtype {
                    DType::F64 | DType::I64 | DType::U64 => {
                        let r = self.alloc()?;
                        self.load_vec(r, rax + rsi * 8)?;
                        self.cache.insert(slot, r);
                        Ok((r, if *dtype == DType::F64 { Ty::F } else { Ty::I }))
                    }
                    DType::Bool => {
                        // Word load of `lanes` bool bytes + sign-extend
                        // to 64-bit lanes (values are 0/1).
                        let r = self.alloc()?;
                        let t = self.alloc_xmm()?;
                        if self.lanes == 4 {
                            cv(self.asm.vmovd(xr(t), rax + rsi))?;
                            cv(self.asm.vpmovsxbq(yr(r), xr(t)))?;
                        } else if self.avx512 {
                            cv(self.asm.vmovq(xr(t), rax + rsi))?;
                            cv(self.asm.vpmovsxbq(zr(r), xr(t)))?;
                        } else {
                            cv(self.asm.vmovq(xr(t), rax + rsi))?;
                            cv(self.asm.vpmovsxbq(yr(r), xr(t)))?;
                        }
                        self.release(t);
                        self.cache.insert(slot, r);
                        Ok((r, Ty::B))
                    }
                    _ => Err("avx array load dtype".into()),
                }
            }
            Slot::Temp => {
                if let Some(r) = self.const_reg(ConstKey::Temp(slot)) {
                    let ty = self.temp_tys[slot].ok_or("avx temp load without type")?;
                    return Ok((r, ty));
                }
                let ty = self.temp_tys[slot].ok_or("avx temp load without type")?;
                if let Some(&r) = self.cache.get(&slot) {
                    return Ok((r, ty));
                }
                let r = self.alloc()?;
                let disp = (slot * self.lanes * 8) as i64;
                if ty == Ty::F {
                    self.load_vec(r, r12 + disp)?;
                } else {
                    self.load_vec(r, r13 + disp)?;
                }
                self.cache.insert(slot, r);
                Ok((r, ty))
            }
            Slot::TimedArray { .. } => Err("avx timedarray load".into()),
        }
    }

    // Append spiking lanes of `val` (bool vector: qword lanes 0/1
    // after a band with not_refractory, or 0/all-ones from a bare
    // compare) to the eventspace in r14 at [r14 + count*es],
    // count in r15. Either representation has nonzero lanes, so
    // shifting left by 63 moves nonzero-ness into the sign bit for
    // vpmovmskb. GP scratch: rax/rcx/rdi (+rsi for the lastspike
    // timestamp load, restored from r10+r9 afterwards); rsi is the
    // per-iteration index register but is re-lea'd at loop top, so
    // clobbering it mid-iteration is safe only because we restore
    // it before any later statement in this iteration could use it.
    fn emit_direct(&mut self, val: usize) -> ER {
        let d = self.direct.ok_or("avx direct without info")?;
        let base = (self.slots.len() * 8) as i64;
        let v = self.writable(val)?;
        // vpmovmskb collects sign bits of each byte; after vpsllq
        // 63 the lane sign bits sit at mask bit positions
        // 8*lane+7, so lane = tzcnt >> 3. (No zmm movmskpd/
        // vpmovmskb in iced: extract both ymm halves on AVX-512
        // and combine, high half shifted by 32.)
        if self.avx512 {
            cv(self.asm.vpsllq(zr(v), zr(v), 63))?;
            let t = self.alloc_xmm()?;
            cv(self.asm.vextracti64x4(yr(t), zr(v), 0))?;
            cv(self.asm.vpmovmskb(rcx, yr(t)))?;
            if self.lanes > 4 {
                cv(self.asm.vextracti64x4(yr(t), zr(v), 1))?;
                cv(self.asm.vpmovmskb(rax, yr(t)))?;
                cv(self.asm.shl(rax, 32))?;
                cv(self.asm.or(rcx, rax))?;
            }
            self.release(t);
        } else {
            cv(self.asm.vpsllq(yr(v), yr(v), 63))?;
            cv(self.asm.vpmovmskb(rcx, yr(v)))?;
        }
        self.release(v);
        let mut done = self.asm.create_label();
        let mut top = self.asm.create_label();
        cv(self.asm.test(rcx, rcx))?;
        cv(self.asm.jz(done))?;
        cv(self.asm.set_label(&mut top))?;
        cv(self.asm.test(rcx, rcx))?;
        cv(self.asm.jz(done))?;
        cv(self.asm.tzcnt(rax, rcx))?;
        cv(self.asm.shr(rax, 3))?;
        cv(self.asm.lea(rdi, rsi + rax))?;
        cv(self.asm.blsr(rcx, rcx))?;
        if d.ev_es == 4 {
            cv(self.asm.mov(r14 + r15 * 4, edi))?;
        } else {
            cv(self.asm.mov(r14 + r15 * 8, rdi))?;
        }
        cv(self.asm.add(r15, 1))?;
        // not_refractory[idx] = 0 (byte), if bound.
        let mut nr_done = self.asm.create_label();
        cv(self.asm.mov(rax, rdx + base + 32))?;
        cv(self.asm.test(rax, rax))?;
        cv(self.asm.jz(nr_done))?;
        cv(self.asm.mov(byte_ptr(rax + rdi), 0))?;
        cv(self.asm.set_label(&mut nr_done))?;
        // lastspike[idx] = t, if bound.
        let mut ls_done = self.asm.create_label();
        cv(self.asm.mov(rax, rdx + base + 16))?;
        cv(self.asm.test(rax, rax))?;
        cv(self.asm.jz(ls_done))?;
        cv(self.asm.mov(rsi, rdx + base + 24))?;
        cv(self.asm.mov(rsi, rsi + 0))?;
        cv(self.asm.mov(rax + rdi * 8, rsi))?;
        cv(self.asm.lea(rsi, r10 + r9))?;
        cv(self.asm.set_label(&mut ls_done))?;
        cv(self.asm.jmp(top))?;
        cv(self.asm.set_label(&mut done))?;
        Ok(())
    }

    fn store_slot(&mut self, slot: usize, val: (usize, Ty)) -> ER {
        self.cache.remove(&slot);
        match &self.slots[slot] {
            Slot::Temp => {
                self.temp_tys[slot] = Some(val.1);
                let disp = (slot * self.lanes * 8) as i64;
                if val.1 == Ty::F {
                    self.store_vec(r12 + disp, val.0)?;
                } else {
                    self.store_vec(r13 + disp, val.0)?;
                }
                if self.direct.map_or(false, |d| d.cond_slot == slot) {
                    // Direct emission: append spiking lanes to the
                    // eventspace instead of materializing _cond.
                    self.emit_direct(val.0)?;
                } else if let Some(mdt) = self.mat_dtypes[slot] {
                    // Mirror the Cranelift path: also write the
                    // materialized array at [mat_ptrs[slot] + idx*es]
                    // (rdx holds mat_ptrs on SysV) when bound.
                    cv(self.asm.mov(rax, rdx + (slot * 8) as i64))?;
                    let mut done = self.asm.create_label();
                    cv(self.asm.cmp(rax, 0))?;
                    cv(self.asm.je(done))?;
                    match (mdt, val.1) {
                        (crate::DType::Bool, _) => {
                            if self.avx512 {
                                let t = self.alloc_xmm()?;
                                cv(self.asm.vpmovqb(xr(t), zr(val.0)))?;
                                if self.lanes == 8 {
                                    cv(self.asm.vmovq(rax + rsi, xr(t)))?;
                                } else {
                                    cv(self.asm.vmovd(rax + rsi, xr(t)))?;
                                }
                                self.release(t);
                            } else {
                                let iscr = ((self.slots.len() + 1) * self.lanes * 8) as i64;
                                self.store_vec(r13 + iscr, val.0)?;
                                for k in 0..self.lanes.min(8) {
                                    cv(self.asm.movzx(eax, byte_ptr(r13 + iscr + (k * 8) as i64)))?;
                                    cv(self.asm.mov(byte_ptr(rax + rsi + k as i64), al))?;
                                }
                            }
                        }
                        (crate::DType::F64, Ty::F) => self.store_vec(rax + rsi * 8, val.0)?,
                        (crate::DType::I64 | crate::DType::U64, Ty::I | Ty::B) => {
                            self.store_vec(rax + rsi * 8, val.0)?
                        }
                        _ => return Err("avx mat store dtype".into()),
                    }
                    cv(self.asm.set_label(&mut done))?;
                }
                if self.temp_persist {
                    // Register-resident temp: later statements in
                    // this iteration reload from here, not memory.
                    self.cache.insert(slot, val.0);
                }
                Ok(())
            }
            Slot::Array { dtype, index_slot, .. } => {
                if *index_slot >= 0 {
                    return Err("avx gather store".into());
                }
                match (dtype, val.1) {
                    (DType::F64, Ty::F) => {
                        self.slot_ptr(slot)?;
                        self.store_vec(rax + rsi * 8, val.0)
                    }
                    (DType::F64, _) => {
                        let r = self.writable(val.0)?;
                        self.cvt_q2pd(r, r)?;
                        self.slot_ptr(slot)?;
                        let res = self.store_vec(rax + rsi * 8, r);
                        if r != val.0 {
                            self.release(r);
                        }
                        res
                    }
                    (DType::I64 | DType::U64, Ty::I) | (DType::I64 | DType::U64, Ty::B) => {
                        self.slot_ptr(slot)?;
                        self.store_vec(rax + rsi * 8, val.0)
                    }
                    (DType::Bool, _) => {
                        // Pack lane low bytes (values 0/1) into the low
                        // `lanes` bytes at [slot+rsi]. A single vpshufb
                        // cannot do this: it shuffles within 128-bit
                        // lanes only. AVX-512 VPMOVQB truncates each
                        // qword to its low byte directly; AVX2 goes via
                        // the itemps scratch with GP byte copies.
                        self.slot_ptr(slot)?;
                        if self.avx512 {
                            let t = self.alloc_xmm()?;
                            cv(self.asm.vpmovqb(xr(t), zr(val.0)))?;
                            if self.lanes == 8 {
                                cv(self.asm.vmovq(rax + rsi, xr(t)))?;
                            } else {
                                cv(self.asm.vmovd(rax + rsi, xr(t)))?;
                            }
                            self.release(t);
                        } else {
                            let iscr = ((self.slots.len() + 1) * self.lanes * 8) as i64;
                            self.store_vec(r13 + iscr, val.0)?;
                            for k in 0..self.lanes.min(8) {
                                cv(self.asm.movzx(eax, byte_ptr(r13 + iscr + (k * 8) as i64)))?;
                                cv(self.asm.mov(byte_ptr(rax + rsi + k as i64), al))?;
                            }
                        }
                        Ok(())
                    }
                    _ => Err("avx store dtype".into()),
                }
            }
            _ => Err("avx bad store target".into()),
        }
    }

    fn apply_binop(&mut self, op: Arith, a: (usize, Ty), b: (usize, Ty)) -> Result<(usize, Ty), String> {
        let a = (self.writable(a.0)?, a.1);
        if binop_result_ty(op, a.1, b.1) == Ty::F {
            let (ar, _) = self.to_f64(a)?;
            let (br, _) = self.to_f64(b)?;
            match op {
                Arith::Add => self.add_pd(ar, ar, br)?,
                Arith::Sub => self.sub_pd(ar, ar, br)?,
                Arith::Mul => self.mul_pd(ar, ar, br)?,
                Arith::Div => self.div_pd(ar, ar, br)?,
                _ => return Err("avx float binop".into()),
            }
            self.release(br);
            Ok((ar, Ty::F))
        } else {
            match op {
                Arith::Add => self.add_q(a.0, a.0, b.0)?,
                Arith::Sub => self.sub_q(a.0, a.0, b.0)?,
                Arith::Mul => self.mul_q(a.0, a.0, b.0)?,
                _ => return Err("avx int binop".into()),
            }
            self.release(b.0);
            Ok((a.0, Ty::I))
        }
    }

    fn cmp_apply(&mut self, op: Cmp, a: (usize, Ty), b: (usize, Ty)) -> Result<(usize, Ty), String> {
        let a = (self.writable(a.0)?, a.1);
        if a.1 == Ty::I && b.1 == Ty::I {
            if self.avx512 {
                let pred = match op {
                    Cmp::Eq => 0,
                    Cmp::Lt => 1,
                    Cmp::Le => 2,
                    Cmp::Ne => 4,
                    Cmp::Ge => 5,
                    Cmp::Gt => 6,
                };
                self.cmp_q_512(a.0, a.0, b.0, pred)?;
            } else {
                match op {
                    Cmp::Eq => cv(self.asm.vpcmpeqq(yr(a.0), yr(a.0), yr(b.0)))?,
                    Cmp::Gt => cv(self.asm.vpcmpgtd(yr(a.0), yr(a.0), yr(b.0)))?,
                    Cmp::Lt => cv(self.asm.vpcmpgtd(yr(a.0), yr(b.0), yr(a.0)))?,
                    Cmp::Ne => {
                        let t = self.alloc()?;
                        cv(self.asm.vpcmpgtd(yr(t), yr(b.0), yr(a.0)))?;
                        cv(self.asm.vpcmpgtd(yr(a.0), yr(a.0), yr(b.0)))?;
                        self.or_q(a.0, a.0, t)?;
                        self.release(t);
                    }
                    Cmp::Le => {
                        let t = self.alloc()?;
                        cv(self.asm.vpcmpgtd(yr(t), yr(a.0), yr(b.0)))?;
                        let ones = self.ones_reg()?;
                        self.andn_q(a.0, t, ones)?;
                        self.release(t);
                        self.release(ones);
                    }
                    Cmp::Ge => {
                        let t = self.alloc()?;
                        cv(self.asm.vpcmpgtd(yr(t), yr(b.0), yr(a.0)))?;
                        let ones = self.ones_reg()?;
                        self.andn_q(a.0, t, ones)?;
                        self.release(t);
                        self.release(ones);
                    }
                }
            }
            self.band_one(a.0)?;
            self.release(b.0);
            Ok((a.0, Ty::B))
        } else {
            let (ar, _) = self.to_f64(a)?;
            let (br, _) = self.to_f64(b)?;
            let (x, y, imm) = match op {
                Cmp::Eq => (ar, br, 0),
                Cmp::Lt => (ar, br, 1),
                Cmp::Le => (ar, br, 2),
                Cmp::Ne => (ar, br, 4),
                Cmp::Gt => (br, ar, 1),
                Cmp::Ge => (br, ar, 2),
            };
            self.cmp_pd(ar, x, y, imm)?;
            self.band_one(ar)?;
            self.release(br);
            Ok((ar, Ty::B))
        }
    }

    // Mask from a condition value (any Ty) into its own register.
    fn cond_mask(&mut self, c: (usize, Ty)) -> ER {
        match c.1 {
            Ty::B => self.expand_bool_mask(c.0),
            Ty::I => {
                if self.avx512 {
                    let z = self.alloc()?;
                    self.zero_reg(z)?;
                    self.cmp_q_512(c.0, c.0, z, 4)?;
                    self.release(z);
                } else {
                    let z = self.alloc()?;
                    self.zero_reg(z)?;
                    cv(self.asm.vpcmpeqq(yr(c.0), yr(c.0), yr(z)))?;
                    self.release(z);
                    let ones = self.ones_reg()?;
                    self.andn_q(c.0, c.0, ones)?;
                    self.release(ones);
                }
                Ok(())
            }
            Ty::F => {
                let z = self.zero_f64_reg()?;
                self.cmp_pd(c.0, c.0, z, 4)?;
                self.release(z);
                Ok(())
            }
        }
    }

    fn select_apply(&mut self, c: (usize, Ty), a: (usize, Ty), b: (usize, Ty)) -> Result<(usize, Ty), String> {
        let c = (self.writable(c.0)?, c.1);
        let a = (self.writable(a.0)?, a.1);
        let rty = if a.1 == Ty::F || b.1 == Ty::F {
            Ty::F
        } else if a.1 == Ty::I || b.1 == Ty::I {
            Ty::I
        } else {
            Ty::B
        };
        self.cond_mask(c)?;
        let (ar, br) = if rty == Ty::F {
            (self.to_f64(a)?.0, self.to_f64(b)?.0)
        } else {
            (a.0, b.0)
        };
        // blend(d, f, t, m) = m ? t : f. Select wants cond ? a : b,
        // with the result written into a's register.
        if rty == Ty::F {
            self.blend_pd(ar, br, ar, c.0)?;
        } else {
            self.blend_q(ar, br, ar, c.0)?;
        }
        self.release(br);
        self.release(c.0);
        Ok((ar, rty))
    }

    fn negate_inplace(&mut self, r: usize) -> ER {
        let t = self.alloc()?;
        self.const_f64(t, -0.0)?;
        self.xor_pd(r, r, t)?;
        self.release(t);
        Ok(())
    }

    // Fast-math Pow with a constant integer exponent (|n| <= 64) via
    // repeated multiplication. Returns None (decline) for non-constant
    // or non-integral exponents and for integer bases (wrapping int
    // pow semantics stay with the fallback paths).
    fn eval_pow_const(
        &mut self,
        a: &IrExpr,
        b: &IrExpr,
    ) -> Result<Option<(usize, Ty)>, String> {
        let n: i64 = match b {
            IrExpr::ConstI(v) if v.abs() <= 64 => *v,
            IrExpr::ConstF(x) if x.fract() == 0.0 && x.abs() <= 64.0 => *x as i64,
            _ => return Ok(None),
        };
        let base = self.eval(a)?;
        if base.1 == Ty::I {
            // Integer base: give the register back is impossible (eval
            // ownership) — decline would leak it into the free pool
            // accounting only if released; release and decline.
            self.release(base.0);
            return Ok(None);
        }
        let (br, _) = self.to_f64(base)?;
        if n == 0 {
            self.release(br);
            return Ok(Some((self.alloc_const_f64(1.0)?, Ty::F)));
        }
        let cur = self.writable(br)?;
        let k = n.unsigned_abs();
        for _ in 1..k {
            self.mul_pd(cur, cur, br)?;
        }
        if n > 0 {
            if cur != br {
                self.release(br);
            }
            Ok(Some((cur, Ty::F)))
        } else {
            let one = self.alloc_const_f64(1.0)?;
            let r = self.alloc()?;
            self.div_pd(r, one, cur)?;
            self.release(one);
            self.release(cur);
            if cur != br {
                self.release(br);
            }
            Ok(Some((r, Ty::F)))
        }
    }

    fn eval_fma(&mut self, op: Arith, a: &IrExpr, b: &IrExpr) -> Result<Option<(usize, Ty)>, String> {
        // Mirror emit_ir_fma kinds: 0 mul+other, 1 mul-other,
        // 2 other+mul, 3 other-mul.
        let (m1, m2, other, kind) = match (a, b) {
            (IrExpr::BinOp { op: Arith::Mul, a: m1, b: m2 }, o) => {
                (m1, m2, o, if matches!(op, Arith::Add) { 0 } else { 1 })
            }
            (o, IrExpr::BinOp { op: Arith::Mul, a: m1, b: m2 }) => {
                (m1, m2, o, if matches!(op, Arith::Add) { 2 } else { 3 })
            }
            _ => return Ok(None),
        };
        let x = self.eval(m1)?;
        let y = self.eval(m2)?;
        let o = self.eval(other)?;
        if x.1 != Ty::F && y.1 != Ty::F && o.1 != Ty::F {
            let mul = self.apply_binop(Arith::Mul, x, y)?;
            let r = match kind {
                0 | 2 => self.apply_binop(Arith::Add, mul, o)?,
                1 => self.apply_binop(Arith::Sub, mul, o)?,
                _ => self.apply_binop(Arith::Sub, o, mul)?,
            };
            return Ok(Some(r));
        }
        let (xr, _) = self.to_f64(x)?;
        let (yr2, _) = self.to_f64(y)?;
        let (or2, _) = self.to_f64(o)?;
        let or2 = self.writable(or2)?;
        match kind {
            0 | 2 => self.fma231(or2, xr, yr2, false)?,
            1 => {
                self.negate_inplace(or2)?;
                self.fma231(or2, xr, yr2, false)?;
            }
            _ => {
                let xr = self.writable(xr)?;
                self.negate_inplace(xr)?;
                self.fma231(or2, xr, yr2, false)?;
                self.release(xr);
            }
        }
        self.release(xr);
        self.release(yr2);
        Ok(Some((or2, Ty::F)))
    }

    fn eval_f64_arg(&mut self, args: &[IrExpr], i: usize) -> Result<(usize, Ty), String> {
        let e = args.get(i).ok_or("call args")?;
        let v = self.eval(e)?;
        self.to_f64(v)
    }

    fn call_apply(&mut self, func: u8, args: &[IrExpr]) -> Result<(usize, Ty), String> {
        match func {
            0 if crate::fastmath_enabled() => {
                let v = self.eval_f64_arg(args, 0)?;
                let v = (self.writable(v.0)?, v.1);
                self.exp_pd(v.0)?;
                Ok((v.0, Ty::F))
            }
            3 => {
                let v = self.eval_f64_arg(args, 0)?;
                let v = (self.writable(v.0)?, v.1);
                self.sqrt_pd(v.0, v.0)?;
                Ok((v.0, Ty::F))
            }
            13 => {
                let v = self.eval_f64_arg(args, 0)?;
                let v = (self.writable(v.0)?, v.1);
                let t = self.alloc()?;
                self.const_i64(t, 0x7fff_ffff_ffff_ffff)?;
                self.and_pd(v.0, v.0, t)?;
                self.release(t);
                Ok((v.0, Ty::F))
            }
            16 => {
                // int(x): truncating f64->i64 with saturation, mirroring
                // Cranelift fcvt_to_sint_sat (clamp then convert, as in
                // the timestep arm below).
                let v = self.eval_f64_arg(args, 0)?;
                let v = (self.writable(v.0)?, v.1);
                let lo = self.alloc_const_f64(-9223372036854775808.0)?;
                self.max_pd(v.0, v.0, lo)?;
                self.release(lo);
                let hi = self.alloc_const_f64(9223372036854774784.0)?;
                self.min_pd(v.0, v.0, hi)?;
                self.release(hi);
                self.cvt_pd2q(v.0)?;
                Ok((v.0, Ty::I))
            }
            17 | 18 => {
                let v = self.eval_f64_arg(args, 0)?;
                let v = (self.writable(v.0)?, v.1);
                self.round_pd(v.0, v.0, if func == 17 { 2 } else { 1 })?;
                Ok((v.0, Ty::F))
            }
            19 => {
                // timestep(t, dt) = int((t + 1e-3*dt) / dt). The
                // Cranelift path saturates; truncating converts are
                // identical for the sane time indices produced here.
                let t = self.eval_f64_arg(args, 0)?;
                let t = (self.writable(t.0)?, t.1);
                let dt = self.eval_f64_arg(args, 1)?;
                let c = self.alloc()?;
                self.const_f64(c, 1e-3)?;
                self.mul_pd(c, c, dt.0)?;
                self.add_pd(t.0, t.0, c)?;
                self.release(c);
                if crate::fastmath_enabled() {
                    // Fast-math: (t + eps) * recip(dt) with the scalar
                    // reciprocal formed once per chunk iteration
                    // (dt is a broadcast scalar; lane 0 holds it).
                    // divpd throughput dominates this arm otherwise.
                    let dtw = self.writable(dt.0)?;
                    let fscr = (self.slots.len() * self.lanes * 8) as i64;
                    self.store_vec(r12 + fscr, dtw)?;
                    cv(self.asm.mov(rax, r12 + fscr))?;
                    let tt = self.alloc_xmm()?;
                    cv(self.asm.vmovq(xr(tt), rax))?;
                    let one = self.alloc_xmm()?;
                    self.const_f64(one, 1.0)?;
                    // tt = 1.0 / dt (dest, src1=one, src2=dt).
                    cv(self.asm.vdivsd(xr(tt), xr(one), xr(tt)))?;
                    self.release(one);
                    if self.avx512 {
                        cv(self.asm.vbroadcastsd(zr(dtw), xr(tt)))?;
                    } else {
                        cv(self.asm.vbroadcastsd(yr(dtw), xr(tt)))?;
                    }
                    self.release(tt);
                    self.mul_pd(t.0, t.0, dtw)?;
                    self.release(dt.0);
                    if dtw != dt.0 {
                        self.release(dtw);
                    }
                } else {
                    self.div_pd(t.0, t.0, dt.0)?;
                    self.release(dt.0);
                }
                // Saturate like Cranelift's fcvt_to_sint_sat: clamp
                // to [-2^63, 2^63-1024] (largest double below 2^63)
                // so inf/huge quotients convert instead of yielding
                // the indefinite INT64_MIN.
                let lo = self.alloc()?;
                self.const_f64(lo, -9223372036854775808.0)?;
                self.max_pd(t.0, t.0, lo)?;
                self.release(lo);
                let hi = self.alloc()?;
                self.const_f64(hi, 9223372036854774784.0)?;
                self.min_pd(t.0, t.0, hi)?;
                self.release(hi);
                if self.avx512 && self.has_dq {
                    cv(self.asm.vcvttpd2qq(zr(t.0), zr(t.0)))?;
                } else if self.avx512 && !self.has_dq {
                    return Err("avx512dq timestep".into());
                } else {
                    let fscr = (self.slots.len() * self.lanes * 8) as i64;
                    let iscr = ((self.slots.len() + 1) * self.lanes * 8) as i64;
                    self.store_vec(r12 + fscr, t.0)?;
                    for k in 0..self.lanes {
                        cv(self.asm.vcvttsd2si(rax, r12 + fscr + (k * 8) as i64))?;
                        cv(self.asm.mov(r13 + iscr + (k * 8) as i64, rax))?;
                    }
                    self.load_vec(t.0, r13 + iscr)?;
                }
                Ok((t.0, Ty::I))
            }
            15 => {
                let a = self.eval_f64_arg(args, 0)?;
                let a = (self.writable(a.0)?, a.1);
                let lo = self.eval_f64_arg(args, 1)?;
                let hi = self.eval_f64_arg(args, 2)?;
                let t = self.alloc()?;
                self.cmp_pd(t, a.0, lo.0, 1)?;
                self.blend_pd(a.0, a.0, lo.0, t)?;
                self.cmp_pd(t, hi.0, a.0, 1)?;
                self.blend_pd(a.0, a.0, hi.0, t)?;
                self.release(t);
                self.release(lo.0);
                self.release(hi.0);
                Ok((a.0, Ty::F))
            }
            _ => Err(format!("avx call func={func}")),
        }
    }

    fn eval(&mut self, e: &IrExpr) -> Result<(usize, Ty), String> {
        Ok(match e {
            IrExpr::ConstF(x) => {
                if let Some(r) = self.const_reg(ConstKey::F(x.to_bits())) {
                    (r, Ty::F)
                } else {
                    let r = self.alloc()?;
                    self.const_f64(r, *x)?;
                    (r, Ty::F)
                }
            }
            IrExpr::ConstI(v) => {
                if let Some(r) = self.const_reg(ConstKey::I(*v)) {
                    (r, Ty::I)
                } else {
                    let r = self.alloc()?;
                    self.const_i64(r, *v)?;
                    (r, Ty::I)
                }
            }
            IrExpr::ConstB(b) => {
                let v = if *b { 1 } else { 0 };
                if let Some(r) = self.const_reg(ConstKey::I(v)) {
                    (r, Ty::B)
                } else {
                    let r = self.alloc()?;
                    self.const_i64(r, v)?;
                    (r, Ty::B)
                }
            }
            IrExpr::Load(slot) => self.load_slot(*slot)?,
            IrExpr::LoadIndex => {
                // Build [idx, idx+1, ...) in the second scratch slot
                // of itemps, then vector-load it (vpinsrq has no
                // ymm/zmm form in iced code_asm).
                let r = self.alloc()?;
                let scratch = ((self.slots.len() + 1) * self.lanes * 8) as i64;
                for k in 0..self.lanes {
                    cv(self.asm.lea(rax, rsi + k as i64))?;
                    cv(self.asm.mov(r13 + scratch + (k * 8) as i64, rax))?;
                }
                self.load_vec(r, r13 + scratch)?;
                (r, Ty::I)
            }
            IrExpr::BinOp { op, a, b } => {
                if *op == Arith::Div && crate::fastmath_enabled() {
                    // Fast-math only: x / const -> x * (1/const). A zmm
                    // divpd costs ~4-8x a mulpd; default (-ffast-math)
                    // Cython makes the same substitution. ~1 ulp diff.
                    let recip = match b.as_ref() {
                        IrExpr::ConstF(c) if *c != 0.0 && c.is_finite() => Some(1.0 / *c),
                        IrExpr::ConstI(v) if *v != 0 => Some(1.0 / *v as f64),
                        _ => None,
                    };
                    if let Some(rc) = recip {
                        let av = self.eval(a)?;
                        let (ar, _) = self.to_f64(av)?;
                        let cr = self.alloc_const_f64(rc)?;
                        let ar = self.writable(ar)?;
                        self.mul_pd(ar, ar, cr)?;
                        self.release(cr);
                        (ar, Ty::F)
                    } else {
                        let av = self.eval(a)?;
                        let bv = self.eval(b)?;
                        self.apply_binop(*op, av, bv)?
                    }
                } else if *op == Arith::Pow && crate::fastmath_enabled() {
                    // Fast-math only: constant integer exponents via
                    // repeated multiplication. Strict mode declines
                    // (libm pow bits are preserved through Cranelift);
                    // mul chains differ from libm pow by <= ~2 ulp.
                    if let Some(r) = self.eval_pow_const(a, b)? {
                        r
                    } else {
                        let av = self.eval(a)?;
                        let bv = self.eval(b)?;
                        self.apply_binop(*op, av, bv)?
                    }
                } else if fma_enabled() && matches!(*op, Arith::Add | Arith::Sub) {
                    if let Some(r) = self.eval_fma(*op, a, b)? {
                        r
                    } else {
                        let av = self.eval(a)?;
                        let bv = self.eval(b)?;
                        self.apply_binop(*op, av, bv)?
                    }
                } else {
                    let av = self.eval(a)?;
                    let bv = self.eval(b)?;
                    self.apply_binop(*op, av, bv)?
                }
            }
            IrExpr::Cmp { op, a, b } => {
                let av = self.eval(a)?;
                let bv = self.eval(b)?;
                self.cmp_apply(*op, av, bv)?
            }
            IrExpr::Band(vals) => {
                let mut acc: Option<(usize, Ty)> = None;
                for v in vals {
                    let ev = self.eval(v)?;
                    if ev.1 == Ty::F {
                        return Err("avx band float".into());
                    }
                    acc = Some(match acc {
                        None => ev,
                        Some((ar, _)) => {
                            let ar = self.writable(ar)?;
                            self.and_q(ar, ar, ev.0)?;
                            self.release(ev.0);
                            (ar, Ty::B)
                        }
                    });
                }
                acc.ok_or("avx empty band")?
            }
            IrExpr::Bor(vals) => {
                let mut acc: Option<(usize, Ty)> = None;
                for v in vals {
                    let ev = self.eval(v)?;
                    if ev.1 == Ty::F {
                        return Err("avx bor float".into());
                    }
                    acc = Some(match acc {
                        None => ev,
                        Some((ar, _)) => {
                            let ar = self.writable(ar)?;
                            self.or_q(ar, ar, ev.0)?;
                            self.release(ev.0);
                            (ar, Ty::B)
                        }
                    });
                }
                acc.ok_or("avx empty bor")?
            }
            IrExpr::Select { c, a, b } => {
                let cvv = self.eval(c)?;
                let av = self.eval(a)?;
                let bv = self.eval(b)?;
                self.select_apply(cvv, av, bv)?
            }
            IrExpr::Neg(x) => {
                let v = self.eval(x)?;
                let v = (self.writable(v.0)?, v.1);
                if v.1 == Ty::F {
                    self.negate_inplace(v.0)?;
                    (v.0, Ty::F)
                } else {
                    let t = self.alloc()?;
                    self.zero_reg(t)?;
                    self.sub_q(v.0, t, v.0)?;
                    self.release(t);
                    (v.0, Ty::I)
                }
            }
            IrExpr::Not(x) => {
                let v = self.eval(x)?;
                let v = (self.writable(v.0)?, v.1);
                match v.1 {
                    Ty::B => {
                        let t = self.ones_reg()?;
                        self.xor_q(v.0, v.0, t)?;
                        self.release(t);
                        self.band_one(v.0)?;
                        (v.0, Ty::B)
                    }
                    Ty::I => {
                        if self.avx512 {
                            let z = self.alloc()?;
                            self.zero_reg(z)?;
                            self.cmp_q_512(v.0, v.0, z, 0)?;
                            self.release(z);
                        } else {
                            let z = self.alloc()?;
                            self.zero_reg(z)?;
                            cv(self.asm.vpcmpeqq(yr(v.0), yr(v.0), yr(z)))?;
                            self.release(z);
                        }
                        self.band_one(v.0)?;
                        (v.0, Ty::B)
                    }
                    Ty::F => return Err("avx not float".into()),
                }
            }
            IrExpr::Call { func, args } => self.call_apply(*func, args)?,
            IrExpr::CallTa { .. } => return Err("avx call_ta".into()),
        })
    }

    fn emit_stmt(&mut self, stmt: &IrStmt) -> ER {
        self.cache_boundary();
        match stmt {
            IrStmt::Assign { slot, value } => {
                let v = self.eval(value)?;
                self.store_slot(*slot, v)?;
                self.release(v.0);
                Ok(())
            }
            IrStmt::AssignCond { slot, cond_slot, value } => {
                let c = self.load_slot(*cond_slot)?;
                if c.1 != Ty::B {
                    return Err("avx cond not bool".into());
                }
                let cur = self.load_slot(*slot)?;
                let v = self.eval(value)?;
                let r = self.select_apply(c, v, cur)?;
                self.store_slot(*slot, r)?;
                self.release(r.0);
                Ok(())
            }
            IrStmt::StoreOp { slot, op, value } => {
                let cur = self.load_slot(*slot)?;
                let v = self.eval(value)?;
                let r = self.apply_binop(*op, cur, v)?;
                self.store_slot(*slot, r)?;
                self.release(r.0);
                Ok(())
            }
        }
    }
}

fn collect_consts(
    e: &IrExpr,
    slots: &[Slot],
    temp_types: &[Option<Ty>],
    stored_temps: &std::collections::HashSet<usize>,
    out: &mut Vec<ConstKey>,
) {
    fn push(out: &mut Vec<ConstKey>, k: ConstKey) {
        if !out.contains(&k) {
            out.push(k);
        }
    }
    match e {
        IrExpr::ConstF(x) => push(out, ConstKey::F(x.to_bits())),
        IrExpr::ConstI(v) => push(out, ConstKey::I(*v)),
        IrExpr::ConstB(b) => push(out, ConstKey::I(if *b { 1 } else { 0 })),
        IrExpr::Load(slot) => match &slots[*slot] {
            Slot::Const(crate::Value::F(x)) => push(out, ConstKey::F(x.to_bits())),
            Slot::Const(crate::Value::I(v)) => push(out, ConstKey::I(*v)),
            Slot::Const(crate::Value::B(b)) => push(out, ConstKey::I(if *b { 1 } else { 0 })),
            Slot::ScalarArray { dtype, .. } => {
                if matches!(dtype, DType::F64 | DType::I64 | DType::U64 | DType::Bool) {
                    push(out, ConstKey::Scalar(*slot));
                }
            }
            Slot::Temp => {
                // Invariant temp (never stored by the vector
                // program): hoist its broadcast-loaded value.
                if !stored_temps.contains(slot) && temp_types[*slot].is_some() {
                    push(out, ConstKey::Temp(*slot));
                }
            }
            _ => {}
        },
        IrExpr::BinOp { a, b, .. } | IrExpr::Cmp { a, b, .. } => {
            collect_consts(a, slots, temp_types, stored_temps, out);
            collect_consts(b, slots, temp_types, stored_temps, out);
        }
        IrExpr::Band(vs) | IrExpr::Bor(vs) => {
            for v in vs {
                collect_consts(v, slots, temp_types, stored_temps, out);
            }
        }
        IrExpr::Select { c, a, b } => {
            collect_consts(c, slots, temp_types, stored_temps, out);
            collect_consts(a, slots, temp_types, stored_temps, out);
            collect_consts(b, slots, temp_types, stored_temps, out);
        }
        IrExpr::Neg(x) | IrExpr::Not(x) => collect_consts(x, slots, temp_types, stored_temps, out),
        IrExpr::Call { args, .. } => {
            for a in args {
                collect_consts(a, slots, temp_types, stored_temps, out);
            }
        }
        IrExpr::LoadIndex | IrExpr::CallTa { .. } => {}
    }
}

fn collect_stmt_consts(
    s: &IrStmt,
    slots: &[Slot],
    temp_types: &[Option<Ty>],
    stored_temps: &std::collections::HashSet<usize>,
    out: &mut Vec<ConstKey>,
) {
    match s {
        IrStmt::Assign { value, .. } => collect_consts(value, slots, temp_types, stored_temps, out),
        IrStmt::AssignCond { value, .. } => {
            collect_consts(value, slots, temp_types, stored_temps, out)
        }
        IrStmt::StoreOp { value, .. } => collect_consts(value, slots, temp_types, stored_temps, out),
    }
}

fn stmt_target(s: &IrStmt) -> usize {
    match s {
        IrStmt::Assign { slot, .. } => *slot,
        IrStmt::AssignCond { slot, .. } => *slot,
        IrStmt::StoreOp { slot, .. } => *slot,
    }
}

fn count_array_accesses(e: &IrExpr, slots: &[Slot], counts: &mut std::collections::HashMap<usize, usize>) {
    match e {
        IrExpr::Load(slot) => {
            if matches!(slots[*slot], Slot::Array { .. }) {
                *counts.entry(*slot).or_insert(0) += 1;
            }
        }
        IrExpr::BinOp { a, b, .. } | IrExpr::Cmp { a, b, .. } => {
            count_array_accesses(a, slots, counts);
            count_array_accesses(b, slots, counts);
        }
        IrExpr::Band(vs) | IrExpr::Bor(vs) => {
            for v in vs {
                count_array_accesses(v, slots, counts);
            }
        }
        IrExpr::Select { c, a, b } => {
            count_array_accesses(c, slots, counts);
            count_array_accesses(a, slots, counts);
            count_array_accesses(b, slots, counts);
        }
        IrExpr::Neg(x) | IrExpr::Not(x) => count_array_accesses(x, slots, counts),
        IrExpr::Call { args, .. } => {
            for a in args {
                count_array_accesses(a, slots, counts);
            }
        }
        _ => {}
    }
}

fn compile_inner(e: &mut Emit, stmts: &[IrStmt]) -> Result<(), String> {
    let win = cfg!(target_os = "windows");
    // Parameter moves first (stack args are relative to entry rsp).
    // Kernel ABI order: len, slot_ptrs, ftemps, itemps, domain,
    // rand, mat_ptrs, pos_offset. Domain/rand/mat_ptrs unused here.
    if win {
        // At entry rsp points at the return address; shadow space
        // (32B) follows, then stack params 5..8 at +40/+48/+56/+64.
        // Stage stack params in caller-saved regs first: the pushes
        // below must save the CALLER's rbx/r12/r13/rsi, so no
        // callee-saved register may be assigned before them.
        cv(e.asm.mov(r11, rcx))?; // len
        cv(e.asm.mov(rax, r8))?; // ftemps (param 3) -> rax (staged)
        cv(e.asm.mov(rcx, r9))?; // itemps (param 4) -> rcx (staged)
        cv(e.asm.mov(r9, rsp + 64))?; // pos_offset (param 8)
        // Frame + save callee-saved vector regs xmm6..xmm15.
        // 680 keeps rsp 16B-aligned at the body (entry rsp is 8 mod 16;
        // 680 + 4 pushes are both 0 mod 16 after this), as Win64
        // requires before outgoing calls (e.g. libm exp).
        cv(e.asm.sub(rsp, 680))?;
        for k in 0..10usize {
            let off = (k * 64) as i64;
            if e.avx512 {
                cv(e.asm.vmovups(rsp + off, zr(6 + k)))?;
            } else {
                cv(e.asm.vmovups(rsp + off, yr(6 + k)))?;
            }
        }
        cv(e.asm.push(rbx))?;
        cv(e.asm.push(r12))?;
        cv(e.asm.push(r13))?;
        cv(e.asm.push(rsi))?;
        cv(e.asm.mov(r12, rax))?; // ftemps
        cv(e.asm.mov(r13, rcx))?; // itemps
        cv(e.asm.mov(rbx, rdx))?; // slot_ptrs
    } else {
        // Stack params sit above the return address: mat_ptrs at
        // [rsp+8], pos_offset at [rsp+16]. Read offset before the
        // pushes move rsp; assign callee-saved regs only after.
        cv(e.asm.mov(r9, rsp + 16))?; // pos_offset
        cv(e.asm.push(rbx))?;
        cv(e.asm.push(r12))?;
        cv(e.asm.push(r13))?;
        cv(e.asm.push(rsi))?;
        cv(e.asm.mov(r13, rcx))?; // itemps
        cv(e.asm.mov(r12, rdx))?; // ftemps
        cv(e.asm.mov(rbx, rsi))?; // slot_ptrs
        cv(e.asm.mov(r11, rdi))?; // len
        // mat_ptrs was at [rsp+8] at entry; 4 pushes moved rsp by 32.
        cv(e.asm.mov(rdx, rsp + 40))?;
        if let Some(d) = e.direct {
            // Direct emission state: r14 = ev_ptr, r15 = count
            // (loaded from the count slot, stored back at exit).
            cv(e.asm.push(r14))?;
            cv(e.asm.push(r15))?;
            let base = (e.slots.len() * 8) as i64;
            cv(e.asm.mov(r14, rdx + base))?;
            cv(e.asm.mov(rax, rdx + base + 8))?;
            if d.ev_es == 4 {
                cv(e.asm.mov(r15d, dword_ptr(rax)))?;
            } else {
                cv(e.asm.mov(r15, rax + 0))?;
            }
        }
    }
    let mut top = e.asm.create_label();
    let mut exit = e.asm.create_label();
    e.emit_consts()?;
    cv(e.asm.xor(r10, r10))?;
    cv(e.asm.cmp(r11, 0))?;
    cv(e.asm.jle(exit))?;
    cv(e.asm.set_label(&mut top))?;
    cv(e.asm.lea(rsi, r10 + r9))?;
    // Cached values are per-iteration (array loads depend on rsi);
    // temp persistence only spans statements within the iteration.
    e.cache_clear();
    for stmt in stmts {
        e.emit_stmt(stmt)?;
    }
    cv(e.asm.add(r10, e.lanes as i32))?;
    cv(e.asm.cmp(r10, r11))?;
    cv(e.asm.jl(top))?;
    cv(e.asm.set_label(&mut exit))?;
    cv(e.asm.vzeroupper())?;
    if !win {
        if let Some(d) = e.direct {
            let base = (e.slots.len() * 8) as i64;
            cv(e.asm.mov(rax, rdx + base + 8))?;
            if d.ev_es == 4 {
                cv(e.asm.mov(dword_ptr(rax), r15d))?;
            } else {
                cv(e.asm.mov(rax + 0, r15))?;
            }
            cv(e.asm.pop(r15))?;
            cv(e.asm.pop(r14))?;
        }
    }
    cv(e.asm.pop(rsi))?;
    cv(e.asm.pop(r13))?;
    cv(e.asm.pop(r12))?;
    cv(e.asm.pop(rbx))?;
    if win {
        for k in 0..10usize {
            let off = (k * 64) as i64;
            if e.avx512 {
                cv(e.asm.vmovups(zr(6 + k), rsp + off))?;
            } else {
                cv(e.asm.vmovups(yr(6 + k), rsp + off))?;
            }
        }
        cv(e.asm.add(rsp, 680))?;
    }
    cv(e.asm.ret())
}

pub fn compile_avx(
    stmts: &[IrStmt],
    slots: &[Slot],
    temp_types: &[Option<Ty>],
    mat_dtypes: &[Option<crate::DType>],
    direct: Option<DirectInfo>,
    temp_persist: bool,
) -> Option<AvxKernel> {
    if direct.is_some() && cfg!(target_os = "windows") {
        // Direct emission needs mat_ptrs staged in rdx (SysV only);
        // Windows already declines materialized temps below.
        return None;
    }
    if mat_dtypes.iter().any(|m| m.is_some()) {
        // Materialized temps (e.g. the threshold template's _cond
        // scratch) are supported on SysV targets for the common
        // dtypes (buffer store + mat-array store, mirroring the
        // Cranelift path). Windows declines: its mat_ptrs stack slot
        // is not staged into a register.
        let supported = !cfg!(target_os = "windows")
            && mat_dtypes.iter().flatten().all(|d| {
                matches!(
                    d,
                    crate::DType::F64 | crate::DType::I64 | crate::DType::U64 | crate::DType::Bool
                )
            });
        if !supported {
            if std::env::var_os("BRIAN_RUST_JIT_DEBUG").is_some() {
                eprintln!("brian2-rustrt: AVX declined: materialized temps");
            }
            return None;
        }
    }
    let cpu = match detect() {
        Some(c) => c,
        None => {
            if std::env::var_os("BRIAN_RUST_JIT_DEBUG").is_some() {
                eprintln!("brian2-rustrt: AVX declined: cpu detect");
            }
            return None;
        }
    };
    let nregs = if cpu.avx512 { 32 } else { 16 };
    // Hoist loop-invariant constants/scalars/temps into reserved
    // regs (highest indices; allocator keeps the low ones).
    let mut stored_temps: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut counts: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for s in stmts {
        let t = stmt_target(s);
        match &slots[t] {
            Slot::Temp => {
                stored_temps.insert(t);
            }
            Slot::Array { .. } => {
                *counts.entry(t).or_insert(0) += 1;
            }
            _ => {}
        }
        match s {
            IrStmt::Assign { value, .. } => count_array_accesses(value, slots, &mut counts),
            IrStmt::AssignCond { slot, cond_slot, value } => {
                if matches!(slots[*cond_slot], Slot::Array { .. }) {
                    *counts.entry(*cond_slot).or_insert(0) += 1;
                }
                let _ = slot;
                count_array_accesses(value, slots, &mut counts);
            }
            IrStmt::StoreOp { value, .. } => count_array_accesses(value, slots, &mut counts),
        }
    }
    let mut keys: Vec<ConstKey> = Vec::new();
    for s in stmts {
        collect_stmt_consts(s, slots, temp_types, &stored_temps, &mut keys);
    }
    // Pin the most-accessed array slot pointer in r8 (>=2 accesses).
    let pinned_slot = counts
        .iter()
        .filter(|(_, &c)| c >= 2)
        .max_by_key(|(&slot, &c)| (c, std::cmp::Reverse(slot)))
        .map(|(&slot, _)| slot);
    let cap = if cpu.avx512 { 12 } else { 6 };
    let mut const_regs: std::collections::HashMap<ConstKey, usize> =
        std::collections::HashMap::new();
    let mut reserved: Vec<usize> = Vec::new();
    for (i, k) in keys.iter().take(cap).enumerate() {
        let reg = nregs - 1 - i;
        const_regs.insert(*k, reg);
        reserved.push(reg);
    }
    let mut e = Emit {
        asm: CodeAssembler::new(64).ok()?,
        lanes: cpu.lanes,
        avx512: cpu.avx512,
        has_dq: cpu.has_dq,
        direct,
        slots,
        temp_tys: temp_types.to_vec(),
        mat_dtypes: mat_dtypes.to_vec(),
        free: (0..nregs).rev().filter(|r| !reserved.contains(r)).collect(),
        const_regs,
        pinned_slot,
        cache: std::collections::HashMap::new(),
        temp_persist,
    };
    if let Err(err) = compile_inner(&mut e, stmts) {
        if std::env::var_os("BRIAN_RUST_JIT_DEBUG").is_some() {
            eprintln!("brian2-rustrt: AVX declined: {err}");
        }
        return None;
    }
    let bytes = match e.asm.assemble(0) {
        Ok(b) => {
            if let Ok(p) = std::env::var("BRIAN_RUST_DUMP_AVX") {
                let _ = std::fs::write(format!("{p}.{}", b.len()), &b);
                eprintln!("brian2-rustrt: AVX dump {} bytes -> {}.{}", b.len(), p, b.len());
            }
            b
        }
        Err(err) => {
            if std::env::var_os("BRIAN_RUST_JIT_DEBUG").is_some() {
                eprintln!("brian2-rustrt: AVX declined: assemble {err:?}");
            }
            return None;
        }
    };
    let mut addr = None;
    ARENA.with(|a| {
        let mut a = a.borrow_mut();
        if let Some((at, chunk, cap)) = a.alloc(bytes.len()) {
            os_protect(chunk, cap, false);
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
            }
            os_protect(chunk, cap, true);
            addr = Some(at);
        }
    });
    addr.map(|addr| AvxKernel {
        addr,
        lanes: cpu.lanes,
    })
}
