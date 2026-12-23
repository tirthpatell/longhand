use super::{Kernel, Simd};
use std::arch::aarch64::*;

/// Only made inside `neon`, which needs the features its methods use.
#[derive(Clone, Copy)]
pub struct Neon(());
/// Only made inside `dotprod`.
#[derive(Clone, Copy)]
pub struct DotProd(());
/// Only made inside `i8mm`.
#[derive(Clone, Copy)]
pub struct I8mm(());

#[target_feature(enable = "neon")]
pub fn neon<K: Kernel>(k: K) -> K::Out {
    k.run(Neon(()))
}
#[target_feature(enable = "neon,dotprod")]
pub fn dotprod<K: Kernel>(k: K) -> K::Out {
    k.run(DotProd(()))
}
#[target_feature(enable = "neon,i8mm")]
pub fn i8mm<K: Kernel>(k: K) -> K::Out {
    k.run(I8mm(()))
}

/// Two registers of four lanes.
type F = (float32x4_t, float32x4_t);
type I = (int32x4_t, int32x4_t);

macro_rules! common {
    ($(fn $name:ident($($a:ident: $t:ty),*) $(-> $r:ty)? $body:block)*) => { $(
        #[inline(always)]
        fn $name(self, $($a: $t),*) $(-> $r)? {
            // SAFETY: `self` proves the CPU features; pointers come from references of exactly the accessed size.
            unsafe { $body }
        }
    )* };
}
macro_rules! shared_ops {
    () => {
        type F = F;
        type I = I;
        common! {
            fn splat(v: f32) -> F { (vdupq_n_f32(v), vdupq_n_f32(v)) }
            fn load(a: &[f32; 8]) -> F { (vld1q_f32(a.as_ptr()), vld1q_f32(a.as_ptr().add(4))) }
            fn store(a: &mut [f32; 8], v: F) {
                vst1q_f32(a.as_mut_ptr(), v.0);
                vst1q_f32(a.as_mut_ptr().add(4), v.1)
            }
            fn load_bf16(a: &[u16; 8]) -> F {
                let a = vld1q_u16(a.as_ptr());
                (vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(a))), vreinterpretq_f32_u32(vshll_high_n_u16::<16>(a)))
            }
            fn add(a: F, b: F) -> F { (vaddq_f32(a.0, b.0), vaddq_f32(a.1, b.1)) }
            fn sub(a: F, b: F) -> F { (vsubq_f32(a.0, b.0), vsubq_f32(a.1, b.1)) }
            fn mul(a: F, b: F) -> F { (vmulq_f32(a.0, b.0), vmulq_f32(a.1, b.1)) }
            fn div(a: F, b: F) -> F { (vdivq_f32(a.0, b.0), vdivq_f32(a.1, b.1)) }
            fn fma(a: F, b: F, c: F) -> F { (vfmaq_f32(c.0, a.0, b.0), vfmaq_f32(c.1, a.1, b.1)) }
            // `vminq` and `vmaxq` would hand on a NaN from either side.
            fn min(a: F, b: F) -> F { (vbslq_f32(vcltq_f32(a.0, b.0), a.0, b.0), vbslq_f32(vcltq_f32(a.1, b.1), a.1, b.1)) }
            fn max(a: F, b: F) -> F { (vbslq_f32(vcgtq_f32(a.0, b.0), a.0, b.0), vbslq_f32(vcgtq_f32(a.1, b.1), a.1, b.1)) }
            fn round(a: F) -> I { (round(a.0), round(a.1)) }
            fn to_f32(a: I) -> F { (vcvtq_f32_s32(a.0), vcvtq_f32_s32(a.1)) }
            fn isplat(v: i32) -> I { (vdupq_n_s32(v), vdupq_n_s32(v)) }
            fn iload(a: &[i32; 8]) -> I { (vld1q_s32(a.as_ptr()), vld1q_s32(a.as_ptr().add(4))) }
            fn iadd(a: I, b: I) -> I { (vaddq_s32(a.0, b.0), vaddq_s32(a.1, b.1)) }
            fn isub(a: I, b: I) -> I { (vsubq_s32(a.0, b.0), vsubq_s32(a.1, b.1)) }
            fn imul(a: I, b: I) -> I { (vmulq_s32(a.0, b.0), vmulq_s32(a.1, b.1)) }
            fn prefetch(line: &[i8; 64]) {
                std::arch::asm!("prfm pldl1keep, [{}]", in(reg) line.as_ptr(), options(nostack, preserves_flags, readonly))
            }
            fn pow2(n: I) -> F {
                let bias = vdupq_n_s32(127);
                let one = |n| vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(n, bias)));
                (one(n.0), one(n.1))
            }
            fn store_u8(out: &mut [u8; 32], v: [I; 4]) {
                let half = |a: I, b: I| {
                    let a = vcombine_u16(vqmovun_s32(a.0), vqmovun_s32(a.1));
                    let b = vcombine_u16(vqmovun_s32(b.0), vqmovun_s32(b.1));
                    vcombine_u8(vqmovn_u16(a), vqmovn_u16(b))
                };
                vst1q_u8(out.as_mut_ptr(), half(v[0], v[1]));
                vst1q_u8(out.as_mut_ptr().add(16), half(v[2], v[3]))
            }
        }
    };
}

/// `vcvtnq` alone gives 0 for NaN and the largest number beyond the range.
#[inline]
#[target_feature(enable = "neon")]
fn round(a: float32x4_t) -> int32x4_t {
    let fits = vcltq_f32(vabsq_f32(a), vdupq_n_f32(2147483648.0));
    vbslq_s32(fits, vcvtnq_s32_f32(a), vdupq_n_s32(i32::MIN))
}

macro_rules! dot {
    ($name:ident, $instruction:literal, $feature:literal, $a:ty) => {
        /// Rust has a function for this only in new versions, or not yet.
        #[inline]
        #[target_feature(enable = $feature)]
        fn $name(mut acc: int32x4_t, a: $a, b: int8x16_t) -> int32x4_t {
            // SAFETY: works on registers only, and the feature is there.
            unsafe {
                std::arch::asm!(concat!($instruction, " {acc:v}.4s, {a:v}.16b, {b:v}.16b"), acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b,
                    options(pure, nomem, nostack, preserves_flags));
            }
            acc
        }
    };
}
dot!(sdot, "sdot", "neon,dotprod", int8x16_t);
dot!(usdot, "usdot", "neon,i8mm", uint8x16_t);

impl Simd for Neon {
    shared_ops!();
    common! {
        fn dot4(acc: I, quad: [u8; 4], b: &[i8; 32]) -> I {
            let a = vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(u32::from_le_bytes(quad) as u64 * 0x1_0000_0001)));
            let sum = |acc, b: int8x16_t| {
                let (low, high) = (vmovl_s8(vget_low_s8(b)), vmovl_high_s8(b));
                let two = |b: int16x8_t| vpaddq_s32(vmull_s16(vget_low_s16(b), vget_low_s16(a)), vmull_high_s16(b, a));
                vaddq_s32(acc, vpaddq_s32(two(low), two(high)))
            };
            (sum(acc.0, vld1q_s8(b.as_ptr())), sum(acc.1, vld1q_s8(b.as_ptr().add(16))))
        }
    }
}

impl Simd for DotProd {
    const LESS: i32 = 128;
    shared_ops!();
    common! {
        fn dot4(acc: I, quad: [u8; 4], b: &[i8; 32]) -> I {
            let a = vreinterpretq_s8_u32(vdupq_n_u32(u32::from_le_bytes(quad) ^ 0x8080_8080));
            (sdot(acc.0, a, vld1q_s8(b.as_ptr())), sdot(acc.1, a, vld1q_s8(b.as_ptr().add(16))))
        }
    }
}

impl Simd for I8mm {
    shared_ops!();
    common! {
        fn dot4(acc: I, quad: [u8; 4], b: &[i8; 32]) -> I {
            let a = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes(quad)));
            (usdot(acc.0, a, vld1q_s8(b.as_ptr())), usdot(acc.1, a, vld1q_s8(b.as_ptr().add(16))))
        }
    }
}
