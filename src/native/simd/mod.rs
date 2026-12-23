#[cfg(target_arch = "aarch64")]
mod arm;
#[cfg(target_arch = "x86_64")]
mod x86;

#[cfg(target_arch = "aarch64")]
use std::arch::is_aarch64_feature_detected;
use std::array::from_fn;

/// Eight-lane operations. Every implementation gives the same bits: `fma` rounds once, `round` goes to nearest even,
/// and `dot4` is exact but for `LESS`, so kernels written against this trait do not depend on the CPU.
pub trait Simd: Copy {
    type F: Copy;
    type I: Copy;
    /// What `dot4` takes off each byte of `quad` first, for CPUs that only multiply signed bytes. The caller makes up for it.
    const LESS: i32 = 0;
    fn splat(self, v: f32) -> Self::F;
    fn load(self, a: &[f32; 8]) -> Self::F;
    fn store(self, a: &mut [f32; 8], v: Self::F);
    /// Brain floats are the upper halves of `f32`.
    fn load_bf16(self, a: &[u16; 8]) -> Self::F;
    fn add(self, a: Self::F, b: Self::F) -> Self::F;
    fn sub(self, a: Self::F, b: Self::F) -> Self::F;
    fn mul(self, a: Self::F, b: Self::F) -> Self::F;
    fn div(self, a: Self::F, b: Self::F) -> Self::F;
    /// `a * b + c` with a single rounding.
    fn fma(self, a: Self::F, b: Self::F, c: Self::F) -> Self::F;
    /// `if a < b { a } else { b }`, so a NaN in `a` yields `b`.
    fn min(self, a: Self::F, b: Self::F) -> Self::F;
    /// `if a > b { a } else { b }`, so a NaN in `a` yields `b`.
    fn max(self, a: Self::F, b: Self::F) -> Self::F;
    /// Nearest even; NaN and out of range become `i32::MIN`.
    fn round(self, a: Self::F) -> Self::I;
    fn to_f32(self, a: Self::I) -> Self::F;
    fn isplat(self, v: i32) -> Self::I;
    fn iload(self, a: &[i32; 8]) -> Self::I;
    fn iadd(self, a: Self::I, b: Self::I) -> Self::I;
    fn isub(self, a: Self::I, b: Self::I) -> Self::I;
    fn imul(self, a: Self::I, b: Self::I) -> Self::I;
    /// `2^n` for `n` in -126..=127.
    fn pow2(self, n: Self::I) -> Self::F;
    /// Adds `a[0]*b[4i] + a[1]*b[4i+1] + a[2]*b[4i+2] + a[3]*b[4i+3]` to lane `i`; `a` are the unsigned bytes of `quad`.
    fn dot4(self, acc: Self::I, quad: [u8; 4], b: &[i8; 32]) -> Self::I;
    /// Lanes clamped to 0..=255.
    fn store_u8(self, out: &mut [u8; 32], v: [Self::I; 4]);
    /// A hint that this cache line is needed soon.
    fn prefetch(self, line: &[i8; 64]);
}

/// Work that can run at any CPU level; `run` must be `#[inline(always)]` so it is compiled with the level's features.
pub trait Kernel {
    type Out;
    fn run<S: Simd>(self, s: S) -> Self::Out;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Plain,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    #[cfg(target_arch = "x86_64")]
    AvxVnni,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "aarch64")]
    DotProd,
    #[cfg(target_arch = "aarch64")]
    I8mm,
}

/// A CPU level this machine is known to support.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Isa(Level);

impl Isa {
    pub const PLAIN: Isa = Isa(Level::Plain);

    /// Every level this CPU supports, slowest first.
    pub fn available() -> Vec<Isa> {
        #[allow(unused_mut)]
        let mut v = vec![Isa::PLAIN];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            v.push(Isa(Level::Avx2));
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512vnni") {
                v.push(Isa(Level::Avx512Vnni));
            }
            if is_x86_feature_detected!("avxvnni") {
                v.push(Isa(Level::AvxVnni));
            }
        }
        #[cfg(target_arch = "aarch64")]
        if is_aarch64_feature_detected!("neon") {
            v.push(Isa(Level::Neon));
            if is_aarch64_feature_detected!("dotprod") {
                v.push(Isa(Level::DotProd));
            }
            if is_aarch64_feature_detected!("i8mm") {
                v.push(Isa(Level::I8mm));
            }
        }
        v
    }

    pub fn name(self) -> &'static str {
        match self.0 {
            Level::Plain => "plain",
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => "avx2",
            #[cfg(target_arch = "x86_64")]
            Level::Avx512Vnni => "avx512vnni",
            #[cfg(target_arch = "x86_64")]
            Level::AvxVnni => "avxvnni",
            #[cfg(target_arch = "aarch64")]
            Level::Neon => "neon",
            #[cfg(target_arch = "aarch64")]
            Level::DotProd => "dotprod",
            #[cfg(target_arch = "aarch64")]
            Level::I8mm => "i8mm",
        }
    }

    #[inline]
    pub fn run<K: Kernel>(self, k: K) -> K::Out {
        // SAFETY: a level only exists after `available` found all of its features.
        match self.0 {
            Level::Plain => k.run(Plain),
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => unsafe { x86::avx2(k) },
            #[cfg(target_arch = "x86_64")]
            Level::Avx512Vnni => unsafe { x86::avx512vnni(k) },
            #[cfg(target_arch = "x86_64")]
            Level::AvxVnni => unsafe { x86::avxvnni(k) },
            #[cfg(target_arch = "aarch64")]
            Level::Neon => unsafe { arm::neon(k) },
            #[cfg(target_arch = "aarch64")]
            Level::DotProd => unsafe { arm::dotprod(k) },
            #[cfg(target_arch = "aarch64")]
            Level::I8mm => unsafe { arm::i8mm(k) },
        }
    }
}

#[derive(Clone, Copy)]
pub struct Plain;

/// Fused multiply-add through `f64`: the product is exact there, and rounding the sum to odd avoids rounding twice.
#[inline(always)]
fn fma32(a: f32, b: f32, c: f32) -> f32 {
    let p = a as f64 * b as f64;
    let c = c as f64;
    let s = p + c;
    let t = s - p;
    let err = (p - (s - t)) + (c - t);
    let bits = s.to_bits();
    let inexact = err != 0.0 && bits & 1 == 0 && s.is_finite();
    let toward = if (err > 0.0) == (s > 0.0) { 1i64 } else { -1 };
    let odd = bits.wrapping_add_signed(if inexact { toward } else { 0 });
    f64::from_bits(odd) as f32
}

impl Simd for Plain {
    type F = [f32; 8];
    type I = [i32; 8];
    #[inline(always)]
    fn splat(self, v: f32) -> [f32; 8] {
        [v; 8]
    }
    #[inline(always)]
    fn load(self, a: &[f32; 8]) -> [f32; 8] {
        *a
    }
    #[inline(always)]
    fn store(self, a: &mut [f32; 8], v: [f32; 8]) {
        *a = v;
    }
    #[inline(always)]
    fn load_bf16(self, a: &[u16; 8]) -> [f32; 8] {
        a.map(|h| f32::from_bits((h as u32) << 16))
    }
    #[inline(always)]
    fn add(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        from_fn(|i| a[i] + b[i])
    }
    #[inline(always)]
    fn sub(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        from_fn(|i| a[i] - b[i])
    }
    #[inline(always)]
    fn mul(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        from_fn(|i| a[i] * b[i])
    }
    #[inline(always)]
    fn div(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        from_fn(|i| a[i] / b[i])
    }
    #[inline(always)]
    fn fma(self, a: [f32; 8], b: [f32; 8], c: [f32; 8]) -> [f32; 8] {
        from_fn(|i| fma32(a[i], b[i], c[i]))
    }
    #[inline(always)]
    fn min(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        from_fn(|i| if a[i] < b[i] { a[i] } else { b[i] })
    }
    #[inline(always)]
    fn max(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        from_fn(|i| if a[i] > b[i] { a[i] } else { b[i] })
    }
    #[inline(always)]
    fn round(self, a: [f32; 8]) -> [i32; 8] {
        a.map(|v| if (-2147483648.0..2147483648.0).contains(&v) { v.round_ties_even() as i32 } else { i32::MIN })
    }
    #[inline(always)]
    fn to_f32(self, a: [i32; 8]) -> [f32; 8] {
        a.map(|v| v as f32)
    }
    #[inline(always)]
    fn isplat(self, v: i32) -> [i32; 8] {
        [v; 8]
    }
    #[inline(always)]
    fn iload(self, a: &[i32; 8]) -> [i32; 8] {
        *a
    }
    #[inline(always)]
    fn iadd(self, a: [i32; 8], b: [i32; 8]) -> [i32; 8] {
        from_fn(|i| a[i].wrapping_add(b[i]))
    }
    #[inline(always)]
    fn isub(self, a: [i32; 8], b: [i32; 8]) -> [i32; 8] {
        from_fn(|i| a[i].wrapping_sub(b[i]))
    }
    #[inline(always)]
    fn imul(self, a: [i32; 8], b: [i32; 8]) -> [i32; 8] {
        from_fn(|i| a[i].wrapping_mul(b[i]))
    }
    #[inline(always)]
    fn pow2(self, n: [i32; 8]) -> [f32; 8] {
        n.map(|v| f32::from_bits((v.wrapping_add(127) as u32) << 23))
    }
    #[inline(always)]
    fn dot4(self, acc: [i32; 8], q: [u8; 4], b: &[i8; 32]) -> [i32; 8] {
        from_fn(|i| (0..4).fold(acc[i], |s, j| s.wrapping_add(q[j] as i32 * b[4 * i + j] as i32)))
    }
    #[inline(always)]
    fn store_u8(self, out: &mut [u8; 32], v: [[i32; 8]; 4]) {
        for (o, x) in out.iter_mut().zip(v.as_flattened()) {
            *o = (*x).clamp(0, 255) as u8;
        }
    }
    #[inline(always)]
    fn prefetch(self, _: &[i8; 64]) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: &mut u64) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 16) as u32
    }

    #[test]
    fn plain_fma_rounds_once() {
        let mut r = 0x1234_5678_9abc_def1u64;
        for i in 0..4_000_000u32 {
            let mut v = || {
                let b = noise(&mut r);
                // Exponents close together make cancellation and halfway cases common.
                f32::from_bits(b & 0x807f_ffff | ((115 + (b >> 23) % 24) << 23))
            };
            let (a, b, mut c) = (v(), v(), v());
            if i % 3 == 0 {
                c = -(a * b);
            } else if i % 3 == 1 {
                c = f32::from_bits((a * b).to_bits() & 0xff80_0000 | (0x80_0000 * (i % 26)));
            }
            assert_eq!(fma32(a, b, c).to_bits(), a.mul_add(b, c).to_bits(), "{a} {b} {c}");
        }
    }

    struct All<'a>(&'a [u32; 8], &'a [u32; 8], &'a [u32; 8]);
    impl Kernel for All<'_> {
        type Out = Vec<u32>;
        #[inline(always)]
        fn run<S: Simd>(self, s: S) -> Vec<u32> {
            let f = |x: &[u32; 8]| s.load(&x.map(f32::from_bits));
            let (a, b, c) = (f(self.0), f(self.1), f(self.2));
            let mut out = Vec::new();
            let mut put = |v: S::F| {
                let mut t = [0.0f32; 8];
                s.store(&mut t, v);
                out.extend(t.map(|x| if x.is_nan() { 0x7fc0_0000 } else { x.to_bits() }));
            };
            for v in [s.add(a, b), s.sub(a, b), s.mul(a, b), s.div(a, b), s.fma(a, b, c), s.min(a, b), s.max(a, b)] {
                put(v);
            }
            let i = s.round(a);
            put(s.to_f32(i));
            put(s.to_f32(s.iadd(i, s.isplat(77))));
            put(s.to_f32(s.isub(i, s.iload(&self.1.map(|x| x as i32)))));
            put(s.to_f32(s.imul(i, s.iload(&self.1.map(|x| x as i32)))));
            put(s.load_bf16(&self.0.map(|x| (x >> 16) as u16)));
            put(s.pow2(s.iload(&self.0.map(|x| (x as i8).max(-126) as i32))));
            let bytes: [i8; 32] = from_fn(|k| (self.1[k / 4] >> (8 * (k % 4))) as i8);
            let less: [i32; 8] = from_fn(|k| S::LESS * bytes[4 * k..][..4].iter().map(|&b| b as i32).sum::<i32>());
            put(s.to_f32(s.iadd(s.dot4(i, self.2[0].to_le_bytes(), &bytes), s.iload(&less))));
            put(s.to_f32(s.isub(s.dot4(s.isplat(0), [255; 4], &[-128; 32]), s.isplat(4 * 128 * S::LESS))));
            let mut u = [0u8; 32];
            s.store_u8(&mut u, [i, s.round(b), s.round(c), s.isplat(i32::MIN)]);
            out.extend(u.map(u32::from));
            out
        }
    }

    #[test]
    fn every_level_gives_the_same_bits() {
        println!("this CPU can do: {}", Isa::available().into_iter().map(Isa::name).collect::<Vec<_>>().join(", "));
        let mut r = 99u64;
        let special = [0, 0x8000_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_0001, 1, 0x4f00_0000, 0xcf00_0000, 0x3f00_0000, 0x4020_0000];
        for round in 0..20_000 {
            let mut v = |wild: bool| -> [u32; 8] {
                from_fn(|_| {
                    let x = noise(&mut r);
                    match x % 16 {
                        0 if wild => special[(x >> 8) as usize % special.len()],
                        1..8 => x & 0x807f_ffff | ((120 + (x >> 23) % 16) << 23),
                        _ if wild => x,
                        _ => x & 0x807f_ffff | (130 << 23),
                    }
                })
            };
            let (a, b, c) = (v(round % 2 == 0), v(round % 2 == 0), v(false));
            let plain = Isa::PLAIN.run(All(&a, &b, &c));
            for isa in Isa::available() {
                assert_eq!(plain, isa.run(All(&a, &b, &c)), "{} {a:x?} {b:x?} {c:x?}", isa.name());
            }
        }
    }
}
