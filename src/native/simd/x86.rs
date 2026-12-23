use super::{Kernel, Simd};
use std::arch::x86_64::*;

/// Only made inside `avx2`, which needs the features its methods use.
#[derive(Clone, Copy)]
pub struct Avx2(());
/// Only made inside `avxvnni`.
#[derive(Clone, Copy)]
pub struct AvxVnni(());
/// Only made inside `avx512vnni`.
#[derive(Clone, Copy)]
pub struct Avx512Vnni(());

#[target_feature(enable = "avx2,fma")]
pub fn avx2<K: Kernel>(k: K) -> K::Out {
    k.run(Avx2(()))
}
#[target_feature(enable = "avx2,fma,avxvnni")]
pub fn avxvnni<K: Kernel>(k: K) -> K::Out {
    k.run(AvxVnni(()))
}
/// Eight lanes too: server chips before AVX-VNNI have its instruction only in this form.
#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
pub fn avx512vnni<K: Kernel>(k: K) -> K::Out {
    k.run(Avx512Vnni(()))
}

macro_rules! common {
    ($($(#[$doc:meta])* fn $name:ident($($a:ident: $t:ty),*) $(-> $r:ty)? $body:block)*) => { $(
        #[inline(always)]
        fn $name(self, $($a: $t),*) $(-> $r)? {
            // SAFETY: `self` proves the CPU features; pointers come from references of exactly the accessed size.
            unsafe { $body }
        }
    )* };
}
macro_rules! shared_ops {
    () => {
        type F = __m256;
        type I = __m256i;
        common! {
            fn splat(v: f32) -> __m256 { _mm256_set1_ps(v) }
            fn load(a: &[f32; 8]) -> __m256 { _mm256_loadu_ps(a.as_ptr()) }
            fn store(a: &mut [f32; 8], v: __m256) { _mm256_storeu_ps(a.as_mut_ptr(), v) }
            fn load_bf16(a: &[u16; 8]) -> __m256 {
                _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(a.as_ptr().cast()))))
            }
            fn add(a: __m256, b: __m256) -> __m256 { _mm256_add_ps(a, b) }
            fn sub(a: __m256, b: __m256) -> __m256 { _mm256_sub_ps(a, b) }
            fn mul(a: __m256, b: __m256) -> __m256 { _mm256_mul_ps(a, b) }
            fn div(a: __m256, b: __m256) -> __m256 { _mm256_div_ps(a, b) }
            fn fma(a: __m256, b: __m256, c: __m256) -> __m256 { _mm256_fmadd_ps(a, b, c) }
            fn min(a: __m256, b: __m256) -> __m256 { _mm256_min_ps(a, b) }
            fn max(a: __m256, b: __m256) -> __m256 { _mm256_max_ps(a, b) }
            fn round(a: __m256) -> __m256i { _mm256_cvtps_epi32(a) }
            fn to_f32(a: __m256i) -> __m256 { _mm256_cvtepi32_ps(a) }
            fn isplat(v: i32) -> __m256i { _mm256_set1_epi32(v) }
            fn iload(a: &[i32; 8]) -> __m256i { _mm256_loadu_si256(a.as_ptr().cast()) }
            fn iadd(a: __m256i, b: __m256i) -> __m256i { _mm256_add_epi32(a, b) }
            fn isub(a: __m256i, b: __m256i) -> __m256i { _mm256_sub_epi32(a, b) }
            fn imul(a: __m256i, b: __m256i) -> __m256i { _mm256_mullo_epi32(a, b) }
            fn prefetch(line: &[i8; 64]) { _mm_prefetch::<_MM_HINT_T0>(line.as_ptr()) }
            fn pow2(n: __m256i) -> __m256 {
                _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(n, _mm256_set1_epi32(127))))
            }
            fn store_u8(out: &mut [u8; 32], v: [__m256i; 4]) {
                // Clamping first keeps values beyond i16 from wrapping in the signed pack.
                let hi = _mm256_set1_epi32(255);
                let v = v.map(|x| _mm256_min_epi32(x, hi));
                let lo = _mm256_packs_epi32(v[0], v[1]);
                let up = _mm256_packs_epi32(v[2], v[3]);
                let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
                let all = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(lo, up), order);
                _mm256_storeu_si256(out.as_mut_ptr().cast(), all)
            }
        }
    };
}

impl Simd for Avx2 {
    shared_ops!();
    common! {
        fn dot4(acc: __m256i, quad: [u8; 4], b: &[i8; 32]) -> __m256i {
            // `vpmaddubsw` would saturate at i16, so even and odd bytes are widened and go through `vpmaddwd`.
            let a = _mm256_set1_epi32(i32::from_le_bytes(quad));
            let b = _mm256_loadu_si256(b.as_ptr().cast());
            let a_even = _mm256_and_si256(a, _mm256_set1_epi16(0xff));
            let b_even = _mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(b));
            let even = _mm256_madd_epi16(a_even, b_even);
            let odd = _mm256_madd_epi16(_mm256_srli_epi16::<8>(a), _mm256_srai_epi16::<8>(b));
            _mm256_add_epi32(acc, _mm256_add_epi32(even, odd))
        }
    }
}

impl Simd for AvxVnni {
    shared_ops!();
    common! {
        fn dot4(acc: __m256i, quad: [u8; 4], b: &[i8; 32]) -> __m256i {
            let a = _mm256_set1_epi32(i32::from_le_bytes(quad));
            _mm256_dpbusd_avx_epi32(acc, a, _mm256_loadu_si256(b.as_ptr().cast()))
        }
    }
}

impl Simd for Avx512Vnni {
    shared_ops!();
    common! {
        fn dot4(acc: __m256i, quad: [u8; 4], b: &[i8; 32]) -> __m256i {
            let a = _mm256_set1_epi32(i32::from_le_bytes(quad));
            _mm256_dpbusd_epi32(acc, a, _mm256_loadu_si256(b.as_ptr().cast()))
        }
    }
}
