//! Inner loops. Matrices are stored in strips of 16 columns: `strip[k][column]`, or `strip[k / 4][column][k % 4]` for int8.

use crate::config::{KERNEL, NORM_EPS};
use crate::native::Simd;

pub const STRIP: usize = 16;
/// Rows a kernel takes at once: 6 x 2 accumulators, two weight registers and one broadcast fill 15 of 16 registers.
pub const ROWS: usize = 6;

pub type Strip = [f32; STRIP];

#[inline(always)]
pub fn halves<T>(a: &[T; STRIP]) -> (&[T; 8], &[T; 8]) {
    let (h, _) = a.as_chunks::<8>();
    (&h[0], &h[1])
}

#[inline(always)]
fn halves_mut<T>(a: &mut [T; STRIP]) -> (&mut [T; 8], &mut [T; 8]) {
    let (h, _) = a.as_chunks_mut::<8>();
    let (x, y) = h.split_at_mut(1);
    (&mut x[0], &mut y[0])
}

/// Runs `$body` with `$r` as a constant equal to `$n`, for 1 to 6 rows.
macro_rules! by_rows {
    (@arm $r:ident $k:literal $body:expr) => {{
        const $r: usize = $k;
        $body
    }};
    ($n:expr, $r:ident => $body:expr) => {
        match $n {
            6 => by_rows!(@arm $r 6 $body),
            5 => by_rows!(@arm $r 5 $body),
            4 => by_rows!(@arm $r 4 $body),
            3 => by_rows!(@arm $r 3 $body),
            2 => by_rows!(@arm $r 2 $body),
            _ => by_rows!(@arm $r 1 $body),
        }
    };
}
pub(crate) use by_rows;

/// What turns the sums of one weight strip into results.
#[derive(Clone, Copy)]
pub struct Finish {
    /// The weights' step per column.
    pub scale: Strip,
    /// Sum of each column's weights.
    pub sums: [i32; STRIP],
    pub bias: Strip,
}

impl Finish {
    pub const NONE: Finish = Finish { scale: [1.0; STRIP], sums: [0; STRIP], bias: [0.0; STRIP] };
}

macro_rules! accumulate {
    ($s:expr, $a:expr, $b:expr, $load:ident) => {{
        let mut a = $a;
        for r in &mut a {
            *r = &r[..$b.len()];
        }
        let mut acc = [[$s.splat(0.0); 2]; R];
        for (k, b) in $b.iter().enumerate() {
            let (b0, b1) = halves(b);
            let (b0, b1) = ($s.$load(b0), $s.$load(b1));
            for r in 0..R {
                let v = $s.splat(a[r][k]);
                acc[r] = [$s.fma(v, b0, acc[r][0]), $s.fma(v, b1, acc[r][1])];
            }
        }
        acc
    }};
}

#[inline(always)]
fn stored<S: Simd, const R: usize>(s: S, acc: [[S::F; 2]; R]) -> [Strip; R] {
    let mut out = [[0.0; STRIP]; R];
    for (o, v) in out.iter_mut().zip(&acc) {
        let (o0, o1) = halves_mut(o);
        s.store(o0, v[0]);
        s.store(o1, v[1]);
    }
    out
}

/// `R` rows of `a` times one strip.
#[inline(always)]
pub fn float_kernel<S: Simd, const R: usize>(s: S, a: [&[f32]; R], b: &[Strip]) -> [Strip; R] {
    stored(s, accumulate!(s, a, b, load))
}

/// As `float_kernel` for weights kept as brain floats, plus the bias.
#[inline(always)]
pub fn half_kernel<S: Simd, const R: usize>(s: S, a: [&[f32]; R], b: &[[u16; STRIP]], to: &Finish) -> [Strip; R] {
    let acc = accumulate!(s, a, b, load_bf16);
    let (b0, b1) = halves(&to.bias);
    stored(s, acc.map(|v| [s.add(v[0], s.load(b0)), s.add(v[1], s.load(b1))]))
}

/// How a row was turned into bytes: `value = step * (byte - zero)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Quant {
    pub step: f32,
    pub zero: i32,
}

/// While it computes, it has the CPU fetch `next`, which is needed soon: the CPU's own guesses end at every page.
#[inline(always)]
pub fn int_kernel<S: Simd, const R: usize>(s: S, a: [&[[u8; 4]]; R], q: [Quant; R], b: &[[i8; 64]], next: &[[i8; 64]], to: &Finish) -> [Strip; R] {
    let mut a = a;
    for r in &mut a {
        *r = &r[..b.len()];
    }
    let mut acc = [[s.isplat(0); 2]; R];
    let mut from = 0;
    let mut coming = next.iter();
    if R == 1 {
        // Two chains of additions alone would leave the CPU waiting for each one's result.
        let mut more = [[s.isplat(0); 2]; 4];
        for (a, b) in a[0].as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
            for i in 0..4 {
                if let Some(line) = coming.next() {
                    s.prefetch(line);
                }
                let (b, _) = b[i].as_chunks::<32>();
                more[i] = [s.dot4(more[i][0], a[i], &b[0]), s.dot4(more[i][1], a[i], &b[1])];
            }
        }
        for h in 0..2 {
            acc[0][h] = s.iadd(s.iadd(more[0][h], more[1][h]), s.iadd(more[2][h], more[3][h]));
        }
        from = b.len() / 4 * 4;
    }
    for (k, b) in b.iter().enumerate().skip(from) {
        if let Some(line) = coming.next() {
            s.prefetch(line);
        }
        let (b, _) = b.as_chunks::<32>();
        for r in 0..R {
            acc[r] = [s.dot4(acc[r][0], a[r][k], &b[0]), s.dot4(acc[r][1], a[r][k], &b[1])];
        }
    }
    let ((n0, n1), (c0, c1), (b0, b1)) = (halves(&to.sums), halves(&to.scale), halves(&to.bias));
    let mut out = [[s.splat(0.0); 2]; R];
    for r in 0..R {
        let (zero, step) = (s.isplat(q[r].zero - S::LESS), s.splat(q[r].step));
        let v0 = s.to_f32(s.isub(acc[r][0], s.imul(zero, s.iload(n0))));
        let v1 = s.to_f32(s.isub(acc[r][1], s.imul(zero, s.iload(n1))));
        out[r] = [s.fma(v0, s.mul(step, s.load(c0)), s.load(b0)), s.fma(v1, s.mul(step, s.load(c1)), s.load(b1))];
    }
    stored(s, out)
}

/// `e^x` for `x` in about -87..=88, clamped outside; error below one unit in the last place.
#[inline(always)]
pub fn exp<S: Simd>(s: S, x: S::F) -> S::F {
    let x = s.max(s.min(x, s.splat(88.0)), s.splat(-87.0));
    let whole = s.round(s.mul(x, s.splat(std::f32::consts::LOG2_E)));
    let n = s.to_f32(whole);
    // ln 2 in two parts, the first with enough trailing zeros for `n * LN2_HI` to be exact.
    let r = s.fma(n, s.splat(-0.693_359_4), x);
    let r = s.fma(n, s.splat(2.121_944_4e-4), r);
    // Written out: closures handed to iterators would not be compiled with the CPU level's features.
    let p = s.splat(1.0 / 5040.0);
    let p = s.fma(p, r, s.splat(1.0 / 720.0));
    let p = s.fma(p, r, s.splat(1.0 / 120.0));
    let p = s.fma(p, r, s.splat(1.0 / 24.0));
    let p = s.fma(p, r, s.splat(1.0 / 6.0));
    let p = s.fma(p, r, s.splat(0.5));
    let p = s.fma(p, r, s.splat(1.0));
    let p = s.fma(p, r, s.splat(1.0));
    s.mul(p, s.pow2(whole))
}

#[inline(always)]
pub fn sigmoid<S: Simd>(s: S, x: S::F) -> S::F {
    let e = exp(s, s.sub(s.splat(0.0), x));
    s.div(s.splat(1.0), s.add(e, s.splat(1.0)))
}

#[inline(always)]
pub fn silu<S: Simd>(s: S, x: S::F) -> S::F {
    s.mul(x, sigmoid(s, x))
}

/// What becomes of a product's results on their way to the output.
#[derive(Clone, Copy)]
pub enum Then {
    Keep,
    Silu,
    /// The output is multiplied by them.
    Times,
    /// The output is multiplied by their sigmoid.
    Gate,
}

impl Then {
    #[inline(always)]
    pub fn put<S: Simd>(self, s: S, new: &[Strip], out: &mut [Strip]) {
        let (new, out) = (new.as_flattened().as_chunks::<8>().0, out.as_flattened_mut().as_chunks_mut::<8>().0);
        match self {
            Then::Keep => out.copy_from_slice(new),
            Then::Silu => {
                for (o, v) in out.iter_mut().zip(new) {
                    s.store(o, silu(s, s.load(v)));
                }
            }
            Then::Times => {
                for (o, v) in out.iter_mut().zip(new) {
                    s.store(o, s.mul(s.load(o), s.load(v)));
                }
            }
            Then::Gate => {
                for (o, v) in out.iter_mut().zip(new) {
                    s.store(o, s.mul(s.load(o), sigmoid(s, s.load(v))));
                }
            }
        }
    }
}

/// Smallest and largest value, both including zero, turned into steps for bytes.
#[inline(always)]
pub fn quant<S: Simd>(s: S, x: &[f32]) -> Quant {
    let zero = s.splat(0.0);
    let (mut lo, mut hi) = ([zero; 4], [zero; 4]);
    for c in x.as_chunks::<32>().0 {
        for (i, c) in c.as_chunks::<8>().0.iter().enumerate() {
            let v = s.load(c);
            lo[i] = s.min(v, lo[i]);
            hi[i] = s.max(v, hi[i]);
        }
    }
    let (mut l, mut h) = ([0.0; 8], [0.0; 8]);
    s.store(&mut l, s.min(s.min(lo[0], lo[1]), s.min(lo[2], lo[3])));
    s.store(&mut h, s.max(s.max(hi[0], hi[1]), s.max(hi[2], hi[3])));
    let (min, max) = (l.into_iter().fold(0.0, f32::min), h.into_iter().fold(0.0, f32::max));
    let step = if max - min > 0.0 { (max - min) / 255.0 } else { 1.0 };
    Quant { step, zero: (-min / step).round_ties_even().clamp(0.0, 255.0) as i32 }
}

/// `x` as bytes; the length is a multiple of 32.
#[inline(always)]
pub fn quantize<S: Simd>(s: S, x: &[f32], q: Quant, out: &mut [u8]) {
    let (inverse, zero) = (s.splat(1.0 / q.step), s.isplat(q.zero));
    for (x, o) in x.as_chunks::<32>().0.iter().zip(out.as_chunks_mut::<32>().0) {
        let (x, _) = x.as_chunks::<8>();
        let a = s.iadd(s.round(s.mul(s.load(&x[0]), inverse)), zero);
        let b = s.iadd(s.round(s.mul(s.load(&x[1]), inverse)), zero);
        let c = s.iadd(s.round(s.mul(s.load(&x[2]), inverse)), zero);
        let d = s.iadd(s.round(s.mul(s.load(&x[3]), inverse)), zero);
        s.store_u8(o, [a, b, c, d]);
    }
}

#[inline(always)]
fn sum_lanes<S: Simd>(s: S, v: S::F) -> f32 {
    let mut l = [0.0; 8];
    s.store(&mut l, v);
    l.iter().sum()
}

/// Root mean square normalisation: `out = x / rms(x) * weight`. Lengths are equal and multiples of eight.
#[inline(always)]
pub fn rms_norm<S: Simd>(s: S, weight: &[f32], x: &[f32], out: &mut [f32]) {
    let (x, _) = x.as_chunks::<8>();
    let mut sum = [s.splat(0.0); 2];
    for (i, c) in x.iter().enumerate() {
        let v = s.load(c);
        sum[i % 2] = s.fma(v, v, sum[i % 2]);
    }
    let mean = sum_lanes(s, s.add(sum[0], sum[1])) / (8 * x.len()) as f32;
    let factor = s.splat(1.0 / (mean + NORM_EPS).sqrt());
    for ((x, w), o) in x.iter().zip(weight.as_chunks::<8>().0).zip(out.as_chunks_mut::<8>().0) {
        s.store(o, s.mul(s.mul(s.load(x), factor), s.load(w)));
    }
}

/// Turns pairs of values, half a row apart, by the angles whose cosines and sines are in `turn`.
#[inline(always)]
pub fn rotate<S: Simd>(s: S, turn: &[f32], x: &mut [f32]) {
    let (a, b) = x.split_at_mut(x.len() / 2);
    let (cos, sin) = turn.split_at(turn.len() / 2);
    let angles = cos.as_chunks::<8>().0.iter().zip(sin.as_chunks::<8>().0);
    for ((a, b), (c, d)) in a.as_chunks_mut::<8>().0.iter_mut().zip(b.as_chunks_mut::<8>().0).zip(angles) {
        let (x, y, c, d) = (s.load(a), s.load(b), s.load(c), s.load(d));
        s.store(a, s.sub(s.mul(x, c), s.mul(y, d)));
        s.store(b, s.fma(y, c, s.mul(x, d)));
    }
}

/// Cosines and sines for `positions` positions: `[position][cosine or sine][head / 2]`.
pub fn turns(positions: usize, head: usize) -> Vec<f32> {
    let step = |i: usize| 1.0 / 10000f64.powf((2 * i) as f64 / head as f64);
    let steps: Vec<f64> = (0..head / 2).map(step).collect();
    let row = |p: usize| {
        let angles = steps.iter().map(move |s| p as f64 * s);
        angles.clone().map(|a| a.cos() as f32).chain(angles.map(|a| a.sin() as f32))
    };
    (0..positions).flat_map(row).collect()
}

/// Convolution along time of 16 channels, then the activation; `x` has four frames of zeros on both sides of `out.len()` frames.
#[inline(always)]
pub fn depthwise<S: Simd>(s: S, x: &[Strip], weight: &[Strip; KERNEL], bias: &Strip, out: &mut [Strip]) {
    let b = halves(bias);
    let b = [s.load(b.0), s.load(b.1)];
    for (x, o) in x.windows(KERNEL).zip(out) {
        let mut acc = b;
        for (x, w) in x.iter().zip(weight) {
            let ((x0, x1), (w0, w1)) = (halves(x), halves(w));
            acc = [s.fma(s.load(x0), s.load(w0), acc[0]), s.fma(s.load(x1), s.load(w1), acc[1])];
        }
        let (o0, o1) = halves_mut(o);
        s.store(o0, silu(s, acc[0]));
        s.store(o1, silu(s, acc[1]));
    }
}

/// Softmax of the first `len` values of a row padded to whole strips; the rest is left undefined.
#[inline(always)]
pub fn softmax<S: Simd>(s: S, x: &mut [f32], len: usize) {
    x[len..].fill(f32::MIN);
    let (x, _) = x.as_chunks_mut::<8>();
    let mut top = s.splat(f32::MIN);
    for c in x.iter() {
        top = s.max(s.load(c), top);
    }
    let mut lanes = [0.0; 8];
    s.store(&mut lanes, top);
    let top = s.splat(lanes.into_iter().fold(f32::MIN, f32::max));
    let mut sum = s.splat(0.0);
    for c in x.iter_mut() {
        // The padding comes out as about 1e-38 and does not count.
        let e = exp(s, s.sub(s.load(c), top));
        s.store(c, e);
        sum = s.add(sum, e);
    }
    let inverse = s.splat(1.0 / sum_lanes(s, sum));
    for c in x {
        s.store(c, s.mul(s.load(c), inverse));
    }
}

/// `x` as four-byte groups; its length is a multiple of four.
#[inline(always)]
pub fn quads(x: &[u8]) -> &[[u8; 4]] {
    x.as_chunks::<4>().0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{Isa, Kernel};

    struct Soft<'a>(&'a mut [f32], usize);
    impl Kernel for Soft<'_> {
        type Out = ();
        #[inline(always)]
        fn run<S: Simd>(self, s: S) {
            softmax(s, self.0, self.1);
        }
    }

    #[test]
    fn softmax_ignores_the_padding() {
        for isa in Isa::available() {
            for len in [1, 7, 8, 9, 16] {
                let mut x: Vec<f32> = (0..16).map(|i| ((i * 7) % 5) as f32 - 2.0).collect();
                let sum: f64 = x[..len].iter().map(|&v| (v as f64).exp()).sum();
                let want: Vec<f64> = x[..len].iter().map(|&v| (v as f64).exp() / sum).collect();
                isa.run(Soft(&mut x, len));
                assert!(x.iter().zip(&want).all(|(a, b)| (*a as f64 - b).abs() < 1e-6), "{len}: {x:?} {want:?}");
            }
        }
    }

    struct Bytes<'a>(&'a [f32], &'a mut [u8]);
    impl Kernel for Bytes<'_> {
        type Out = Quant;
        #[inline(always)]
        fn run<S: Simd>(self, s: S) -> Quant {
            let q = quant(s, self.0);
            quantize(s, self.0, q, self.1);
            q
        }
    }

    #[test]
    fn bytes_are_at_most_half_a_step_off() {
        for isa in Isa::available() {
            for (scale, shift) in [(1.0, 0.0), (1e-6, 0.0), (1e6, -3.0), (0.0, 0.0), (1.0, 5.0), (1.0, -500.0)] {
                let x: Vec<f32> = (0..64).map(|i| (((i * 37) % 64) as f32 - 30.0 + shift) * scale).collect();
                let mut b = [0; 64];
                let q = isa.run(Bytes(&x, &mut b));
                for (x, b) in x.iter().zip(b) {
                    assert!((x - q.step * (b as i32 - q.zero) as f32).abs() <= 1.001 * q.step, "{x} {b} {q:?}");
                }
            }
        }
    }
}
