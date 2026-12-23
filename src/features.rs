//! Log-mel features: pre-emphasis, 25 ms Hann window every 10 ms, 128 Slaney mel bands, per-band normalisation.

use crate::native::{Isa, Kernel, Pool, Simd};
use crate::parts::Parts;
use std::f64::consts::PI;

pub const MELS: usize = 128;
pub const HOP: usize = 160;
const FFT: usize = 512;
const HALF: usize = FFT / 2;
const BINS: usize = HALF + 1;
const WINDOW: usize = 400;
const PREEMPHASIS: f32 = 0.97;
const LOG_GUARD: f32 = 1.0 / 16_777_216.0;
/// Frames transformed together.
const LANES: usize = 8;
const CHUNK: usize = 32;

type V = [f64; LANES];

pub struct Mel {
    window: Vec<f64>,
    /// First bin and weights of each band.
    bands: Vec<(usize, Vec<f32>)>,
    /// `exp(-2 pi i k / 512)`.
    twiddle: Vec<(f64, f64)>,
}

/// Frames for this many samples.
pub fn frames(samples: usize) -> usize {
    samples / HOP
}

fn mel_to_hz(m: f64) -> f64 {
    if m < 15.0 { m * 200.0 / 3.0 } else { 1000.0 * ((6.4f64.ln() / 27.0) * (m - 15.0)).exp() }
}

impl Mel {
    pub fn new() -> Mel {
        let top = 15.0 + 8f64.ln() / (6.4f64.ln() / 27.0);
        let edge: Vec<f64> = (0..MELS + 2).map(|i| mel_to_hz(top * i as f64 / (MELS + 1) as f64)).collect();
        let band = |e: &[f64]| {
            let weight = |k: usize| {
                let hz = k as f64 * 16000.0 / FFT as f64;
                let slope = ((hz - e[0]) / (e[1] - e[0])).min((e[2] - hz) / (e[2] - e[1]));
                (slope.max(0.0) as f32 as f64 * (2.0 / (e[2] - e[0]))) as f32
            };
            let first = (0..BINS).find(|&k| weight(k) > 0.0).unwrap_or(0);
            (first, (first..BINS).map(weight).take_while(|&w| w > 0.0).collect())
        };
        let hann = |i: usize| 0.5 - 0.5 * (2.0 * PI * i as f64 / (WINDOW - 1) as f64).cos();
        let angle = |k: usize| -2.0 * PI * k as f64 / FFT as f64;
        Mel {
            window: (0..WINDOW).map(hann).collect(),
            bands: edge.windows(3).map(band).collect(),
            twiddle: (0..HALF).map(|k| (angle(k).cos(), angle(k).sin())).collect(),
        }
    }

    /// Features of the clips one after the other as `[frame][band]`, `frames` of each clip's samples.
    pub fn compute(&self, isa: Isa, pool: &mut Pool, clips: &[&[f32]], out: &mut [f32]) {
        let jobs: Vec<(usize, usize)> = (0..clips.len()).flat_map(|c| (0..frames(clips[c].len())).step_by(CHUNK).map(move |f| (c, f))).collect();
        let parts = Parts::sizes(out, jobs.iter().map(|&(c, f)| CHUNK.min(frames(clips[c].len()) - f) * MELS));
        pool.run(jobs.len(), &|j, _| {
            let (c, first) = jobs[j];
            isa.run(LogMel { mel: self, clip: clips[c], first, out: parts.take(j) });
        });
        drop(parts);
        let mut rest = out;
        for clip in clips {
            normalise(rest.split_off_mut(..frames(clip.len()) * MELS).unwrap_or_default());
        }
    }
}

/// Zero mean and unit variance per band, summed frame by frame in `f32` as the reference does.
fn normalise(x: &mut [f32]) {
    let n = x.len() / MELS;
    let (rows, _) = x.as_chunks_mut::<MELS>();
    let mut mean = [0f32; MELS];
    for r in rows.iter() {
        (0..MELS).for_each(|i| mean[i] += r[i]);
    }
    mean.iter_mut().for_each(|m| *m /= n as f32);
    let mut var = [0f32; MELS];
    for r in rows.iter() {
        for i in 0..MELS {
            let d = r[i] - mean[i];
            var[i] += d * d;
        }
    }
    let div = var.map(|v| (v / n.saturating_sub(1).max(1) as f32).sqrt() + 1e-5);
    for r in rows {
        (0..MELS).for_each(|i| r[i] = (r[i] - mean[i]) / div[i]);
    }
}

struct LogMel<'a> {
    mel: &'a Mel,
    clip: &'a [f32],
    first: usize,
    out: &'a mut [f32],
}

impl Kernel for LogMel<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let LogMel { mel, clip, first, out } = self;
        let sample = |i: usize| clip.get(i).copied().unwrap_or(0.0);
        for (group, out) in out.chunks_mut(LANES * MELS).enumerate() {
            let mut input = [[0f64; LANES]; FFT];
            for lane in 0..out.len() / MELS {
                let centre = (first + group * LANES + lane) * HOP;
                for (k, w) in mel.window.iter().enumerate() {
                    // The window sits in the middle of the FFT frame, whose own middle is `centre`.
                    if let Some(i) = (centre + k).checked_sub(WINDOW / 2).filter(|&i| i < clip.len()) {
                        let before = if i == 0 { 0.0 } else { sample(i - 1) };
                        input[k + (FFT - WINDOW) / 2][lane] = (sample(i) - PREEMPHASIS * before) as f64 * w;
                    }
                }
            }
            let power = power_spectrum(&input, &mel.twiddle);
            for (band, (first, weights)) in mel.bands.iter().enumerate() {
                let sum = weights.iter().zip(&power[*first..]).fold(s.splat(0.0), |a, (w, p)| s.fma(s.splat(*w), s.load(p), a));
                let mut energy = [0f32; LANES];
                s.store(&mut energy, s.add(sum, s.splat(LOG_GUARD)));
                for (row, e) in out.chunks_exact_mut(MELS).zip(energy) {
                    row[band] = (e as f64).ln() as f32;
                }
            }
        }
    }
}

#[inline(always)]
fn each(f: impl Fn(usize) -> f64) -> V {
    std::array::from_fn(f)
}

type Complex = (V, V);

#[inline(always)]
fn add(a: Complex, b: Complex) -> Complex {
    (each(|i| a.0[i] + b.0[i]), each(|i| a.1[i] + b.1[i]))
}
#[inline(always)]
fn sub(a: Complex, b: Complex) -> Complex {
    (each(|i| a.0[i] - b.0[i]), each(|i| a.1[i] - b.1[i]))
}
#[inline(always)]
fn turn(a: Complex, w: (f64, f64)) -> Complex {
    (each(|i| a.0[i] * w.0 - a.1[i] * w.1), each(|i| a.0[i] * w.1 + a.1[i] * w.0))
}
/// Multiplies by `-i`.
#[inline(always)]
fn quarter(a: Complex) -> Complex {
    (a.1, each(|i| -a.0[i]))
}

/// Squared magnitude of the real FFT of `LANES` frames, through one complex FFT of half the length.
#[inline(always)]
fn power_spectrum(x: &[V; FFT], twiddle: &[(f64, f64)]) -> [[f32; LANES]; BINS] {
    let mut a: [Complex; HALF] = std::array::from_fn(|i| (x[2 * i], x[2 * i + 1]));
    let mut b = [([0.0; LANES], [0.0; LANES]); HALF];
    // Radix-4 Stockham: `n` is the remaining length and `s` the stride, `n * s = 256`.
    let (mut n, mut s) = (HALF, 1);
    while n > 1 {
        let m = n / 4;
        for p in 0..m {
            let w = |k: usize| twiddle[2 * k * p * s % FFT % HALF];
            // `twiddle` covers half a turn; the other half is its negative.
            let sign = |k: usize| {
                if 2 * k * p * s % FFT >= HALF { -1.0 } else { 1.0 }
            };
            let tw = |k: usize| (w(k).0 * sign(k), w(k).1 * sign(k));
            let (w1, w2, w3) = (tw(1), tw(2), tw(3));
            for q in 0..s {
                let at = |k: usize| a[q + s * (p + k * m)];
                let (e, f) = (add(at(0), at(2)), sub(at(0), at(2)));
                let (g, h) = (add(at(1), at(3)), quarter(sub(at(1), at(3))));
                let o = q + s * 4 * p;
                b[o] = add(e, g);
                b[o + s] = turn(add(f, h), w1);
                b[o + 2 * s] = turn(sub(e, g), w2);
                b[o + 3 * s] = turn(sub(f, h), w3);
            }
        }
        std::mem::swap(&mut a, &mut b);
        n = m;
        s *= 4;
    }
    let mut out = [[0f32; LANES]; BINS];
    for (k, o) in out.iter_mut().enumerate() {
        let (z, y) = (a[k % HALF], a[(HALF - k) % HALF]);
        let w = if k == HALF { (-1.0, 0.0) } else { twiddle[k] };
        *o = std::array::from_fn(|i| {
            let even = (0.5 * (z.0[i] + y.0[i]), 0.5 * (z.1[i] - y.1[i]));
            let odd = (0.5 * (z.1[i] + y.1[i]), -0.5 * (z.0[i] - y.0[i]));
            let re = even.0 + odd.0 * w.0 - odd.1 * w.1;
            let im = even.1 + odd.0 * w.1 + odd.1 * w.0;
            let mag = (re * re + im * im).sqrt() as f32;
            mag * mag
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectrum_matches_the_definition() {
        let mel = Mel::new();
        let x: [V; FFT] = std::array::from_fn(|i| std::array::from_fn(|l| ((i * (l + 3) * 7919) % 1000) as f64 / 500.0 - 1.0));
        let got = power_spectrum(&x, &mel.twiddle);
        for k in 0..BINS {
            for l in 0..LANES {
                let (mut re, mut im) = (0.0, 0.0);
                for (i, v) in x.iter().enumerate() {
                    let t = -2.0 * PI * (i * k % FFT) as f64 / FFT as f64;
                    re += v[l] * t.cos();
                    im += v[l] * t.sin();
                }
                let want = re * re + im * im;
                assert!((got[k][l] as f64 - want).abs() <= 1e-6 * want + 1e-9, "bin {k} lane {l}: {} {want}", got[k][l]);
            }
        }
    }
}
