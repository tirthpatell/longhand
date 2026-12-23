//! The convolutional front end: 128 bands x frames down to 4096 values for every eighth frame.
//! Each task computes a few output frames from the features, so nothing larger than its scratch is kept.

use crate::config::{INNER, SUB};
use crate::features::MELS;
use crate::flow::Rows;
use crate::kernels::{ROWS, STRIP, Strip, by_rows, float_kernel, halves, silu};
use crate::model::{Conv1, Conv3, Model};
use crate::native::{Kernel, Simd};

/// Output frames per task.
pub const CHUNK: usize = 8;
const ROWS2: usize = 2 * CHUNK + 1;
const ROWS1: usize = 2 * ROWS2 + 1;
const BANDS1: usize = MELS / 2;
const BANDS2: usize = MELS / 4;
const BANDS3: usize = MELS / 8;
const STRIPS: usize = SUB / STRIP;

const PLANE1: usize = (ROWS1 + 2) * (BANDS1 + 2);
const PLANE2: usize = (ROWS2 + 2) * (BANDS2 + 2);
const FLAT2: usize = ROWS2 * BANDS2 * SUB;
const FLAT3: usize = CHUNK * BANDS3 * SUB;
/// Floats of scratch per task.
pub const SCRATCH: usize = (PLANE1 + PLANE2) * STRIP + FLAT2 + FLAT3 + CHUNK * INNER;

/// Encoder frames for this many feature frames.
pub fn frames(features: usize) -> usize {
    features.div_ceil(2).div_ceil(2).div_ceil(2)
}

pub struct Subsample<'a> {
    pub model: &'a Model,
    /// `[frame][band]` of one clip.
    pub features: &'a [f32],
    /// First output frame of this task.
    pub first: usize,
    pub scratch: &'a mut [f32],
    /// `[output frame][channel][band]`
    pub to: Rows<'a>,
}

/// Stride-2 3x3 convolution of 16 channels at one output row. `input(row, band)` includes the zero border.
#[inline(always)]
fn conv3<S: Simd>(s: S, conv: &Conv3, strip: usize, bands: usize, input: impl Fn(usize, usize, usize) -> S::F, mut out: impl FnMut(usize, usize, S::F)) {
    let bias = halves(&conv.bias[strip]);
    let bias = [s.load(bias.0), s.load(bias.1)];
    const AT_ONCE: usize = 4;
    for band in (0..bands).step_by(AT_ONCE) {
        let mut acc = [bias; AT_ONCE];
        for (tap, w) in conv.weight[strip].iter().enumerate() {
            let (w0, w1) = halves(w);
            let w = [s.load(w0), s.load(w1)];
            for (i, acc) in acc.iter_mut().enumerate() {
                for h in 0..2 {
                    acc[h] = s.fma(input(tap / 3, 2 * (band + i) + tap % 3, h), w[h], acc[h]);
                }
            }
        }
        for (i, acc) in acc.iter().enumerate() {
            for h in 0..2 {
                out(band + i, h, acc[h]);
            }
        }
    }
}

/// One output strip of a 1x1 convolution over `rows` positions, with bias and activation.
#[inline(always)]
fn conv1<S: Simd>(s: S, conv: &Conv1, strip: usize, x: &[f32], rows: usize, mut out: impl FnMut(usize, [S::F; 2])) {
    let b = &conv.weight[strip * SUB..(strip + 1) * SUB];
    let (b0, b1) = halves(&conv.bias[strip]);
    for i in (0..rows).step_by(ROWS) {
        by_rows!((rows - i).min(ROWS), R => {
            let a: [&[f32]; R] = std::array::from_fn(|r| &x[(i + r) * SUB..][..SUB]);
            for (r, v) in float_kernel(s, a, b).iter().enumerate() {
                let (v0, v1) = halves(v);
                out(i + r, [silu(s, s.add(s.load(v0), s.load(b0))), silu(s, s.add(s.load(v1), s.load(b1)))]);
            }
        });
    }
}

#[inline(always)]
fn put<S: Simd>(s: S, to: &mut [f32], half: usize, v: S::F) {
    if let Some(c) = to.as_chunks_mut::<8>().0.get_mut(half) {
        s.store(c, v);
    }
}

impl Kernel for Subsample<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let Subsample { model, features, first, scratch, mut to } = self;
        let total0 = features.len() / MELS;
        let total1 = total0.div_ceil(2);
        let total2 = total1.div_ceil(2);
        let rows3 = to.len();
        // Rows are counted from one before the first needed one, which may lie outside the clip and is then zero.
        let rows2 = 2 * rows3 + 1;
        let first2 = 2 * first as isize - 1;
        let rows1 = 2 * rows2 + 1;
        let first1 = 2 * first2 - 1;
        let first0 = 2 * first1 - 1;
        let inside = |row: isize, total: usize| row >= 0 && (row as usize) < total;
        let zero = s.splat(0.0);

        let (plane1, rest) = scratch.split_at_mut(PLANE1 * STRIP);
        let (plane2, rest) = rest.split_at_mut(PLANE2 * STRIP);
        let (flat2, rest) = rest.split_at_mut(FLAT2);
        let (flat3, rest) = rest.split_at_mut(FLAT3);
        let flat = &mut rest[..rows3 * INNER];
        plane1.fill(0.0);
        plane2.fill(0.0);
        let at1 = |row: usize, band: usize| (row * (BANDS1 + 2) + band) * STRIP;
        let at2 = |row: usize, band: usize| (row * (BANDS2 + 2) + band) * STRIP;

        for strip in 0..STRIPS {
            for row in 0..rows1 {
                // Rows outside the clip stay zero.
                if !inside(first1 + row as isize, total1) {
                    continue;
                }
                let row_of = |tap: usize| {
                    let r = first0 + 2 * row as isize + tap as isize;
                    if inside(r, total0) { &features[r as usize * MELS..][..MELS] } else { &[] }
                };
                let taps = [row_of(0), row_of(1), row_of(2)];
                let read = |tap: usize, band: usize, _| s.splat(if band == 0 { 0.0 } else { taps[tap].get(band - 1).copied().unwrap_or(0.0) });
                conv3(s, &model.conv0, strip, BANDS1, read, |band, h, v| put(s, &mut plane1[at1(row, band + 1)..], h, silu(s, v)));
            }
            for row in 0..rows2 {
                let read = |tap: usize, band: usize, h: usize| s.load(&plane1[at1(2 * row + tap, band)..].as_chunks::<8>().0[h]);
                conv3(s, &model.depth1, strip, BANDS2, read, |band, h, v| {
                    put(s, &mut flat2[(row * BANDS2 + band) * SUB + strip * STRIP..], h, v);
                });
            }
        }
        for strip in 0..STRIPS {
            conv1(s, &model.point1, strip, flat2, rows2 * BANDS2, |i, v| {
                let (row, band) = (i / BANDS2, i % BANDS2);
                let keep = inside(first2 + row as isize, total2);
                for h in 0..2 {
                    put(s, &mut plane2[at2(row, band + 1)..], h, if keep { v[h] } else { zero });
                }
            });
            for row in 0..rows3 {
                let read = |tap: usize, band: usize, h: usize| s.load(&plane2[at2(2 * row + tap, band)..].as_chunks::<8>().0[h]);
                conv3(s, &model.depth2, strip, BANDS3, read, |band, h, v| {
                    put(s, &mut flat3[(row * BANDS3 + band) * SUB + strip * STRIP..], h, v);
                });
            }
        }
        for strip in 0..STRIPS {
            conv1(s, &model.point2, strip, flat3, rows3 * BANDS3, |i, v| {
                let (row, band) = (i / BANDS3, i % BANDS3);
                let mut t: Strip = [0.0; STRIP];
                put(s, &mut t, 0, v[0]);
                put(s, &mut t, 1, v[1]);
                for (c, v) in t.into_iter().enumerate() {
                    flat[row * INNER + (strip * STRIP + c) * BANDS3 + band] = v;
                }
            });
        }
        for (row, x) in flat.chunks_exact(INNER).enumerate() {
            to.put(s, row, x);
        }
    }
}
