//! What encoder and decoder share: rows on their way into a matrix, the product, and attention.

use crate::error::{Error, Result};
use crate::kernels::{Quant, ROWS, STRIP, Strip, Then, by_rows, float_kernel, half_kernel, int_kernel, quads, quant, quantize, rms_norm, softmax};
use crate::model::{Mat, Model};
use crate::native::{Buf, Isa, Kernel, Pod, Pool, Simd};
use crate::parts::{Parts, guided};
use std::array::from_fn;
use std::sync::{Mutex, MutexGuard, PoisonError};

pub fn alloc<T: Pod>(len: usize) -> Result<Buf<T>> {
    Buf::new(len).map_err(|e| Error::Io("cannot allocate working memory".into(), e))
}

/// Working memory for each thread.
pub struct Scratch(Vec<Mutex<Buf<f32>>>);

impl Scratch {
    pub fn new(threads: usize, floats: usize) -> Result<Scratch> {
        Ok(Scratch((0..threads).map(|_| alloc(floats).map(Mutex::new)).collect::<Result<_>>()?))
    }

    pub fn get(&self, worker: usize) -> MutexGuard<'_, Buf<f32>> {
        self.0[worker].lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Rows about to be multiplied: as bytes with a step of their own for each row, or as floats with an exact model.
pub struct Feed {
    floats: Buf<f32>,
    bytes: Buf<u8>,
    quant: Vec<Quant>,
}

#[derive(Clone, Copy)]
pub struct Input<'a> {
    pub rows: usize,
    floats: &'a [f32],
    bytes: &'a [u8],
    quant: &'a [Quant],
}

/// Where a task puts its rows.
pub struct Rows<'a> {
    deep: usize,
    floats: &'a mut [f32],
    bytes: &'a mut [u8],
    quant: &'a mut [Quant],
}

pub struct FeedParts<'a> {
    deep: usize,
    floats: Parts<'a, f32>,
    bytes: Parts<'a, u8>,
    quant: Parts<'a, Quant>,
}

impl Feed {
    pub fn new(exact: bool, rows: usize, widest: usize) -> Result<Feed> {
        let (floats, bytes) = if exact { (rows * widest, 0) } else { (0, rows * widest) };
        Ok(Feed { floats: alloc(floats)?, bytes: alloc(bytes)?, quant: vec![Quant::default(); if exact { 0 } else { rows }] })
    }

    pub fn input(&self, rows: usize) -> Input<'_> {
        Input { rows, floats: &self.floats, bytes: &self.bytes, quant: &self.quant }
    }

    /// Parts of `each` rows, the last one shorter.
    pub fn parts(&mut self, rows: usize, deep: usize, each: usize) -> FeedParts<'_> {
        self.parts_from(0, rows, deep, each)
    }

    pub fn parts_from(&mut self, first: usize, rows: usize, deep: usize, each: usize) -> FeedParts<'_> {
        let sizes = |unit: usize| (0..rows).step_by(each).map(move |i| each.min(rows - i) * unit);
        FeedParts {
            deep,
            floats: Parts::sizes(self.floats.get_mut(first * deep..).unwrap_or_default(), sizes(deep)),
            bytes: Parts::sizes(self.bytes.get_mut(first * deep..).unwrap_or_default(), sizes(deep)),
            quant: Parts::sizes(self.quant.get_mut(first..).unwrap_or_default(), sizes(1)),
        }
    }
}

impl<'a> FeedParts<'a> {
    /// The only part.
    pub fn take_all(self) -> Rows<'a> {
        Rows { deep: self.deep, floats: self.floats.take(0), bytes: self.bytes.take(0), quant: self.quant.take(0) }
    }

    pub fn take(&self, i: usize) -> Rows<'_> {
        Rows { deep: self.deep, floats: self.floats.take(i), bytes: self.bytes.take(i), quant: self.quant.take(i) }
    }
}

impl Rows<'_> {
    pub fn deep(&self) -> usize {
        self.deep
    }

    pub fn len(&self) -> usize {
        self.quant.len().max(self.floats.len() / self.deep)
    }

    #[inline(always)]
    pub fn put<S: Simd>(&mut self, s: S, row: usize, x: &[f32]) {
        let at = row * self.deep..(row + 1) * self.deep;
        match self.quant.get_mut(row) {
            Some(q) => {
                *q = quant(s, x);
                quantize(s, x, *q, &mut self.bytes[at]);
            }
            None => self.floats[at].copy_from_slice(x),
        }
    }
}

/// `x` times strips `first..` of `mat`, as many as fit into the output: `[strip][row][column]`.
#[derive(Clone, Copy)]
pub struct Product<'a> {
    pub model: &'a Model,
    pub x: Input<'a>,
    pub mat: &'a Mat,
    pub first: usize,
    pub then: Then,
}

pub struct ProductTo<'a>(pub Product<'a>, pub &'a mut [Strip]);

impl Kernel for ProductTo<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let ProductTo(Product { model, x, mat, first, then }, out) = self;
        let deep = mat.deep;
        // Input rows that stay in the second-level cache while a task goes through its strips.
        let block = ((512 << 10) / deep).max(ROWS) / ROWS * ROWS;
        for start in (0..x.rows).step_by(block) {
            let end = (start + block).min(x.rows);
            for (k, out) in out.chunks_exact_mut(x.rows).enumerate() {
                let finish = model.finish(mat, first + k);
                if model.exact {
                    let b = model.halves(mat, first + k);
                    for i in (start..end).step_by(ROWS) {
                        by_rows!((end - i).min(ROWS), R => {
                            let a: [&[f32]; R] = from_fn(|r| &x.floats[(i + r) * deep..(i + r + 1) * deep]);
                            then.put(s, &half_kernel(s, a, b, finish), &mut out[i..i + R]);
                        });
                    }
                } else {
                    let b = model.quads(mat, first + k);
                    let coming = if first + k + 1 < mat.strips() { model.quads(mat, first + k + 1) } else { &[] };
                    for i in (start..end).step_by(ROWS) {
                        by_rows!((end - i).min(ROWS), R => {
                            let a: [&[[u8; 4]]; R] = from_fn(|r| quads(&x.bytes[(i + r) * deep..(i + r + 1) * deep]));
                            let q: [Quant; R] = from_fn(|r| x.quant[i + r]);
                            let next = if i == start { coming } else { &[] };
                            then.put(s, &int_kernel(s, a, q, b, next, finish), &mut out[i..i + R]);
                        });
                    }
                }
            }
        }
    }
}

/// `out = x * mat` over all rows, `[strip][row][column]`.
pub fn product(isa: Isa, pool: &mut Pool, model: &Model, x: Input<'_>, mat: &Mat, out: &mut [f32]) {
    let runs = guided(mat.strips(), pool.threads(), 8);
    let parts = Parts::sizes(out, runs.iter().map(|r| r.1 * x.rows * STRIP));
    pool.run(runs.len(), &|i, _| {
        let p = Product { model, x, mat, first: runs[i].0, then: Then::Keep };
        isa.run(ProductTo(p, parts.take(i).as_chunks_mut::<STRIP>().0));
    });
}

/// `out = silu(x * gate) * (x * up)`
pub fn gated_product(isa: Isa, pool: &mut Pool, model: &Model, x: Input<'_>, gate: &Mat, up: &Mat, out: &mut [f32]) {
    let runs = guided(gate.strips(), pool.threads(), 8);
    let parts = Parts::sizes(out, runs.iter().map(|r| r.1 * x.rows * STRIP));
    pool.run(runs.len(), &|i, _| {
        let out = parts.take(i).as_chunks_mut::<STRIP>().0;
        for (mat, then) in [(gate, Then::Silu), (up, Then::Times)] {
            isa.run(ProductTo(Product { model, x, mat, first: runs[i].0, then }, &mut *out));
        }
    });
}

/// Row `row` of `[strip][row][column]`.
#[inline(always)]
pub fn gather(strips: &[Strip], rows: usize, row: usize, out: &mut [f32]) {
    for (k, o) in out.as_chunks_mut::<STRIP>().0.iter_mut().enumerate() {
        *o = strips[k * rows + row];
    }
}

/// Puts rows from `first` on of `[strip][row][column]` into a feed.
pub struct Take<'a> {
    pub strips: &'a [Strip],
    pub rows: usize,
    pub first: usize,
    pub tmp: &'a mut [f32],
    pub to: Rows<'a>,
}

impl Kernel for Take<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let Take { strips, rows, first, tmp, mut to } = self;
        let tmp = &mut tmp[..to.deep];
        for i in 0..to.len() {
            gather(strips, rows, first + i, tmp);
            to.put(s, i, tmp);
        }
    }
}

/// `x += factor * strips` for rows from `first` on, then `x` normalised with `norm` goes into a feed.
pub struct Add<'a> {
    pub strips: &'a [Strip],
    pub rows: usize,
    pub first: usize,
    pub factor: f32,
    pub x: &'a mut [f32],
    pub norm: &'a [f32],
    pub tmp: &'a mut [f32],
    pub to: Rows<'a>,
}

impl Kernel for Add<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let Add { strips, rows, first, factor, x, norm, tmp, mut to } = self;
        let width = norm.len();
        let tmp = &mut tmp[..width];
        for (i, x) in x.chunks_exact_mut(width).enumerate() {
            for (k, x) in x.as_chunks_mut::<STRIP>().0.iter_mut().enumerate() {
                if let Some(add) = strips.get(k * rows + first + i) {
                    x.iter_mut().zip(add).for_each(|(x, a)| *x += factor * a);
                }
            }
            rms_norm(s, norm, x, tmp);
            to.put(s, i, tmp);
        }
    }
}

/// Weights add up to one, so a few hundred of this size are lost in the rounding.
const UNHEARD: f32 = 1e-9;

/// Attention of some rows of one head to the first `len` keys.
pub struct Attend<'a> {
    pub len: usize,
    /// `[row][dim]`, already scaled.
    pub queries: &'a [f32],
    /// `[key / 16][dim][key % 16]`
    pub keys: &'a [Strip],
    /// `[channel strip][key][channel]` with `stride` keys per channel strip.
    pub values: &'a [Strip],
    pub stride: usize,
    pub dim: usize,
    /// Six rows of `len` rounded up to whole strips.
    pub tmp: &'a mut [f32],
    /// `[row][dim]`
    pub out: &'a mut [f32],
}

impl Kernel for Attend<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let Attend { len, queries, keys, values, stride, dim, tmp, out } = self;
        let rows = queries.len() / dim;
        let padded = len.next_multiple_of(STRIP);
        for i in (0..rows).step_by(ROWS) {
            by_rows!((rows - i).min(ROWS), R => {
                let q: [&[f32]; R] = from_fn(|r| &queries[(i + r) * dim..(i + r + 1) * dim]);
                for (p, keys) in keys[..padded / STRIP * dim].chunks_exact(dim).enumerate() {
                    for (r, got) in float_kernel(s, q, keys).iter().enumerate() {
                        tmp[r * padded + p * STRIP..][..STRIP].copy_from_slice(got);
                    }
                }
                for r in 0..R {
                    softmax(s, &mut tmp[r * padded..][..padded], len);
                }
                // The decoder listens to a short stretch at a time; what gets no weight need not be read.
                let heard = |strip: &usize| (0..R).any(|r| tmp[r * padded + strip * STRIP..][..STRIP].iter().any(|&w| w > UNHEARD));
                let strips = 0..padded / STRIP;
                let first = strips.clone().find(heard).unwrap_or(0) * STRIP;
                let last = strips.rev().find(heard).map_or(len, |s| ((s + 1) * STRIP).min(len));
                let w: [&[f32]; R] = from_fn(|r| &tmp[r * padded + first..r * padded + last]);
                for c in 0..dim / STRIP {
                    for (r, got) in float_kernel(s, w, &values[c * stride..][first..last]).iter().enumerate() {
                        out[(i + r) * dim + c * STRIP..][..STRIP].copy_from_slice(got);
                    }
                }
            });
        }
    }
}
