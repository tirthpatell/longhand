//! The Conformer layers. Several clips are one stack of rows; only attention and the convolution along time tell them apart.

use crate::config::{INNER, KERNEL, MOST_HEAD};
use crate::error::Result;
use crate::features::MELS;
use crate::flow::{Add, Attend, Feed, Product, ProductTo, Rows, Scratch, Take, alloc, gated_product, gather, product};
use crate::kernels::{ROWS, STRIP, Strip, Then, depthwise, rms_norm, rotate, turns};
use crate::model::{Attention, EncoderLayer, FeedForward, Mat, Model};
use crate::native::{Buf, Isa, Kernel, Pool, Simd};
use crate::parts::{Parts, guided};
use crate::subsample::{self, Subsample};
use crate::{Cancel, Probe};
use std::ops::Range;

/// Rows per task in the passes over whole rows.
const LIGHT: usize = 32;

/// Rows ready for the decoder's cross-attention, and which of them belong to each clip.
pub struct Encoded {
    pub feed: Feed,
    pub rows: usize,
    pub clips: Vec<Range<usize>>,
}

struct Run<'a> {
    isa: Isa,
    pool: &'a mut Pool,
    model: &'a Model,
    rows: usize,
    clips: Vec<Range<usize>>,
    /// Cosines and sines for every position.
    turns: Vec<f32>,
    scratch: Scratch,
}

struct Work {
    feed: Feed,
    /// Output of a matrix product, `[column strip][row][16]`.
    strips: Buf<f32>,
    /// `[head][row][head size]`
    queries: Buf<f32>,
    /// `[head][clip][frame strip][head size][16]`
    keys: Buf<f32>,
    /// `[head][channel strip][row][16]`
    values: Buf<f32>,
}

/// `features` holds the clips' feature frames one after the other, `frames` of each.
pub fn encode(isa: Isa, pool: &mut Pool, model: &Model, features: &[f32], frames: &[usize], cancel: &Cancel, probe: Probe<'_>) -> Result<Encoded> {
    let size = model.config.encoder;
    let mut rows = 0;
    let clips: Vec<Range<usize>> = frames
        .iter()
        .map(|&n| {
            let first = rows;
            rows += subsample::frames(n);
            first..rows
        })
        .collect();
    let longest = clips.iter().map(|c| c.len()).max().unwrap_or(0);
    let padded = longest.next_multiple_of(STRIP);
    let need = subsample::SCRATCH.max((longest + KERNEL) * STRIP).max(rows * size.head() + size.head()).max(ROWS * padded).max(size.inner);
    let scratch = Scratch::new(pool.threads(), need)?;
    let keys: usize = clips.iter().map(|c| c.len().next_multiple_of(STRIP)).sum();
    let mut run = Run { isa, pool, model, rows, clips, turns: turns(longest, size.head()), scratch };
    let mut x = alloc::<f32>(rows * size.width)?;
    let widest = size.inner.max(INNER).max(model.config.decoder.width);
    let mut w = Work {
        feed: Feed::new(model.exact, rows, widest)?,
        strips: alloc(rows * widest)?,
        queries: alloc(rows * size.width)?,
        keys: alloc(keys * size.width)?,
        values: alloc(rows * size.width)?,
    };
    run.subsample(features, frames, &mut w);
    let next = |i: usize| model.encoder.get(i).map_or(&model.encoder_norm, |l| &l.ff1.norm);
    run.add(&mut x, 1.0, next(0), &mut w);
    probe("subsampled", &x);
    for (i, layer) in model.encoder.iter().enumerate() {
        cancel.check()?;
        run.layer(layer, next(i + 1), &mut x, &mut w);
        probe(&format!("layer{i}"), &x);
    }
    run.product(&model.bridge, &mut w);
    run.take(model.bridge.cols, &mut w);
    Ok(Encoded { feed: w.feed, rows, clips: run.clips })
}

impl Run<'_> {
    fn subsample(&mut self, features: &[f32], frames: &[usize], w: &mut Work) {
        let (isa, model, scratch) = (self.isa, self.model, &self.scratch);
        let mut start = 0;
        for (&n, rows) in frames.iter().zip(&self.clips) {
            let features = &features[start * MELS..][..n * MELS];
            start += n;
            let parts = w.feed.parts_from(rows.start, rows.len(), INNER, subsample::CHUNK);
            self.pool.run(rows.len().div_ceil(subsample::CHUNK), &|i, worker| {
                isa.run(Subsample { model, features, first: i * subsample::CHUNK, scratch: &mut scratch.get(worker), to: parts.take(i) });
            });
        }
        self.product(&model.project, w);
    }

    fn layer(&mut self, l: &EncoderLayer, next: &[f32], x: &mut [f32], w: &mut Work) {
        self.feed_forward(&l.ff1, w);
        self.add(x, 0.5, &l.attention.norm, w);
        self.attention(&l.attention, w);
        self.add(x, 1.0, &l.conv_norm, w);
        self.convolution(l, w);
        self.add(x, 1.0, &l.ff2.norm, w);
        self.feed_forward(&l.ff2, w);
        self.add(x, 0.5, next, w);
    }

    fn feed_forward(&mut self, f: &FeedForward, w: &mut Work) {
        gated_product(self.isa, self.pool, self.model, w.feed.input(self.rows), &f.gate, &f.up, &mut w.strips);
        self.take(f.down.deep, w);
        self.product(&f.down, w);
    }

    fn product(&mut self, mat: &Mat, w: &mut Work) {
        product(self.isa, self.pool, self.model, w.feed.input(self.rows), mat, &mut w.strips);
    }

    /// The last product becomes the next one's input.
    fn take(&mut self, deep: usize, w: &mut Work) {
        let (isa, rows, scratch) = (self.isa, self.rows, &self.scratch);
        let strips = &w.strips.as_chunks::<STRIP>().0[..rows * deep / STRIP];
        let parts = w.feed.parts(rows, deep, LIGHT);
        self.pool.run(rows.div_ceil(LIGHT), &|i, worker| {
            isa.run(Take { strips, rows, first: i * LIGHT, tmp: &mut scratch.get(worker), to: parts.take(i) });
        });
    }

    /// Adds the last product to `x`, which, normalised, becomes the next one's input.
    fn add(&mut self, x: &mut [f32], factor: f32, norm: &[f32], w: &mut Work) {
        let (isa, rows, scratch, width) = (self.isa, self.rows, &self.scratch, norm.len());
        let strips = &w.strips.as_chunks::<STRIP>().0[..rows * width / STRIP];
        let parts = w.feed.parts(rows, width, LIGHT);
        let x = Parts::new(x, LIGHT * width);
        self.pool.run(rows.div_ceil(LIGHT), &|i, worker| {
            isa.run(Add { strips, rows, first: i * LIGHT, factor, x: x.take(i), norm, tmp: &mut scratch.get(worker), to: parts.take(i) });
        });
    }

    fn attention(&mut self, l: &Attention, w: &mut Work) {
        let (isa, model, scratch, rows, clips, turns) = (self.isa, self.model, &self.scratch, self.rows, &self.clips, &self.turns);
        let (width, head) = (l.q.deep, l.q_norm.len());
        let heads = width / head;
        let padded: usize = clips.iter().map(|c| c.len().next_multiple_of(STRIP)).sum();
        {
            let x = w.feed.input(rows);
            let queries = Parts::new(&mut w.queries, rows * head);
            let keys = Parts::new(&mut w.keys, padded * head);
            let values = Parts::new(&mut w.values, rows * head);
            self.pool.run(3 * heads, &|i, worker| {
                let of = |mat| Product { model, x, mat, first: i % heads * head / STRIP, then: Then::Keep };
                let mut scratch = scratch.get(worker);
                let (tmp, row) = scratch.split_at_mut(rows * head);
                let tmp = tmp.as_chunks_mut::<STRIP>().0;
                match i / heads {
                    0 => {
                        isa.run(ProductTo(of(&l.q), &mut *tmp));
                        let to = Placed::InRows(queries.take(i % heads));
                        isa.run(Heads { strips: tmp, rows, clips, norm: &l.q_norm, scale: 1.0 / (head as f32).sqrt(), turns: Some(turns), row, to });
                    }
                    1 => {
                        isa.run(ProductTo(of(&l.k), &mut *tmp));
                        let to = Placed::Panels(keys.take(i % heads));
                        isa.run(Heads { strips: tmp, rows, clips, norm: &l.k_norm, scale: 1.0, turns: Some(turns), row, to });
                    }
                    _ => isa.run(ProductTo(of(&l.v), values.take(i % heads).as_chunks_mut::<STRIP>().0)),
                }
            });
        }
        const BLOCK: usize = 8 * ROWS;
        let mut jobs = Vec::new();
        for h in 0..heads {
            let mut panel = h * padded * head;
            for c in clips {
                jobs.extend(c.clone().step_by(BLOCK).map(|first| (h, c, first, panel)));
                panel += c.len().next_multiple_of(STRIP) * head;
            }
        }
        let joined = &mut w.strips[..rows * width];
        let parts = Parts::sizes(joined, jobs.iter().map(|(_, c, first, _)| BLOCK.min(c.end - first) * head));
        self.pool.run(jobs.len(), &|i, worker| {
            let (h, clip, first, panel) = &jobs[i];
            let out = parts.take(i);
            isa.run(Attend {
                len: clip.len(),
                queries: &w.queries[(h * rows + first) * head..][..out.len()],
                keys: w.keys[*panel..].as_chunks::<STRIP>().0,
                values: &w.values[h * rows * head..].as_chunks::<STRIP>().0[clip.start..],
                stride: rows,
                dim: head,
                tmp: &mut scratch.get(worker),
                out,
            });
        });
        drop(parts);
        let joined = &w.strips[..rows * width];
        let parts = w.feed.parts(rows, width, LIGHT);
        self.pool.run(rows.div_ceil(LIGHT), &|i, worker| {
            isa.run(Join { heads: joined, head, rows, first: i * LIGHT, tmp: &mut scratch.get(worker), to: parts.take(i) });
        });
        drop(parts);
        self.product(&l.out, w);
    }

    fn convolution(&mut self, l: &EncoderLayer, w: &mut Work) {
        let (isa, model, scratch, rows, clips) = (self.isa, self.model, &self.scratch, self.rows, &self.clips);
        let half = l.point1.strips() / 2;
        let runs = guided(half, self.pool.threads(), 4);
        let x = w.feed.input(rows);
        let parts = Parts::sizes(&mut w.strips, runs.iter().map(|r| r.1 * rows * STRIP));
        self.pool.run(runs.len(), &|i, worker| {
            let out = parts.take(i).as_chunks_mut::<STRIP>().0;
            let first = runs[i].0;
            isa.run(ProductTo(Product { model, x, mat: &l.point1, first, then: Then::Keep }, &mut *out));
            isa.run(ProductTo(Product { model, x, mat: &l.point1, first: half + first, then: Then::Gate }, &mut *out));
            for (k, out) in out.chunks_exact_mut(rows).enumerate() {
                isa.run(Depth { weight: &l.depth[first + k], bias: &l.depth_bias[first + k], clips, tmp: &mut scratch.get(worker), x: out });
            }
        });
        drop(parts);
        self.take(l.point2.deep, w);
        self.product(&l.point2, w);
    }
}

pub enum Placed<'a> {
    /// `[row][head size]`
    InRows(&'a mut [f32]),
    /// `[clip][frame strip][head size][16]`
    Panels(&'a mut [f32]),
}

/// One head's queries or keys: normalised, scaled and turned by their position.
pub struct Heads<'a> {
    pub strips: &'a [Strip],
    pub rows: usize,
    pub clips: &'a [Range<usize>],
    pub norm: &'a [f32],
    pub scale: f32,
    pub turns: Option<&'a [f32]>,
    pub row: &'a mut [f32],
    pub to: Placed<'a>,
}

impl Kernel for Heads<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let Heads { strips, rows, clips, norm, scale, turns, row, mut to } = self;
        let head = norm.len();
        let mut got = [0.0; MOST_HEAD];
        let (got, row) = (&mut got[..head], &mut row[..head]);
        let mut panel = 0;
        for clip in clips {
            for (i, at) in clip.clone().enumerate() {
                gather(strips, rows, at, got);
                rms_norm(s, norm, got, row);
                if scale != 1.0 {
                    row.iter_mut().for_each(|v| *v *= scale);
                }
                if let Some(turns) = turns {
                    rotate(s, &turns[i * head..][..head], row);
                }
                match &mut to {
                    Placed::InRows(to) => to[at * head..][..head].copy_from_slice(row),
                    Placed::Panels(to) => {
                        let to = to[panel + i / STRIP * STRIP * head..].as_chunks_mut::<STRIP>().0;
                        to.iter_mut().zip(row.iter()).for_each(|(to, v)| to[i % STRIP] = *v);
                    }
                }
            }
            panel += clip.len().next_multiple_of(STRIP) * head;
        }
    }
}

/// `[head][row][head size]` back into whole rows.
pub struct Join<'a> {
    pub heads: &'a [f32],
    pub head: usize,
    pub rows: usize,
    pub first: usize,
    pub tmp: &'a mut [f32],
    pub to: Rows<'a>,
}

impl Kernel for Join<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let Join { heads, head, rows, first, tmp, mut to } = self;
        let width = heads.len() / rows;
        for i in 0..to.len() {
            for (h, out) in tmp[..width].chunks_exact_mut(head).enumerate() {
                out.copy_from_slice(&heads[(h * rows + first + i) * head..][..head]);
            }
            to.put(s, i, &tmp[..width]);
        }
    }
}

struct Depth<'a> {
    weight: &'a [Strip; KERNEL],
    bias: &'a Strip,
    clips: &'a [Range<usize>],
    tmp: &'a mut [f32],
    x: &'a mut [Strip],
}

impl Kernel for Depth<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        const SIDE: usize = KERNEL / 2;
        let tmp = self.tmp.as_chunks_mut::<STRIP>().0;
        for clip in self.clips {
            let n = clip.len();
            let padded = &mut tmp[..n + 2 * SIDE];
            padded[..SIDE].fill([0.0; STRIP]);
            padded[SIDE..SIDE + n].copy_from_slice(&self.x[clip.clone()]);
            padded[SIDE + n..].fill([0.0; STRIP]);
            depthwise(s, padded, self.weight, self.bias, &mut self.x[clip.clone()]);
        }
    }
}
