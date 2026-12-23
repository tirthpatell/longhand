//! Reads the weights and lays them out for the kernels, as bytes with one step per column or as they are in the file.

use crate::config::{Config, INNER, KERNEL, SUB};
use crate::error::{Error, Result, bad};
use crate::kernels::{Finish, STRIP, Strip, halves};
use crate::native::{Buf, Isa, Kernel, Pool, Simd};
use crate::parts::Parts;
use crate::tensors::{Place, Tensors};
use std::path::Path;
use std::sync::{Mutex, PoisonError};

/// A matrix of `deep` inputs and `cols` outputs, both in whole strips.
#[derive(Clone, Copy)]
pub struct Mat {
    /// Where its strips start, counted in weights.
    at: usize,
    /// Where they start in `Model::finish`.
    first: usize,
    pub deep: usize,
    pub cols: usize,
}

impl Mat {
    pub fn strips(&self) -> usize {
        self.cols / STRIP
    }
}

/// `down(silu(gate(x)) * up(x))`
pub struct FeedForward {
    pub norm: Vec<f32>,
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
}

pub struct Attention {
    pub norm: Vec<f32>,
    pub q: Mat,
    pub k: Mat,
    pub v: Mat,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub out: Mat,
}

pub struct EncoderLayer {
    pub ff1: FeedForward,
    pub attention: Attention,
    pub conv_norm: Vec<f32>,
    /// Twice as many outputs as inputs; the second half gates the first.
    pub point1: Mat,
    /// `[channel strip][tap][channel]`, with the batch normalisation that follows worked in.
    pub depth: Vec<[Strip; KERNEL]>,
    pub depth_bias: Vec<Strip>,
    pub point2: Mat,
    pub ff2: FeedForward,
}

pub struct DecoderLayer {
    pub own: Attention,
    pub cross: Attention,
    pub ff: FeedForward,
}

/// A 3x3 convolution with one input channel per output channel: `[channel strip][tap][channel]`.
pub struct Conv3 {
    pub weight: Vec<[Strip; 9]>,
    pub bias: Vec<Strip>,
}

/// A 1x1 convolution over 256 channels: `[output strip][input][output]`.
pub struct Conv1 {
    pub weight: Vec<Strip>,
    pub bias: Vec<Strip>,
}

pub struct Model {
    pub config: Config,
    pub exact: bool,
    bytes: Buf<i8>,
    halves: Buf<u16>,
    finish: Vec<Finish>,
    pub conv0: Conv3,
    pub depth1: Conv3,
    pub point1: Conv1,
    pub depth2: Conv3,
    pub point2: Conv1,
    pub project: Mat,
    pub encoder: Vec<EncoderLayer>,
    pub encoder_norm: Vec<f32>,
    pub bridge: Mat,
    /// `[token][width]` as brain floats.
    embed: Buf<u16>,
    pub decoder: Vec<DecoderLayer>,
    pub decoder_norm: Vec<f32>,
    /// The embedding once more, as a matrix from the decoder's width to the tokens.
    pub logits: Mat,
}

impl Model {
    pub fn load(dir: &Path, exact: bool, isa: Isa, pool: &mut Pool) -> Result<Model> {
        let config = Config::read(&dir.join("config.json"))?;
        let t = Tensors::open(&dir.join("model.safetensors"))?;
        let mut p = Plan { t: &t, mats: Vec::new(), weights: 0, finish: Vec::new() };
        let (e, d) = (config.encoder, config.decoder);
        let encoder = (0..e.layers).map(|i| p.encoder_layer(i, &config)).collect::<Result<_>>()?;
        let decoder = (0..d.layers).map(|i| p.decoder_layer(i, &config)).collect::<Result<_>>()?;
        const EMBED: &str = "transf_decoder._decoder.embedding.token_embedding.weight";
        let conv = |i: usize, shape: &[usize]| -> Result<(Vec<f32>, Vec<Strip>)> {
            let name = format!("encoder.pre_encode.conv.{i}");
            Ok((t.floats(&format!("{name}.weight"), shape)?, strips(&t.floats(&format!("{name}.bias"), &[SUB])?)))
        };
        let conv3 = |i| conv(i, &[SUB, 1, 3, 3]).map(|(w, bias)| Conv3 { weight: taps(&w), bias });
        let conv1 = |i| conv(i, &[SUB, SUB, 1, 1]).map(|(w, bias)| Conv1 { weight: taps::<SUB>(&w).into_flattened(), bias });
        let mut model = Model {
            config,
            exact,
            bytes: Buf::default(),
            halves: Buf::default(),
            finish: Vec::new(),
            conv0: conv3(0)?,
            depth1: conv3(2)?,
            point1: conv1(3)?,
            depth2: conv3(5)?,
            point2: conv1(6)?,
            project: p.mat("encoder.pre_encode.out", INNER, e.width, &[], true)?,
            encoder,
            encoder_norm: t.floats("encoder.final_norm.weight", &[e.width])?,
            bridge: p.mat("transf_decoder._decoder.encoder_bridge", e.width, d.width, &[], false)?,
            embed: Buf::default(),
            decoder,
            decoder_norm: t.floats("transf_decoder._decoder.final_norm.weight", &[d.width])?,
            logits: p.mat("transf_decoder._decoder.embedding.token_embedding", d.width, d.vocab, &[], false)?,
        };
        let memory = |e| Error::Io("cannot allocate the weights".into(), e);
        if exact {
            model.halves = Buf::new(p.weights).map_err(memory)?;
        } else {
            model.bytes = Buf::new(p.weights).map_err(memory)?;
        }
        model.finish = std::mem::take(&mut p.finish);
        p.fill(isa, pool, &mut model)?;
        model.embed = Buf::new(d.vocab * d.width).map_err(memory)?;
        let place = t.find(EMBED, &[d.vocab, d.width])?;
        for (i, part) in model.embed.chunks_mut(1 << 18).enumerate() {
            t.read(place, i << 18, &mut Vec::new(), part)?;
        }
        Ok(model)
    }

    /// One strip of a matrix in bytes: `[input / 4][column][input % 4]`.
    pub fn quads(&self, m: &Mat, strip: usize) -> &[[i8; 64]] {
        let size = m.deep * STRIP;
        self.bytes[m.at + strip * size..][..size].as_chunks::<64>().0
    }

    /// One strip of a matrix in brain floats: `[input][column]`.
    pub fn halves(&self, m: &Mat, strip: usize) -> &[[u16; STRIP]] {
        let size = m.deep * STRIP;
        self.halves[m.at + strip * size..][..size].as_chunks::<STRIP>().0
    }

    pub fn finish(&self, m: &Mat, strip: usize) -> &Finish {
        &self.finish[m.first + strip]
    }

    pub fn embed(&self, token: u32, out: &mut [f32]) {
        for (o, h) in out.iter_mut().zip(&self.embed[token as usize * self.config.decoder.width..]) {
            *o = f32::from_bits((*h as u32) << 16);
        }
    }
}

fn strips(x: &[f32]) -> Vec<Strip> {
    x.as_chunks::<STRIP>().0.to_vec()
}

/// `[channel][tap]` turned into `[channel strip][tap][channel]`.
fn taps<const N: usize>(w: &[f32]) -> Vec<[Strip; N]> {
    w.chunks_exact(N * STRIP).map(|w| std::array::from_fn(|tap| std::array::from_fn(|c| w[c * N + tap]))).collect()
}

struct Plan<'a> {
    t: &'a Tensors,
    mats: Vec<(Mat, Place)>,
    weights: usize,
    finish: Vec<Finish>,
}

impl Plan<'_> {
    /// `extra` are further dimensions of one that a convolution's weights have in the file.
    fn mat(&mut self, name: &str, deep: usize, cols: usize, extra: &[usize], bias: bool) -> Result<Mat> {
        let shape = [&[cols, deep], extra].concat();
        let place = self.t.find(&format!("{name}.weight"), &shape)?;
        let m = Mat { at: self.weights, first: self.finish.len(), deep, cols };
        self.weights += deep * cols;
        if bias {
            let bias = strips(&self.t.floats(&format!("{name}.bias"), &[cols])?);
            self.finish.extend(bias.into_iter().map(|bias| Finish { bias, ..Finish::NONE }));
        } else {
            self.finish.resize(m.first + m.strips(), Finish::NONE);
        }
        self.mats.push((m, place));
        Ok(m)
    }

    fn feed_forward(&mut self, name: &str, norm: &str, width: usize, inner: usize, bias: bool) -> Result<FeedForward> {
        Ok(FeedForward {
            norm: self.t.floats(norm, &[width])?,
            gate: self.mat(&format!("{name}.gate_proj"), width, inner, &[], bias)?,
            up: self.mat(&format!("{name}.up_proj"), width, inner, &[], bias)?,
            down: self.mat(&format!("{name}.down_proj"), inner, width, &[], bias)?,
        })
    }

    fn encoder_layer(&mut self, i: usize, c: &Config) -> Result<EncoderLayer> {
        let (width, inner, head) = (c.encoder.width, c.encoder.inner, c.encoder.head());
        let at = |part: &str| format!("encoder.layers.{i}.{part}");
        let t = self.t;
        let ff1 = self.feed_forward(&at("feed_forward1"), &at("norm_feed_forward1.weight"), width, inner, true)?;
        let attention = Attention {
            norm: t.floats(&at("norm_self_att.weight"), &[width])?,
            q: self.mat(&at("self_attn.linear_q"), width, width, &[], false)?,
            k: self.mat(&at("self_attn.linear_k"), width, width, &[], false)?,
            v: self.mat(&at("self_attn.linear_v"), width, width, &[], false)?,
            q_norm: t.floats(&at("self_attn.q_norm.weight"), &[head])?,
            k_norm: t.floats(&at("self_attn.k_norm.weight"), &[head])?,
            out: self.mat(&at("self_attn.linear_out"), width, width, &[], true)?,
        };
        let batch = |part: &str| t.floats(&at(&format!("conv.batch_norm.{part}")), &[width]);
        let (scale, shift, mean, var) = (batch("weight")?, batch("bias")?, batch("running_mean")?, batch("running_var")?);
        let mut depth = t.floats(&at("conv.depthwise_conv.weight"), &[width, 1, KERNEL])?;
        let mut bias = t.floats(&at("conv.depthwise_conv.bias"), &[width])?;
        for c in 0..width {
            let factor = scale[c] / (var[c].max(0.0) + 1e-5).sqrt();
            depth[c * KERNEL..][..KERNEL].iter_mut().for_each(|w| *w *= factor);
            bias[c] = (bias[c] - mean[c]) * factor + shift[c];
        }
        Ok(EncoderLayer {
            ff1,
            attention,
            conv_norm: t.floats(&at("norm_conv.weight"), &[width])?,
            point1: self.mat(&at("conv.pointwise_conv1"), width, 2 * width, &[1], true)?,
            depth: taps(&depth),
            depth_bias: strips(&bias),
            point2: self.mat(&at("conv.pointwise_conv2"), width, width, &[1], true)?,
            ff2: self.feed_forward(&at("feed_forward2"), &at("norm_feed_forward2.weight"), width, inner, true)?,
        })
    }

    fn attention(&mut self, name: &str, norm: &str, c: &Config, shared: usize) -> Result<Attention> {
        let d = c.decoder;
        let (all, keys) = (d.heads * d.head, shared * d.head);
        Ok(Attention {
            norm: self.t.floats(norm, &[d.width])?,
            q: self.mat(&format!("{name}.q_proj"), d.width, all, &[], false)?,
            k: self.mat(&format!("{name}.k_proj"), d.width, keys, &[], false)?,
            v: self.mat(&format!("{name}.v_proj"), d.width, keys, &[], false)?,
            q_norm: self.t.floats(&format!("{name}.q_norm.weight"), &[d.head])?,
            k_norm: self.t.floats(&format!("{name}.k_norm.weight"), &[d.head])?,
            out: self.mat(&format!("{name}.o_proj"), all, d.width, &[], false)?,
        })
    }

    fn decoder_layer(&mut self, i: usize, c: &Config) -> Result<DecoderLayer> {
        let at = |part: &str| format!("transf_decoder._decoder.layers.{i}.{part}");
        Ok(DecoderLayer {
            own: self.attention(&at("self_attention"), &at("self_norm.weight"), c, c.decoder.shared)?,
            cross: self.attention(&at("cross_attention"), &at("cross_norm.weight"), c, c.decoder.heads)?,
            ff: self.feed_forward(&at("ffn"), &at("ffn_norm.weight"), c.decoder.width, c.decoder.inner, false)?,
        })
    }

    /// Reads and converts all matrices, a few strips at a time on every thread.
    fn fill(&self, isa: Isa, pool: &mut Pool, model: &mut Model) -> Result<()> {
        const AT_ONCE: usize = 8;
        let mut jobs = Vec::new();
        for (m, place) in &self.mats {
            let runs = (0..m.strips()).step_by(AT_ONCE).map(|first| (m, *place, first, AT_ONCE.min(m.strips() - first)));
            jobs.extend(runs);
        }
        let exact = model.exact;
        let sizes = || jobs.iter().map(|(m, _, _, count)| count * STRIP * m.deep);
        let bytes = Parts::sizes(&mut model.bytes, sizes());
        let halves = Parts::sizes(&mut model.halves, sizes());
        let finish = Parts::sizes(&mut model.finish, jobs.iter().map(|j| j.3));
        let failed = Mutex::new(None);
        let work: Vec<Mutex<(Vec<u8>, Vec<u16>)>> = (0..pool.threads()).map(|_| Mutex::default()).collect();
        pool.run(jobs.len(), &|i, worker| {
            let (m, place, first, count) = jobs[i];
            let mut work = work[worker].lock().unwrap_or_else(PoisonError::into_inner);
            let (raw, x) = &mut *work;
            x.resize(count * STRIP * m.deep, 0);
            let done = self.t.read(place, first * STRIP * m.deep, raw, x).and_then(|()| {
                let sound = if exact {
                    isa.run(Turn { x, deep: m.deep, out: halves.take(i) })
                } else {
                    isa.run(Pack { x, deep: m.deep, out: bytes.take(i), finish: finish.take(i) })
                };
                if sound { Ok(()) } else { bad("the weights have values that are not numbers") }
            });
            if let Err(e) = done {
                *failed.lock().unwrap_or_else(PoisonError::into_inner) = Some(e);
            }
        });
        failed.into_inner().unwrap_or_else(PoisonError::into_inner).map_or(Ok(()), Err)
    }
}

fn is_number(h: u16) -> bool {
    h & 0x7f80 != 0x7f80
}

/// `[column][input]` into strips of `[input][column]`.
struct Turn<'a> {
    x: &'a [u16],
    deep: usize,
    out: &'a mut [u16],
}

impl Kernel for Turn<'_> {
    type Out = bool;
    #[inline(always)]
    fn run<S: Simd>(self, _: S) -> bool {
        for (x, out) in self.x.chunks_exact(STRIP * self.deep).zip(self.out.chunks_exact_mut(STRIP * self.deep)) {
            for (k, o) in out.as_chunks_mut::<STRIP>().0.iter_mut().enumerate() {
                *o = std::array::from_fn(|c| x[c * self.deep + k]);
            }
        }
        self.x.iter().all(|&h| is_number(h))
    }
}

/// `[column][input]` into strips of bytes, with each column's step and sum.
struct Pack<'a> {
    x: &'a [u16],
    deep: usize,
    out: &'a mut [i8],
    finish: &'a mut [Finish],
}

impl Kernel for Pack<'_> {
    type Out = bool;
    #[inline(always)]
    fn run<S: Simd>(self, s: S) -> bool {
        let Pack { x, deep, out, finish } = self;
        let mut fine = true;
        for ((x, out), finish) in x.chunks_exact(STRIP * deep).zip(out.chunks_exact_mut(STRIP * deep)).zip(finish) {
            let (out, _) = out.as_chunks_mut::<64>();
            for (c, x) in x.chunks_exact(deep).enumerate() {
                let (x, _) = x.as_chunks::<16>();
                let zero = s.splat(0.0);
                let mut top = [zero; 2];
                for x in x {
                    let (x0, x1) = halves(x);
                    let (v0, v1) = (s.load_bf16(x0), s.load_bf16(x1));
                    top[0] = s.max(s.max(v0, s.sub(zero, v0)), top[0]);
                    top[1] = s.max(s.max(v1, s.sub(zero, v1)), top[1]);
                }
                let mut lanes = [0.0; 8];
                s.store(&mut lanes, s.max(top[0], top[1]));
                let top = lanes.into_iter().fold(0.0, f32::max);
                fine &= top.is_finite() && x.iter().flatten().all(|&h| is_number(h));
                let step = if top > 0.0 { top / 127.0 } else { 1.0 };
                let (inverse, middle) = (s.splat(1.0 / step), s.isplat(128));
                let mut sum = 0i32;
                for (x, out) in x.as_chunks::<2>().0.iter().zip(out.as_chunks_mut::<8>().0) {
                    let ((x0, x1), (x2, x3)) = (halves(&x[0]), halves(&x[1]));
                    let x0 = s.iadd(s.round(s.mul(s.load_bf16(x0), inverse)), middle);
                    let x1 = s.iadd(s.round(s.mul(s.load_bf16(x1), inverse)), middle);
                    let x2 = s.iadd(s.round(s.mul(s.load_bf16(x2), inverse)), middle);
                    let x3 = s.iadd(s.round(s.mul(s.load_bf16(x3), inverse)), middle);
                    let mut b = [0u8; 32];
                    s.store_u8(&mut b, [x0, x1, x2, x3]);
                    let b = b.map(|b| (b ^ 0x80) as i8);
                    sum += b.iter().map(|&b| b as i32).sum::<i32>();
                    for (b, out) in b.as_chunks::<4>().0.iter().zip(out) {
                        out[4 * c..][..4].copy_from_slice(b);
                    }
                }
                finish.scale[c] = step;
                finish.sums[c] = sum;
            }
        }
        fine
    }
}
