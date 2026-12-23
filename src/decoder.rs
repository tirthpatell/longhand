//! Writes the text token by token, for several clips at once.

use crate::config::{DecoderSize, MOST_HEAD};
use crate::encoder::{Encoded, Heads, Join, Placed};
use crate::error::Result;
use crate::flow::{Attend, Feed, Input, Product, ProductTo, Rows, Scratch, alloc, gather};
use crate::kernels::{ROWS, STRIP, Strip, Then, exp, rms_norm, rotate, turns};
use crate::model::{Attention, DecoderLayer, FeedForward, Mat, Model};
use crate::native::{Buf, Isa, Kernel, Pool, Simd};
use crate::parts::Parts;
use crate::search::{Next, PATHS, Phrases, Search};
use crate::{Cancel, Probe};
use std::sync::atomic::{AtomicBool, Ordering};

struct Token {
    clip: usize,
    /// Which past it follows: `PATHS` for each clip if there is a word list, else one.
    slot: usize,
    position: usize,
    id: u32,
    /// Whether what follows it is asked for.
    asks: bool,
}

/// Keys and values of the self-attention.
struct Memory {
    /// `[layer][head][slot][position / 16][head size][position % 16]`
    keys: Buf<f32>,
    /// `[layer][head][slot][channel strip][position][channel]`
    values: Buf<f32>,
    slots: usize,
    /// Positions there is room for.
    room: usize,
}

/// Keys and values of the cross-attention.
struct Heard {
    /// `[layer][head][clip][frame / 16][head size][frame % 16]`
    keys: Buf<f32>,
    /// `[layer][head][channel strip][row][channel]`
    values: Buf<f32>,
    /// Where each clip's keys start within a head's.
    panels: Vec<usize>,
    /// Size of a head's keys.
    padded: usize,
}

struct Run<'a> {
    isa: Isa,
    pool: &'a mut Pool,
    model: &'a Model,
    encoded: &'a Encoded,
    memory: Memory,
    heard: Heard,
    turns: Vec<f32>,
    feed: Feed,
    strips: Buf<f32>,
    /// An attention's results, `[head][row][head size]`.
    joined: Buf<f32>,
    row: Vec<f32>,
    scratch: Scratch,
    x: Vec<f32>,
    /// `[strip][clip][token]`
    logits: Vec<Strip>,
}

/// What to write, besides what is heard.
pub struct Order<'a> {
    pub prompt: &'a [u32],
    pub phrases: &'a Phrases,
    /// Whether a token is more of the word before it.
    pub goes_on: &'a dyn Fn(u32) -> bool,
    /// Tokens for each clip at most.
    pub most: &'a [usize],
    /// What each clip probably says. It changes only the time it takes: many tokens are checked in one step.
    pub drafts: &'a [&'a [u32]],
}

/// Tokens of a draft checked in one step.
const AHEAD: usize = 24;

/// Follows a draft next to the tokens really chosen.
struct Guide<'a> {
    draft: &'a [u32],
    /// Where the draft goes on, if the last tokens were found in it.
    at: Option<usize>,
    /// How many of its tokens are worth checking next: few after a wrong one, soon all again.
    reach: usize,
}

impl Guide<'_> {
    fn new(draft: &[u32]) -> Guide<'_> {
        Guide { draft, at: Some(0), reach: AHEAD }
    }

    fn ahead(&self, most: usize) -> &[u32] {
        self.at.map_or(&[], |at| &self.draft[at..self.draft.len().min(at + most.min(self.reach))])
    }

    /// The path now ends with these tokens.
    fn follow(&mut self, tokens: &[u32]) {
        let Some(&last) = tokens.last() else { return };
        if let Some(at) = self.at.filter(|&at| self.draft.get(at) == Some(&last)) {
            self.at = Some(at + 1);
            self.reach = (self.reach * 2).min(AHEAD);
            return;
        }
        if self.at.is_some() {
            self.reach = (self.reach / 4).max(1);
        }
        // After a difference it goes on where the last two tokens stand in the draft, at about the same place.
        let [.., a, b] = *tokens else { return self.at = None };
        let near = |end: &usize| end.abs_diff(tokens.len());
        let found = self.draft.windows(2).enumerate().filter(|(_, w)| **w == [a, b]).map(|(i, _)| i + 2);
        self.at = found.min_by_key(near);
    }
}

/// The tokens of each clip.
pub fn write(isa: Isa, pool: &mut Pool, model: &Model, encoded: &Encoded, order: &Order<'_>, cancel: &Cancel, probe: Probe<'_>) -> Result<Vec<Vec<u32>>> {
    let size = model.config.decoder;
    let clips = encoded.clips.len();
    let paths = if order.phrases.is_empty() { 1 } else { PATHS };
    let room = order.prompt.len() + order.most.iter().max().copied().unwrap_or(0);
    let ahead = if order.drafts.iter().any(|d| !d.is_empty()) { AHEAD } else { 0 };
    let rows = (clips * order.prompt.len()).max(clips * paths) + clips * ahead;
    let mut run = Run::new(isa, pool, model, encoded, clips * paths, room, rows)?;
    let mut searches: Vec<Search> = order.most.iter().map(|&most| Search::new(order.phrases, model.config.end, most, order.goes_on)).collect();
    let mut guides: Vec<Guide> = (0..clips).map(|c| Guide::new(order.drafts.get(c).copied().unwrap_or_default())).collect();
    let is_live = |s: &Search| s.live().next().is_some();
    let mut tokens = Vec::new();
    for clip in (0..clips).filter(|&c| is_live(&searches[c])) {
        let said = guides[clip].ahead(order.most[clip].saturating_sub(1));
        let first = order.prompt.iter().chain(said).enumerate();
        tokens.extend(first.map(|(position, &id)| Token { clip, slot: clip * paths, position, id, asks: position + 1 >= order.prompt.len() }));
    }
    let mut step = 0;
    while !tokens.is_empty() {
        cancel.check()?;
        probe("step", &[tokens.len() as f32]);
        let best = run.step(&tokens, paths > 1, step, probe);
        step += 1;
        let mut done = 0;
        let mut next = Vec::new();
        for (clip, search) in searches.iter_mut().enumerate() {
            let asked = tokens.iter().filter(|t| t.clip == clip && t.asks).count();
            let rows = done..done + asked;
            done = rows.end;
            let logits = &run.logits[..size.vocab / STRIP * best.len()];
            let said: Vec<Said> = rows.map(|row| Said { logits, rows: best.len(), row, best: best[row] }).collect();
            // One token on every path, or several of the draft on the only one.
            let mut said = &said[..];
            while !said.is_empty() {
                let paths_before = search.live().count();
                let copies = search.advance(&said[..paths_before]);
                said = &said[paths_before..];
                // A path's memory lacks its last token, which is computed with the next step.
                let kept = order.prompt.len() + search.live().map(|p| p.tokens.len()).max().unwrap_or(1) - 1;
                for c in &copies {
                    run.memory.copy(&size, clip * paths + c.from, clip * paths + c.to, kept);
                }
                let mut live = search.live();
                let (Some(only), None) = (live.next(), live.next()) else {
                    guides[clip].at = None;
                    break;
                };
                let guessed = guides[clip].ahead(1).first() == only.tokens.last();
                guides[clip].follow(&only.tokens);
                if !guessed || !copies.is_empty() {
                    break;
                }
            }
            let alone = search.live().count() == 1;
            for p in search.live() {
                let Some(&id) = p.tokens.last() else { continue };
                let slot = clip * paths + p.slot;
                let position = order.prompt.len() + p.tokens.len() - 1;
                next.push(Token { clip, slot, position, id, asks: true });
                if alone && !p.is_held() {
                    let ahead = guides[clip].ahead(order.most[clip] - p.tokens.len());
                    next.extend(ahead.iter().enumerate().map(|(i, &id)| Token { clip, slot, position: position + 1 + i, id, asks: true }));
                }
            }
        }
        tokens = next;
    }
    Ok(searches.into_iter().map(Search::result).collect())
}

/// The likeliest token of one row, its logit, and the logarithm by which the logits exceed log probabilities.
#[derive(Clone, Copy)]
struct Best {
    token: u32,
    logit: f32,
    excess: f32,
}

/// One row of the logits, `[strip][row][token]`.
struct Said<'a> {
    logits: &'a [Strip],
    rows: usize,
    row: usize,
    best: Best,
}

impl Next for Said<'_> {
    fn best(&self) -> (u32, f32) {
        (self.best.token, self.best.logit - self.best.excess)
    }

    fn of(&self, token: u32) -> f32 {
        let token = token as usize;
        self.logits[token / STRIP * self.rows + self.row][token % STRIP] - self.best.excess
    }
}

impl Memory {
    /// Makes one past the same as another, up to `positions`.
    fn copy(&mut self, size: &DecoderSize, from: usize, to: usize, positions: usize) {
        let one = self.room * size.head;
        for of_head in 0..size.layers * size.shared {
            let at = |slot: usize| (of_head * self.slots + slot) * one;
            let keys = positions.next_multiple_of(STRIP) * size.head;
            self.keys.copy_within(at(from)..at(from) + keys, at(to));
            for strip in 0..size.head / STRIP {
                let start = at(from) + strip * self.room * STRIP;
                self.values.copy_within(start..start + positions * STRIP, at(to) + strip * self.room * STRIP);
            }
        }
    }
}

/// Keys and values of the encoder's output for every decoder layer.
fn hear(isa: Isa, pool: &mut Pool, model: &Model, encoded: &Encoded) -> Result<Heard> {
    let size = model.config.decoder;
    let (rows, head) = (encoded.rows, size.head);
    let mut padded = 0;
    let panels = encoded
        .clips
        .iter()
        .map(|c| {
            let first = padded;
            padded += c.len().next_multiple_of(STRIP) * head;
            first
        })
        .collect();
    let heads = size.layers * size.heads;
    let mut heard = Heard { keys: alloc(heads * padded)?, values: alloc(heads * rows * head)?, panels, padded };
    let scratch = Scratch::new(pool.threads(), rows * head + head)?;
    let keys = Parts::new(&mut heard.keys, padded);
    let values = Parts::new(&mut heard.values, rows * head);
    let x = encoded.feed.input(rows);
    pool.run(2 * heads, &|i, worker| {
        let (at, head_number) = (i / 2, i / 2 % size.heads);
        let l = &model.decoder[at / size.heads].cross;
        let of = |mat| Product { model, x, mat, first: head_number * head / STRIP, then: Then::Keep };
        if i % 2 == 0 {
            isa.run(ProductTo(of(&l.v), values.take(at).as_chunks_mut::<STRIP>().0));
            return;
        }
        let mut scratch = scratch.get(worker);
        let (strips, row) = scratch.split_at_mut(rows * head);
        let strips = strips.as_chunks_mut::<STRIP>().0;
        isa.run(ProductTo(of(&l.k), &mut *strips));
        let to = Placed::Panels(keys.take(at));
        isa.run(Heads { strips, rows, clips: &encoded.clips, norm: &l.k_norm, scale: 1.0, turns: None, row, to });
    });
    drop((keys, values));
    Ok(heard)
}

impl<'a> Run<'a> {
    /// For at most `rows` tokens at a time.
    fn new(isa: Isa, pool: &'a mut Pool, model: &'a Model, encoded: &'a Encoded, slots: usize, room: usize, rows: usize) -> Result<Run<'a>> {
        let size = model.config.decoder;
        let room = room.next_multiple_of(STRIP);
        let frames = encoded.clips.iter().map(|c| c.len().next_multiple_of(STRIP)).max().unwrap_or(0);
        let widest = size.width.max(size.inner).max(size.heads * size.head);
        let own = size.layers * slots * size.shared * room * size.head;
        let scratch = Scratch::new(pool.threads(), ROWS * frames.max(room) + (3 * rows + 1) * size.heads * size.head)?;
        let heard = hear(isa, pool, model, encoded)?;
        Ok(Run {
            isa,
            pool,
            model,
            encoded,
            memory: Memory { keys: alloc(own)?, values: alloc(own)?, slots, room },
            heard,
            turns: turns(room, size.head),
            feed: Feed::new(model.exact, rows, widest)?,
            strips: alloc(rows * widest)?,
            joined: alloc(rows * size.heads * size.head)?,
            row: vec![0.0; widest],
            scratch,
            x: vec![0.0; rows * size.width],
            logits: vec![[0.0; STRIP]; rows * size.vocab / STRIP],
        })
    }

    /// Computes these tokens and returns the likeliest next one after each that asks. The probabilities are only worked out if `weigh` is
    /// set.
    fn step(&mut self, tokens: &[Token], weigh: bool, number: usize, probe: Probe<'_>) -> Vec<Best> {
        let (isa, model) = (self.isa, self.model);
        let (rows, width) = (tokens.len(), model.config.decoder.width);
        for (t, x) in tokens.iter().zip(self.x.chunks_exact_mut(width)) {
            model.embed(t.id, x);
        }
        for (i, layer) in model.decoder.iter().enumerate() {
            self.layer(i, layer, tokens);
        }
        let last: Vec<usize> = (0..rows).filter(|&i| tokens[i].asks).collect();
        for (row, &from) in last.iter().enumerate() {
            let to = &mut self.feed.parts(last.len(), width, last.len()).take_all();
            isa.run(Normed { x: &self.x[from * width..][..width], norm: &model.decoder_norm, row, tmp: &mut self.row, to });
        }
        self.best(last.len(), weigh, number, probe)
    }

    fn best(&mut self, rows: usize, weigh: bool, number: usize, probe: Probe<'_>) -> Vec<Best> {
        let (isa, model) = (self.isa, self.model);
        let mat = &model.logits;
        let x = self.feed.input(rows);
        let count = SHARES * self.pool.threads();
        let run = |i: usize| mat.strips() * i / count..mat.strips() * (i + 1) / count;
        let parts = Parts::sizes(&mut self.logits, (0..count).map(|i| run(i).len() * rows));
        let mut top = vec![(f32::MIN, 0u32, 0f32); count * rows];
        let tops = Parts::new(&mut top, rows);
        shares(self.pool, count, &|i, _| {
            let (first, out, top) = (run(i).start, parts.take(i), tops.take(i));
            isa.run(ProductTo(Product { model, x, mat, first, then: Then::Keep }, &mut *out));
            for (k, out) in out.chunks_exact(rows).enumerate() {
                for (out, top) in out.iter().zip(&mut *top) {
                    if out.iter().fold(f32::MIN, |a, &b| if b > a { b } else { a }) > top.0 {
                        for (c, &v) in out.iter().enumerate() {
                            if v > top.0 {
                                *top = (v, ((first + k) * STRIP + c) as u32, 0.0);
                            }
                        }
                    }
                }
            }
            for (row, top) in top.iter_mut().enumerate().filter(|_| weigh) {
                top.2 = isa.run(SumExp { strips: out, rows, row, top: top.0 });
            }
        });
        drop((parts, tops));
        if rows == 1 {
            probe(&format!("logits{number}"), self.logits[..mat.strips()].as_flattened());
        }
        let best = |row: usize| {
            let of_row = || top.iter().skip(row).step_by(rows);
            let (logit, token, _) = of_row().fold((f32::MIN, 0, 0.0), |a, &b| if b.0 > a.0 { b } else { a });
            let sum: f32 = of_row().map(|t| (t.0 - logit).exp() * t.2).sum();
            Best { token, logit, excess: if weigh { logit + sum.ln() } else { 0.0 } }
        };
        (0..rows).map(best).collect()
    }

    fn layer(&mut self, number: usize, l: &DecoderLayer, tokens: &[Token]) {
        let rows = tokens.len();
        self.normed(&l.own.norm, rows);
        self.own_attention(number, &l.own, tokens);
        self.add(rows, l.own.out.cols);
        self.normed(&l.cross.norm, rows);
        self.cross_attention(number, &l.cross, tokens);
        self.add(rows, l.cross.out.cols);
        self.normed(&l.ff.norm, rows);
        self.feed_forward(&l.ff, rows);
        self.add(rows, l.ff.down.cols);
    }

    fn normed(&mut self, norm: &[f32], rows: usize) {
        let width = norm.len();
        let to = &mut self.feed.parts(rows, width, rows).take_all();
        for (row, x) in self.x.chunks_exact(width).take(rows).enumerate() {
            self.isa.run(Normed { x, norm, row, tmp: &mut self.row, to });
        }
    }

    /// `x += strips`
    fn add(&mut self, rows: usize, width: usize) {
        let strips = self.strips.as_chunks::<STRIP>().0;
        for (row, x) in self.x.chunks_exact_mut(width).take(rows).enumerate() {
            for (k, x) in x.as_chunks_mut::<STRIP>().0.iter_mut().enumerate() {
                x.iter_mut().zip(&strips[k * rows + row]).for_each(|(x, a)| *x += a);
            }
        }
    }

    /// Several products of the same rows, one after the other in `strips`. The results of `over` go into the first one's.
    fn products(&mut self, rows: usize, mats: &[&Mat], over: Option<&Mat>) {
        let (isa, model) = (self.isa, self.model);
        let x = self.feed.input(rows);
        products(isa, self.pool, model, x, mats, over, &mut self.strips);
    }

    fn feed_forward(&mut self, f: &FeedForward, rows: usize) {
        self.products(rows, &[&f.gate], Some(&f.up));
        let to = &mut self.feed.parts(rows, f.down.deep, rows).take_all();
        let strips = self.strips.as_chunks::<STRIP>().0;
        for row in 0..rows {
            self.isa.run(Gathered { strips, rows, row, tmp: &mut self.row, to });
        }
        self.products(rows, &[&f.down], None);
    }

    /// The heads' results are in `joined`; multiplies them by the attention's last matrix.
    fn finish_attention(&mut self, l: &Attention, rows: usize) {
        let to = self.feed.parts(rows, l.out.deep, rows).take_all();
        let heads = &self.joined[..rows * l.out.deep];
        self.isa.run(Join { heads, head: l.q_norm.len(), rows, first: 0, tmp: &mut self.row, to });
        self.products(rows, &[&l.out], None);
    }

    fn own_attention(&mut self, number: usize, l: &Attention, tokens: &[Token]) {
        let (rows, isa, model, turns, scratch) = (tokens.len(), self.isa, self.model, &self.turns, &self.scratch);
        let size = model.config.decoder;
        let (head, room, each, slots) = (size.head, self.memory.room, size.heads / size.shared, self.memory.slots);
        let x = self.feed.input(rows);
        let layer = size.shared * slots * room * head;
        let keys = Parts::new(&mut self.memory.keys[number * layer..][..layer], slots * room * head);
        let values = Parts::new(&mut self.memory.values[number * layer..][..layer], slots * room * head);
        let joined = Parts::new(&mut self.joined, each * rows * head);
        shares(self.pool, size.shared, &|h, worker| {
            let (keys, values, joined) = (keys.take(h), values.take(h), joined.take(h));
            let mut scratch = scratch.get(worker);
            let (q, rest) = scratch.split_at_mut(each * rows * head);
            let (k, rest) = rest.split_at_mut(rows * head);
            let (v, rest) = rest.split_at_mut(rows * head);
            let (queries, rest) = rest.split_at_mut(each * head);
            let (q, k, v) = (q.as_chunks_mut::<STRIP>().0, k.as_chunks_mut::<STRIP>().0, v.as_chunks_mut::<STRIP>().0);
            let of = |mat, first| Product { model, x, mat, first: first * head / STRIP, then: Then::Keep };
            isa.run(ProductTo(of(&l.q, h * each), &mut *q));
            isa.run(ProductTo(of(&l.k, h), &mut *k));
            isa.run(ProductTo(of(&l.v, h), &mut *v));
            for (row, t) in tokens.iter().enumerate() {
                let turn = Some(&turns[t.position * head..][..head]);
                let at = t.slot * room * head;
                let key = &mut queries[..head];
                isa.run(Turned { strips: k, rows, row, norm: &l.k_norm, turn, scale: 1.0, out: &mut *key });
                let panel = keys[at + t.position / STRIP * STRIP * head..].as_chunks_mut::<STRIP>().0;
                panel.iter_mut().zip(&*key).for_each(|(to, v)| to[t.position % STRIP] = *v);
                let channels = values[at..].as_chunks_mut::<STRIP>().0;
                (0..head / STRIP).for_each(|c| channels[c * room + t.position] = v[c * rows + row]);
            }
            for (row, t) in tokens.iter().enumerate() {
                let turn = Some(&turns[t.position * head..][..head]);
                for (i, out) in queries.chunks_exact_mut(head).enumerate() {
                    let strips = &q[i * rows * head / STRIP..];
                    isa.run(Turned { strips, rows, row, norm: &l.q_norm, turn, scale: 1.0 / (head as f32).sqrt(), out });
                }
                let at = t.slot * room * head;
                let (out, tmp) = rest.split_at_mut(each * head);
                isa.run(Attend {
                    len: t.position + 1,
                    queries,
                    keys: keys[at..].as_chunks::<STRIP>().0,
                    values: values[at..].as_chunks::<STRIP>().0,
                    stride: room,
                    dim: head,
                    tmp,
                    out: &mut *out,
                });
                for (i, out) in out.chunks_exact(head).enumerate() {
                    joined[(i * rows + row) * head..][..head].copy_from_slice(out);
                }
            }
        });
        drop((keys, values, joined));
        self.finish_attention(l, rows);
    }

    fn cross_attention(&mut self, number: usize, l: &Attention, tokens: &[Token]) {
        let (rows, isa, model, scratch, heard, encoded) = (tokens.len(), self.isa, self.model, &self.scratch, &self.heard, self.encoded);
        let size = model.config.decoder;
        let head = size.head;
        let x = self.feed.input(rows);
        let joined = Parts::new(&mut self.joined, rows * head);
        shares(self.pool, size.heads, &|h, worker| {
            let joined = joined.take(h);
            let mut scratch = scratch.get(worker);
            let (q, rest) = scratch.split_at_mut(rows * head);
            let (query, tmp) = rest.split_at_mut(head);
            let q = q.as_chunks_mut::<STRIP>().0;
            isa.run(ProductTo(Product { model, x, mat: &l.q, first: h * head / STRIP, then: Then::Keep }, &mut *q));
            let at = number * size.heads + h;
            for ((row, t), out) in tokens.iter().enumerate().zip(joined.chunks_exact_mut(head)) {
                isa.run(Turned { strips: q, rows, row, norm: &l.q_norm, turn: None, scale: 1.0 / (head as f32).sqrt(), out: &mut *query });
                let clip = &encoded.clips[t.clip];
                isa.run(Attend {
                    len: clip.len(),
                    queries: query,
                    keys: heard.keys[at * heard.padded + heard.panels[t.clip]..].as_chunks::<STRIP>().0,
                    values: &heard.values[at * encoded.rows * head..].as_chunks::<STRIP>().0[clip.start..],
                    stride: encoded.rows,
                    dim: head,
                    tmp: &mut *tmp,
                    out,
                });
            }
        });
        drop(joined);
        self.finish_attention(l, rows);
    }
}

/// Shares per thread, so that others can take over most of what a thread without a CPU has left.
const SHARES: usize = 3;

/// Calls `task` once for each of `total` shares. A thread first takes those it always takes, whose weights may still be in its cache, then
/// what is left of the others': one that has to wait for a CPU would otherwise hold up all.
fn shares(pool: &mut Pool, total: usize, task: &(dyn Fn(usize, usize) + Sync)) {
    let taken: Vec<AtomicBool> = (0..total).map(|_| AtomicBool::new(false)).collect();
    let threads = pool.threads();
    pool.run(total, &|_, worker| {
        // As many calls as shares, so each call finds one.
        let free = |i: &usize| !taken[*i].swap(true, Ordering::Relaxed);
        let own = total * worker / threads..total * (worker + 1) / threads;
        if let Some(i) = own.chain((0..total).rev()).find(free) {
            task(i, worker);
        }
    });
}

/// Few rows, so the threads share the columns.
fn products(isa: Isa, pool: &mut Pool, model: &Model, x: Input<'_>, mats: &[&Mat], over: Option<&Mat>, out: &mut [f32]) {
    let count = SHARES * pool.threads();
    let run = |mat: &Mat, i: usize| mat.strips() * i / count..mat.strips() * (i + 1) / count;
    let parts = Parts::sizes(out, mats.iter().flat_map(|m| (0..count).map(move |i| run(m, i).len() * x.rows * STRIP)));
    shares(pool, count, &|i, _| {
        for (k, mat) in mats.iter().enumerate() {
            let first = run(mat, i).start;
            let out = parts.take(k * count + i).as_chunks_mut::<STRIP>().0;
            let then = if over.is_some() { Then::Silu } else { Then::Keep };
            isa.run(ProductTo(Product { model, x, mat, first, then }, &mut *out));
            if let Some(mat) = over {
                isa.run(ProductTo(Product { model, x, mat, first, then: Then::Times }, out));
            }
        }
    });
}

/// Sum of `e^(x - top)` over one row.
struct SumExp<'a> {
    strips: &'a [Strip],
    rows: usize,
    row: usize,
    top: f32,
}

impl Kernel for SumExp<'_> {
    type Out = f32;
    #[inline(always)]
    fn run<S: Simd>(self, s: S) -> f32 {
        let top = s.splat(self.top);
        let mut sum = s.splat(0.0);
        for strip in self.strips.iter().skip(self.row).step_by(self.rows) {
            for x in strip.as_chunks::<8>().0 {
                sum = s.add(sum, exp(s, s.sub(s.load(x), top)));
            }
        }
        let mut lanes = [0.0; 8];
        s.store(&mut lanes, sum);
        lanes.iter().sum()
    }
}

struct Normed<'a, 'b> {
    x: &'a [f32],
    norm: &'a [f32],
    row: usize,
    tmp: &'a mut [f32],
    to: &'a mut Rows<'b>,
}

impl Kernel for Normed<'_, '_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let tmp = &mut self.tmp[..self.x.len()];
        rms_norm(s, self.norm, self.x, tmp);
        self.to.put(s, self.row, tmp);
    }
}

struct Gathered<'a, 'b> {
    strips: &'a [Strip],
    rows: usize,
    row: usize,
    tmp: &'a mut [f32],
    to: &'a mut Rows<'b>,
}

impl Kernel for Gathered<'_, '_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let tmp = &mut self.tmp[..self.to.deep()];
        gather(self.strips, self.rows, self.row, tmp);
        self.to.put(s, self.row, tmp);
    }
}

/// One head of one row of `[strip][row][column]`, normalised, scaled and turned by its position.
struct Turned<'a> {
    strips: &'a [Strip],
    rows: usize,
    row: usize,
    norm: &'a [f32],
    turn: Option<&'a [f32]>,
    scale: f32,
    out: &'a mut [f32],
}

impl Kernel for Turned<'_> {
    type Out = ();
    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let mut x = [0.0; MOST_HEAD];
        let x = &mut x[..self.norm.len()];
        gather(self.strips, self.rows, self.row, x);
        rms_norm(s, self.norm, x, self.out);
        if self.scale != 1.0 {
            self.out.iter_mut().for_each(|v| *v *= self.scale);
        }
        if let Some(turn) = self.turn {
            rotate(s, turn, self.out);
        }
    }
}

/// Writes some tokens into one past, copies it, and goes on in both and with everything computed anew: all three must agree.
#[cfg(test)]
pub fn test_copies(isa: Isa, pool: &mut Pool, model: &Model, encoded: &Encoded) {
    let size = model.config.decoder;
    let token = |slot: usize, position: usize, last: usize| Token { clip: 0, slot, position, id: (position * 7 % 50) as u32, asks: position == last };
    let mut run = Run::new(isa, pool, model, encoded, 4, 40, 24).unwrap();
    for position in 0..19 {
        run.step(&[token(1, position, position)], true, 0, &|_, _| {});
    }
    run.memory.copy(&size, 1, 3, 19);
    let fresh = (0..20).map(|position| token(2, position, 19));
    let tokens: Vec<Token> = [token(1, 19, 19)].into_iter().chain(fresh).chain([token(3, 19, 19)]).collect();
    let best = run.step(&tokens, true, 0, &|_, _| {});
    let row = |row: usize| -> Vec<u32> { run.logits.chunks_exact(3).take(size.vocab / STRIP).flat_map(|s| s[row].map(f32::to_bits)).collect() };
    assert!(row(0) == row(1) && row(1) == row(2));
    assert_eq!(best.len(), 3);
    // The probabilities add up to one.
    let said = Said { logits: &run.logits, rows: 3, row: 1, best: best[1] };
    let sum: f32 = (0..size.vocab).map(|t| said.of(t as u32).exp()).sum();
    assert!((sum - 1.0).abs() < 1e-4, "{sum}");
}
