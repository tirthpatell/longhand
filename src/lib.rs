//! Speech recognition with [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) on the CPU. Both sizes, 2B and
//! Nano, are read straight from the published files.
//!
//! ```no_run
//! use longhand::{Engine, Options, Request};
//!
//! let engine = Engine::load("cohere-transcribe-2.0-nano", &Options::default())?;
//! let samples = vec![0.0; 16000]; // 16 kHz, one channel, between -1 and 1
//! let said = engine.transcribe(&samples, &Request { language: Some("en"), ..Request::default() })?;
//! println!("{}", said.text);
//! # Ok::<(), longhand::Error>(())
//! ```
#![deny(unsafe_code)]

mod config;
mod decoder;
mod encoder;
mod error;
mod features;
mod flow;
mod kernels;
mod model;
mod native;
mod parts;
mod search;
mod split;
mod subsample;
mod tensors;
#[cfg(test)]
mod tests;
mod tokens;

pub use error::{Error, Result};
pub use tokens::LANGUAGES;

use native::{Isa, Pool};
use std::borrow::Cow;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Stops a running transcription, from another thread, at the next encoder layer or word.
#[derive(Debug, Default)]
pub struct Cancel(AtomicBool);

impl Cancel {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    fn check(&self) -> Result<()> {
        if self.0.load(Ordering::Relaxed) { Err(Error::Cancelled) } else { Ok(()) }
    }
}

/// Is shown named intermediate values, for tests against the reference.
type Probe<'a> = &'a dyn Fn(&str, &[f32]);

#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Including the calling thread; 0 means one per CPU, but at most 8: more were slower on the computers tried.
    pub threads: usize,
    /// Computes with the weights as published instead of rounding them to bytes: about four times slower and twice the memory.
    pub exact: bool,
    /// One of [`cpu_levels`] instead of the best.
    pub cpu: Option<String>,
}

/// How something is to be written.
#[derive(Clone, Copy, Debug, Default)]
pub struct Request<'a> {
    /// One of [`LANGUAGES`]. Without it the model finds the language out from the sound.
    pub language: Option<&'a str>,
    /// Keeps "um" and repeated words.
    pub verbatim: bool,
    /// Names and terms, spelled like this, that are preferred where the sound allows them. Those over 400 bytes are ignored.
    pub phrases: &'a [&'a str],
    pub cancel: Option<&'a Cancel>,
}

#[derive(Clone, Debug, Default)]
pub struct Transcript {
    pub text: String,
    pub timings: Timings,
}

/// What is known so far of a recording that goes on, for [`Engine::transcribe_live`].
#[derive(Clone, Debug, Default)]
pub struct Live {
    /// Each piece and its tokens.
    pieces: Vec<(Range<usize>, Vec<u32>)>,
    /// The prompt and phrases they were written with.
    asked: (Vec<u32>, Vec<String>),
}

/// The sets of CPU instructions the engine can use here, slowest first. All of them give the same text.
pub fn cpu_levels() -> Vec<&'static str> {
    Isa::available().into_iter().map(Isa::name).collect()
}

/// Where the time of one transcription went.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timings {
    pub features: Duration,
    pub encoder: Duration,
    pub decoder: Duration,
    pub tokens: usize,
}

/// A loaded model and its threads. Calls from several threads run one after another; dropping it returns the memory at once.
pub struct Engine {
    isa: Isa,
    pool: Mutex<Pool>,
    model: model::Model,
    tokens: tokens::Tokens,
    mel: features::Mel,
}

/// Shorter audio gives the convolutions nothing to work with.
const SHORTEST: usize = split::RATE / 20;
/// Below -66 dB there is nothing to hear, and in half a second of it the model hears "Yeah."
const FAINTEST: f32 = 0.0005;
/// Pieces of long audio that are computed together.
const TOGETHER: usize = 4;

impl Engine {
    /// Reads `config.json`, `tokenizer.json` and `model.safetensors` in `dir`.
    pub fn load(dir: impl AsRef<Path>, options: &Options) -> Result<Engine> {
        let dir = dir.as_ref();
        let wanted = |i: &Isa| options.cpu.as_deref().is_none_or(|cpu| i.name() == cpu);
        let isa = Isa::available().into_iter().rev().find(wanted);
        let isa = isa.ok_or_else(|| Error::Request(format!("this CPU can be used as {}", cpu_levels().join(", "))))?;
        let threads = if options.threads == 0 { std::thread::available_parallelism().map_or(1, |n| n.get().min(8)) } else { options.threads.min(256) };
        let mut pool = Pool::new(threads).map_err(|e| Error::Io("cannot start threads".into(), e))?;
        let model = model::Model::load(dir, options.exact, isa, &mut pool)?;
        let tokens = tokens::Tokens::read(&dir.join("tokenizer.json"), model.config.decoder.vocab)?;
        Ok(Engine { isa, pool: Mutex::new(pool), model, tokens, mel: features::Mel::new() })
    }

    /// Which of [`cpu_levels`] it uses.
    pub fn cpu(&self) -> &'static str {
        self.isa.name()
    }

    /// The text spoken in 16 kHz mono samples between -1 and 1. Audio over 35 s is cut at quiet spots.
    pub fn transcribe(&self, samples: &[f32], request: &Request<'_>) -> Result<Transcript> {
        self.probe(samples, request, &|_, _| {})
    }

    /// The text so far of a recording that goes on: the same as [`Engine::transcribe`] gives for these samples, but faster if `live` is
    /// kept from call to call. Each call gets the recording from its beginning; what was in it before must not change.
    pub fn transcribe_live(&self, samples: &[f32], request: &Request<'_>, live: &mut Live) -> Result<Transcript> {
        self.run(samples, request, live, &|_, _| {})
    }

    #[doc(hidden)]
    pub fn probe(&self, samples: &[f32], request: &Request<'_>, probe: Probe<'_>) -> Result<Transcript> {
        self.run(samples, request, &mut Live::default(), probe)
    }

    fn run(&self, samples: &[f32], request: &Request<'_>, live: &mut Live, probe: Probe<'_>) -> Result<Transcript> {
        if let Some(language) = request.language.filter(|l| !LANGUAGES.contains(l)) {
            return Err(Error::Request(format!("the model does not know the language {language:?}, only {}", LANGUAGES.join(", "))));
        }
        let never = Cancel::default();
        let cancel = request.cancel.unwrap_or(&never);
        let samples = clean(samples);
        let phrases = search::Phrases::new(request.phrases.iter().map(|p| self.tokens.split(p)));
        let prompt = self.tokens.prompt(request.language, request.verbatim).ok_or(Error::Internal("the model lacks a mark for the prompt"))?;
        let mut pool = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
        let mut timings = Timings::default();
        let sounds = |r: &Range<usize>| r.len() >= SHORTEST && samples[r.clone()].iter().any(|v| v.abs() > FAINTEST);
        let ranges = split::pieces(&samples).into_iter().filter(sounds);
        // Text written with another list or language is only a draft.
        let asked = (prompt.to_vec(), request.phrases.iter().map(|p| p.to_string()).collect());
        let is_same = live.asked == asked;
        let mut pieces: Vec<(Range<usize>, Vec<u32>)> = Vec::new();
        let mut open = Vec::new();
        for r in ranges {
            let known = live.pieces.iter().find(|p| is_same && p.0 == r).map(|p| p.1.clone());
            if known.is_none() {
                open.push(pieces.len());
            }
            pieces.push((r, known.unwrap_or_default()));
        }
        for open in open.chunks(TOGETHER) {
            cancel.check()?;
            let start = Instant::now();
            let clips: Vec<&[f32]> = open.iter().map(|&i| &samples[pieces[i].0.clone()]).collect();
            let frames: Vec<usize> = clips.iter().map(|c| features::frames(c.len())).collect();
            let mut sound = flow::alloc(frames.iter().sum::<usize>() * features::MELS)?;
            self.mel.compute(self.isa, &mut pool, &clips, &mut sound);
            probe("features", &sound);
            timings.features += start.elapsed();
            let start = Instant::now();
            let encoded = encoder::encode(self.isa, &mut pool, &self.model, &sound, &frames, cancel, probe)?;
            timings.encoder += start.elapsed();
            let start = Instant::now();
            // Nobody says more than one token per encoder frame, 12 a second; a model that got stuck in a loop would.
            let most: Vec<usize> = encoded.clips.iter().map(|c| c.len() + 8).collect();
            let goes_on = |t| self.tokens.goes_on(t);
            // The same piece when it was shorter.
            let draft = |&i: &usize| live.pieces.iter().find(|p| p.0.start == pieces[i].0.start).map_or(&[][..], |p| &p.1);
            let drafts: Vec<&[u32]> = open.iter().map(draft).collect();
            let order = decoder::Order { prompt: &prompt, phrases: &phrases, goes_on: &goes_on, most: &most, drafts: &drafts };
            let out = decoder::write(self.isa, &mut pool, &self.model, &encoded, &order, cancel, probe)?;
            timings.decoder += start.elapsed();
            timings.tokens += out.iter().map(Vec::len).sum::<usize>();
            open.iter().zip(out).for_each(|(&i, tokens)| pieces[i].1 = tokens);
        }
        let texts: Vec<String> = pieces.iter().map(|p| self.tokens.text(&p.1)).filter(|t| !t.is_empty()).collect();
        *live = Live { pieces, asked };
        let spaceless = request.language.map_or_else(|| tokens::is_chinese_or_japanese(&texts), |l| matches!(l, "ja" | "zh"));
        let gap = if spaceless { "" } else { " " };
        Ok(Transcript { text: texts.join(gap), timings })
    }
}

/// Values no recording has would spread through the whole clip, so NaN counts as silence and the rest is limited.
fn clean(samples: &[f32]) -> Cow<'_, [f32]> {
    const LIMIT: f32 = 32768.0;
    if samples.iter().all(|v| v.abs() <= LIMIT) {
        return Cow::Borrowed(samples);
    }
    samples.iter().map(|v| if v.is_nan() { 0.0 } else { v.clamp(-LIMIT, LIMIT) }).collect()
}

const _: () = {
    const fn shared<T: Send + Sync>() {}
    shared::<Engine>()
};
