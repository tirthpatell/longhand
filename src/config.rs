//! `config.json`: the sizes in which the models of this family differ. Everything else must be as this engine computes it.

use crate::error::{Error, Result, bad};
use crate::features::MELS;
use crate::kernels::STRIP;
use serde::Deserialize;
use std::path::Path;

/// Channels of the convolutions that shorten the audio.
pub const SUB: usize = 256;
/// Their output: channels times bands after three halvings.
pub const INNER: usize = SUB * MELS / 8;
/// Taps of the convolution along time in each encoder layer.
pub const KERNEL: usize = 9;
/// Largest size of one attention head.
pub const MOST_HEAD: usize = 512;
pub const NORM_EPS: f32 = 2.441_406_2e-10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderSize {
    pub layers: usize,
    pub width: usize,
    pub heads: usize,
    pub inner: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderSize {
    pub layers: usize,
    pub width: usize,
    pub heads: usize,
    /// Heads of the self-attention's keys and values, each shared by `heads / shared` queries.
    pub shared: usize,
    pub head: usize,
    pub inner: usize,
    pub vocab: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub encoder: EncoderSize,
    pub decoder: DecoderSize,
    pub end: u32,
}

impl EncoderSize {
    pub fn head(&self) -> usize {
        self.width / self.heads
    }
}

#[derive(Deserialize)]
struct Rope {
    rope_type: String,
    rope_theta: f64,
}

#[derive(Deserialize)]
struct RawEncoder {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    hidden_act: String,
    attention_bias: bool,
    mlp_bias: bool,
    convolution_bias: bool,
    rms_norm_eps: f64,
    rope_parameters: Rope,
    conv_kernel_size: usize,
    subsampling_factor: usize,
    subsampling_conv_channels: usize,
    subsampling_conv_kernel_size: usize,
    subsampling_conv_stride: usize,
    num_mel_bins: usize,
}

#[derive(Deserialize)]
struct RawDecoder {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    hidden_act: String,
    attention_bias: bool,
    mlp_bias: bool,
    rms_norm_eps: f64,
    rope_parameters: Rope,
    encoder_hidden_size: usize,
}

#[derive(Deserialize)]
struct Raw {
    model_type: String,
    encoder_config: RawEncoder,
    decoder_config: RawDecoder,
    tie_word_embeddings: bool,
    eos_token_id: u32,
}

fn is_eps(v: f64) -> bool {
    v as f32 == NORM_EPS
}

impl Rope {
    fn is_known(&self) -> bool {
        self.rope_type == "default" && self.rope_theta == 10000.0
    }
}

impl Config {
    pub fn read(path: &Path) -> Result<Config> {
        let text = std::fs::read(path).map_err(|e| Error::Io(format!("cannot read {}", path.display()), e))?;
        Self::parse(&text)
    }

    fn parse(text: &[u8]) -> Result<Config> {
        let raw: Raw = serde_json::from_slice(text).map_err(|e| Error::Model(format!("config.json: {e}")))?;
        let (e, d) = (&raw.encoder_config, &raw.decoder_config);
        let same = raw.model_type == "cohere_asr_v2"
            && raw.tie_word_embeddings
            && (e.hidden_act.as_str(), d.hidden_act.as_str()) == ("silu", "silu")
            && (e.attention_bias, e.mlp_bias, e.convolution_bias) == (false, true, true)
            && (d.attention_bias, d.mlp_bias) == (false, false)
            && is_eps(e.rms_norm_eps)
            && is_eps(d.rms_norm_eps)
            && e.rope_parameters.is_known()
            && d.rope_parameters.is_known()
            && (e.conv_kernel_size, e.num_mel_bins, e.subsampling_factor) == (KERNEL, MELS, 8)
            && (e.subsampling_conv_channels, e.subsampling_conv_kernel_size, e.subsampling_conv_stride) == (SUB, 3, 2)
            && d.encoder_hidden_size == e.hidden_size;
        if !same {
            return bad("config.json describes another kind of model");
        }
        let encoder = EncoderSize { layers: e.num_hidden_layers, width: e.hidden_size, heads: e.num_attention_heads, inner: e.intermediate_size };
        let decoder = DecoderSize {
            layers: d.num_hidden_layers,
            width: d.hidden_size,
            heads: d.num_attention_heads,
            shared: d.num_key_value_heads,
            head: d.head_dim,
            inner: d.intermediate_size,
            vocab: d.vocab_size,
        };
        // Whole strips everywhere, and small enough that no product of sizes overflows.
        let fits = |n: usize, step: usize, most: usize| n > 0 && n % step == 0 && n <= most;
        let sound = [encoder.width, encoder.inner, decoder.width, decoder.inner].iter().all(|&n| fits(n, 2 * STRIP, 8192))
            && fits(encoder.layers, 1, 128)
            && fits(decoder.layers, 1, 128)
            && fits(encoder.heads, 1, 64)
            && fits(decoder.heads, 1, 64)
            && fits(decoder.shared, 1, 64)
            && encoder.width % encoder.heads == 0
            && fits(encoder.head(), STRIP, MOST_HEAD)
            && fits(decoder.head, STRIP, MOST_HEAD)
            && decoder.heads % decoder.shared == 0
            && fits(decoder.vocab, STRIP, 1 << 20)
            && (raw.eos_token_id as usize) < decoder.vocab;
        if !sound {
            return bad("config.json has sizes this engine cannot compute");
        }
        Ok(Config { encoder, decoder, end: raw.eos_token_id })
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub const SMALL: &str = include_str!("../tests/config.json");

    #[test]
    fn reads_the_sizes() {
        let c = Config::parse(SMALL.as_bytes()).unwrap();
        assert_eq!(c.encoder, EncoderSize { layers: 24, width: 768, heads: 8, inner: 2304 });
        assert_eq!((c.decoder.layers, c.decoder.shared, c.decoder.vocab, c.end), (4, 4, 16384, 3));
    }

    #[test]
    fn refuses_what_it_would_compute_wrongly() {
        for (from, to) in [
            ("\"conv_kernel_size\": 9", "\"conv_kernel_size\": 31"),
            ("\"hidden_size\": 768", "\"hidden_size\": 770"),
            ("\"num_hidden_layers\": 24", "\"num_hidden_layers\": 0"),
            ("\"num_attention_heads\": 8", "\"num_attention_heads\": 0"),
            ("\"rope_theta\": 10000.0", "\"rope_theta\": 1000.0"),
            ("\"vocab_size\": 16384", "\"vocab_size\": 18446744073709551615"),
            ("cohere_asr_v2\"", "parakeet\""),
            ("{", "["),
        ] {
            assert!(SMALL.contains(from), "{from}");
            assert!(matches!(Config::parse(SMALL.replace(from, to).as_bytes()), Err(Error::Model(_))), "{from}");
        }
    }
}
