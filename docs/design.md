# How it works

| File | What it does |
|---|---|
| `features.rs` | From sound to a mel spectrogram |
| `subsample.rs`, `encoder.rs` | The Conformer: one row of numbers every 80 ms |
| `decoder.rs` | The Transformer that writes the text, token by token |
| `search.rs` | Which token to take; follows phrases of the word list as a second path |
| `split.rs`, `tokens.rs` | Cutting audio over 35 s at pauses; tokens to text and back |
| `flow.rs`, `kernels.rs` | Matrix products and attention |
| `model.rs`, `tensors.rs`, `config.rs` | Reading, rounding and packing the weights |
| `native/` | The only `unsafe` code: CPU instructions, memory, threads |

Most of the speed comes from four things:

- Weights are rounded to 8 bits when loaded, each output with its own step, and every row of activations gets its own step as it is computed.
- Matrices are stored in the order they are read, and the next piece is fetched ahead of time. On Linux it asks for pages of 2 MB.
- Steps that follow each other run together on a few rows at a time, so the numbers are still in the cache.
- Threads stay awake for a moment between the many tiny jobs of the decoder, and each always computes the same part, whose weights then stay in
  its own cache.

A recording that goes on is computed from its beginning each time, but the last text serves as a draft: the decoder checks up to 24 of its tokens
in one step and writes only what has changed. Pieces of 35 s that are over are not computed again.

An engine works on one recording at a time; calls from several threads wait for each other.

## Working on it

`cargo test` needs no model: the tests build a tiny one with random weights. To compare with Cohere's code step by step:

```sh
LANGUAGE=en python tools/reference.py steps nano clip.wav steps
cargo run --release --example compare -- nano clip.wav steps exact
```
