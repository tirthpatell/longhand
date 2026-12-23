<p align="center"><img src="assets/logo.svg" width="128" alt=""></p>
<h1 align="center">longhand</h1>
<p align="center">Fast speech recognition on the CPU, in Rust.</p>

longhand runs [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), the 2B model and
[Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M), without Python, a GPU or any other library to install.

- **Fast.** 25 seconds of speech take 0.15 s with Nano and 0.5 s with 2B on a desktop CPU.
- **As accurate as the original**, in all 14 languages.
- **Takes a word list.** Names and terms you give it are preferred where the sound allows them.
- **Reads the published files.** No conversion.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
  <img src="assets/speed-light.svg" alt="Speed in times real time. Nano: longhand 152, CrispASR 40, transcribe.cpp 35, cohear 34, Cohere's PyTorch code 25. 2B: longhand 44, CrispASR 15, transcribe.cpp 13, cohear 8, Cohere's PyTorch code 8.">
</picture>

Times real time on the same desktop CPU with 8 threads; all five made the same number of mistakes. [How this was measured](docs/benchmarks.md).

## Use it

Take a program from the [releases](https://github.com/tirthpatell/longhand/releases), or build it with Rust 1.90 or newer:

```sh
cargo install longhand
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir nano

longhand nano clip.wav
ffmpeg -loglevel error -i talk.mp3 -ar 16000 -ac 1 -f wav - | longhand nano -
```

It reads WAV with 16,000 samples a second; ffmpeg makes that from anything else. `longhand --help` lists the options.

As a library, after `cargo add longhand`:

```rust
use longhand::{Engine, Options, Request};

let engine = Engine::load("nano", &Options::default())?;
// `samples` are f32 between -1 and 1: 16,000 a second, one channel
let request = Request { language: Some("en"), phrases: &["Siobhan Kowalczyk"], ..Request::default() };
let said = engine.transcribe(&samples, &request)?;
println!("{}", said.text);
```

`engine.transcribe_live` gives the text of a recording that still goes on. Call it every half second or so with everything recorded so far: it keeps
what it knows, and the text is always the one `transcribe` would give for the same samples.

## Good to know

- Linux, macOS and Windows. It uses AVX2, AVX-VNNI or AVX-512 VNNI on Intel and AMD, and NEON with dot products or I8MM on ARM. The text is the
  same on all of them, bit for bit.
- Nano needs 0.5 GB of memory, 2B 2.2 GB.
- Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish and Vietnamese.
- Not included: GPUs and times per word.

[How it works](docs/design.md) · [Apache 2.0](LICENSE). The models are Cohere's, under the same license, and not part of this repository.
This project is not connected with Cohere.
