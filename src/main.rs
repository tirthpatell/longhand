//! The command line: `longhand MODEL_DIR clip.wav`.

mod wav;

use longhand::{Engine, Options, Request};
use std::ffi::{OsStr, OsString};
use std::io::{self, Read, Write};
use std::process::ExitCode;
use std::time::Instant;

const HELP: &str = "\
Usage: longhand [OPTIONS] MODEL_DIR FILE...

Writes down the speech in WAV files (16 kHz) with Cohere Transcribe 2.0. MODEL_DIR holds the
model's config.json, tokenizer.json and model.safetensors. FILE may be - for standard input:

  ffmpeg -loglevel error -i talk.mp3 -ar 16000 -ac 1 -f wav - | longhand MODEL_DIR -

  -l, --language CODE   ar de el en es fr it ja ko nl pl pt vi zh [default: found from the sound]
      --verbatim        keep \"um\" and repeated words
      --phrases FILE    prefer these names and terms, one per line
      --json            one line of JSON per file
      --timings         speed, on standard error
  -t, --threads N       [default: one per CPU, at most 8]
      --exact           the published weights instead of 8 bits: about four times slower, twice the memory
      --cpu LEVEL       which CPU instructions to use [default: the best]
  -h, --help
  -V, --version
";

#[derive(Default)]
struct Args {
    options: Options,
    language: Option<String>,
    verbatim: bool,
    phrases: String,
    json: bool,
    timings: bool,
    /// The model's folder and the files, whose names need not be text.
    rest: Vec<OsString>,
}

fn args(mut from: impl Iterator<Item = OsString>) -> Result<Args, String> {
    let mut args = Args::default();
    let mut only_files = false;
    while let Some(arg) = from.next() {
        let option = arg.to_str().filter(|a| !only_files && *a != "-" && a.starts_with('-'));
        let Some(option) = option else {
            args.rest.push(arg);
            continue;
        };
        let mut value = || from.next().and_then(|v| v.into_string().ok()).ok_or(format!("{option} needs a value"));
        match option {
            "--" => only_files = true,
            "-l" | "--language" => args.language = Some(value()?),
            "--verbatim" => args.verbatim = true,
            "--phrases" => {
                let file = value()?;
                args.phrases = std::fs::read_to_string(&file).map_err(|e| format!("{file}: {e}"))?;
            }
            "--json" => args.json = true,
            "--timings" => args.timings = true,
            "-t" | "--threads" => args.options.threads = value()?.parse().map_err(|_| "--threads needs a number")?,
            "--exact" => args.options.exact = true,
            "--cpu" => args.options.cpu = Some(value()?),
            _ => return Err(format!("unknown option {option}")),
        }
    }
    if args.rest.len() < 2 { Err("a model folder and at least one WAV file are needed".into()) } else { Ok(args) }
}

fn read(file: &OsStr) -> Result<Vec<f32>, String> {
    let mut bytes = Vec::new();
    let done = if file == "-" { io::stdin().lock().read_to_end(&mut bytes).map(drop) } else { std::fs::read(file).map(|b| bytes = b) };
    done.map_err(|e| e.to_string())?;
    wav::samples(&bytes)
}

fn run(args: &Args) -> Result<bool, String> {
    let start = Instant::now();
    let engine = Engine::load(&args.rest[0], &args.options).map_err(|e| e.to_string())?;
    if args.timings {
        eprintln!("loaded in {:.2} s, using {}", start.elapsed().as_secs_f64(), engine.cpu());
    }
    let phrases: Vec<&str> = args.phrases.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let request = Request { language: args.language.as_deref(), verbatim: args.verbatim, phrases: &phrases, cancel: None };
    let (mut sound, mut time, mut parts, mut tokens, mut fine) = (0.0, 0.0, [0.0; 3], 0, true);
    for path in &args.rest[1..] {
        let file = path.to_string_lossy();
        let start = Instant::now();
        let (samples, said) = match read(path).and_then(|x| engine.transcribe(&x, &request).map(|said| (x.len(), said)).map_err(|e| e.to_string())) {
            Ok(done) => done,
            Err(e) => {
                eprintln!("longhand: {file}: {e}");
                fine = false;
                continue;
            }
        };
        let (long, took) = (samples as f64 / 16000.0, start.elapsed().as_secs_f64());
        let line = if args.json {
            serde_json::json!({"file": file, "text": said.text, "audio_s": long, "took_s": took}).to_string()
        } else if args.rest.len() > 2 {
            format!("{file}: {}", said.text)
        } else {
            said.text
        };
        // Whoever reads this may have seen enough.
        if writeln!(io::stdout(), "{line}").is_err() {
            return Ok(fine);
        }
        (sound, time, tokens) = (sound + long, time + took, tokens + said.timings.tokens);
        for (sum, part) in parts.iter_mut().zip([said.timings.features, said.timings.encoder, said.timings.decoder]) {
            *sum += part.as_secs_f64();
        }
    }
    if args.timings && time > 0.0 {
        let [features, encoder, decoder] = parts;
        eprintln!(
            "{sound:.0} s of audio in {time:.2} s, {:.0}x real time (features {features:.2}, encoder {encoder:.2}, decoder {decoder:.2} for {tokens} tokens)",
            sound / time
        );
    }
    Ok(fine)
}

fn main() -> ExitCode {
    let asked = |short, long| std::env::args_os().skip(1).any(|a| a == short || a == long);
    if asked("-h", "--help") {
        print!("{HELP}");
        return ExitCode::SUCCESS;
    }
    if asked("-V", "--version") {
        println!("longhand {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    let args = match args(std::env::args_os().skip(1)) {
        Ok(args) => args,
        Err(e) => {
            eprintln!("longhand: {e}\nTry longhand --help");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("longhand: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(line: &str) -> Result<Args, String> {
        args(line.split(' ').map(OsString::from))
    }

    #[test]
    fn options_go_before_and_after_the_files() {
        let a = of("-t 4 model a.wav --verbatim - -l de -- --json").unwrap();
        assert_eq!((a.options.threads, a.verbatim, a.json, a.language.as_deref()), (4, true, false, Some("de")));
        assert_eq!(a.rest, ["model", "a.wav", "-", "--json"]);
        for wrong in ["model", "-t x model a.wav", "--loud model a.wav", "model a.wav -l", "--phrases /none model a.wav"] {
            assert!(of(wrong).is_err(), "{wrong}");
        }
    }
}
