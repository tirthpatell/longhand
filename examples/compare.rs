//! `compare MODEL_DIR WAV STEPS_DIR [exact]`: how far each step is from the values `tools/reference.py steps` wrote (16-bit WAV, one channel).

use longhand::{Engine, Options, Request};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, wav, steps, more @ ..] = &args[..] else { panic!("usage: compare MODEL_DIR WAV STEPS_DIR [exact]") };
    let engine = Engine::load(model, &Options { exact: !more.is_empty(), ..Options::default() }).unwrap();
    let file = std::fs::read(wav).unwrap();
    let data = 8 + file.windows(4).position(|w| w == b"data").expect("a WAV file");
    let sound: Vec<f32> = file[data..].as_chunks::<2>().0.iter().map(|s| i16::from_le_bytes(*s) as f32 / 32768.0).collect();
    let read = |name: &str| -> Option<Vec<f32>> {
        let bytes = std::fs::read(format!("{steps}/{name}.f32")).ok()?;
        Some(bytes.as_chunks::<4>().0.iter().map(|v| f32::from_le_bytes(*v)).collect())
    };
    let logits = read("logits");
    let show = |name: &str, got: &[f32]| {
        let want = match name.strip_prefix("logits") {
            Some(n) => logits.as_ref().and_then(|l| l.chunks_exact(got.len()).nth(n.parse().unwrap())).map(<[f32]>::to_vec),
            None => read(name),
        };
        let Some(want) = want else { return println!("{name}: nothing to compare with") };
        let off: f64 = got.iter().zip(&want).map(|(a, b)| f64::from(a - b).powi(2)).sum();
        let size: f64 = want.iter().map(|b| f64::from(*b).powi(2)).sum();
        println!("{name:12} {:>8} of {:>8} values, off by {:.1e} of their size", got.len(), want.len(), (off / size).sqrt());
    };
    println!("{}", engine.probe(&sound, &Request { language: Some("en"), ..Request::default() }, &show).unwrap().text);
}
