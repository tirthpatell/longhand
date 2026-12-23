//! The whole engine with a tiny model of random weights, so that these run without the real one.

use crate::native::Isa;
use crate::*;
use std::path::PathBuf;
use std::sync::Mutex;

struct Folder(PathBuf);

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
        (self.0 >> 40) as f32 / (1 << 23) as f32 - 1.0
    }
}

const WIDTH: usize = 64;
const INNER: usize = 96;
const DECODER: usize = 32;
const VOCAB: usize = 64;

/// Names, shapes and factors of all tensors.
fn shapes() -> Vec<(String, Vec<usize>, f32)> {
    let mut out: Vec<(String, Vec<usize>, f32)> = Vec::new();
    let mut add = |name: String, shape: &[usize]| {
        // Random sums keep about their size.
        let factor = if name.contains("norm") { 1.0 } else { 1.5 / (shape[1..].iter().product::<usize>() as f32).sqrt() };
        out.push((name, shape.to_vec(), factor));
    };
    for (i, shape) in [(0, [256, 1, 3, 3]), (2, [256, 1, 3, 3]), (3, [256, 256, 1, 1]), (5, [256, 1, 3, 3]), (6, [256, 256, 1, 1])] {
        add(format!("encoder.pre_encode.conv.{i}.weight"), &shape);
        add(format!("encoder.pre_encode.conv.{i}.bias"), &[256]);
    }
    add("encoder.pre_encode.out.weight".into(), &[WIDTH, 4096]);
    add("encoder.pre_encode.out.bias".into(), &[WIDTH]);
    for l in 0..2 {
        let mut layer = |part: &str, shape: &[usize]| add(format!("encoder.layers.{l}.{part}"), shape);
        for f in ["feed_forward1", "feed_forward2"] {
            for (part, deep, cols) in [("gate", WIDTH, INNER), ("up", WIDTH, INNER), ("down", INNER, WIDTH)] {
                layer(&format!("{f}.{part}_proj.weight"), &[cols, deep]);
                layer(&format!("{f}.{part}_proj.bias"), &[cols]);
            }
        }
        for part in ["norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"] {
            layer(&format!("{part}.weight"), &[WIDTH]);
        }
        for part in ["q", "k", "v", "out"] {
            layer(&format!("self_attn.linear_{part}.weight"), &[WIDTH, WIDTH]);
        }
        layer("self_attn.linear_out.bias", &[WIDTH]);
        layer("self_attn.q_norm.weight", &[WIDTH / 2]);
        layer("self_attn.k_norm.weight", &[WIDTH / 2]);
        for part in ["weight", "bias", "running_mean", "running_var"] {
            layer(&format!("conv.batch_norm.{part}"), &[WIDTH]);
        }
        for (part, shape) in [("depthwise_conv", [WIDTH, 1, 9]), ("pointwise_conv1", [2 * WIDTH, WIDTH, 1]), ("pointwise_conv2", [WIDTH, WIDTH, 1])] {
            layer(&format!("conv.{part}.weight"), &shape);
            layer(&format!("conv.{part}.bias"), &shape[..1]);
        }
    }
    add("encoder.final_norm.weight".into(), &[WIDTH]);
    let mut decoder = |part: String, shape: &[usize]| add(format!("transf_decoder._decoder.{part}"), shape);
    decoder("encoder_bridge.weight".into(), &[DECODER, WIDTH]);
    decoder("embedding.token_embedding.weight".into(), &[VOCAB, DECODER]);
    decoder("final_norm.weight".into(), &[DECODER]);
    for l in 0..2 {
        for (part, norm, keys) in [("self_attention", "self_norm", 32), ("cross_attention", "cross_norm", 64)] {
            decoder(format!("layers.{l}.{norm}.weight"), &[DECODER]);
            for (mat, shape) in [("q_proj", [64, DECODER]), ("k_proj", [keys, DECODER]), ("v_proj", [keys, DECODER]), ("o_proj", [DECODER, 64])] {
                decoder(format!("layers.{l}.{part}.{mat}.weight"), &shape);
            }
            decoder(format!("layers.{l}.{part}.q_norm.weight"), &[16]);
            decoder(format!("layers.{l}.{part}.k_norm.weight"), &[16]);
        }
        decoder(format!("layers.{l}.ffn_norm.weight"), &[DECODER]);
        for (mat, shape) in [("gate_proj", [INNER, DECODER]), ("up_proj", [INNER, DECODER]), ("down_proj", [DECODER, INNER])] {
            decoder(format!("layers.{l}.ffn.{mat}.weight"), &shape);
        }
    }
    out
}

fn weights(change: impl Fn(&str, &mut [f32])) -> Vec<u8> {
    let (mut list, mut data, mut random) = (serde_json::Map::new(), Vec::new(), Random(1));
    for (name, shape, factor) in shapes() {
        let mut x: Vec<f32> = (0..shape.iter().product()).map(|_| random.next() * factor).collect();
        if name.contains("norm") {
            x.iter_mut().for_each(|v| *v = 1.0 + 0.3 * *v);
        }
        change(&name, &mut x);
        let start = data.len();
        data.extend(x.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()));
        list.insert(name, serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]}));
    }
    let list = serde_json::to_vec(&list).unwrap();
    [&(list.len() as u64).to_le_bytes()[..], &list, &data].concat()
}

fn small(name: &str) -> Folder {
    let dir = std::env::temp_dir().join(format!("longhand-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut config: serde_json::Value = serde_json::from_str(config::tests::SMALL).unwrap();
    let e = [("hidden_size", WIDTH), ("num_hidden_layers", 2), ("num_attention_heads", 2), ("intermediate_size", INNER)];
    let d = [("vocab_size", VOCAB), ("hidden_size", DECODER), ("num_hidden_layers", 2), ("num_attention_heads", 4), ("num_key_value_heads", 2)];
    let d = d.into_iter().chain([("head_dim", 16), ("intermediate_size", INNER), ("encoder_hidden_size", WIDTH)]);
    e.into_iter().for_each(|(k, v)| config["encoder_config"][k] = v.into());
    d.for_each(|(k, v)| config["decoder_config"][k] = v.into());
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let marks = ["<unk>", "<|startofcontext|>", "<|startoftranscript|>", "<|endoftext|>", "<|pnc|>", "<|clean|>", "<|verbatim|>", "<|unklang|>"];
    let mut vocab: serde_json::Map<_, _> = marks.iter().enumerate().map(|(i, m)| (m.to_string(), i.into())).collect();
    vocab.insert("▁".into(), 8.into());
    // Letters, and words of one letter.
    let letters = || (0..27).map(|i| char::from(b'A' + i));
    let words = letters().map(|c| c.to_string()).chain(letters().map(|c| format!("▁{c}")));
    words.enumerate().for_each(|(i, w)| drop(vocab.insert(w, (9 + i).into())));
    let merges: Vec<_> = letters().map(|c| ["▁".to_string(), c.to_string()]).collect();
    let added: Vec<_> = (0..marks.len()).map(|id| serde_json::json!({"id": id, "special": true})).collect();
    std::fs::write(dir.join("tokenizer.json"), serde_json::json!({"added_tokens": added, "model": {"vocab": vocab, "merges": merges}}).to_string()).unwrap();
    std::fs::write(dir.join("model.safetensors"), weights(|_, _| {})).unwrap();
    Folder(dir)
}

fn noise(n: usize, level: f32) -> Vec<f32> {
    let mut random = Random(9);
    (0..n).map(|i| (random.next() * 0.3 + (i as f32 * 0.05).sin() * (i as f32 * 0.0007).sin()) * level).collect()
}

fn options(threads: usize) -> Options {
    Options { threads, ..Options::default() }
}

fn say(engine: &Engine, x: &[f32]) -> String {
    engine.transcribe(x, &Request::default()).unwrap().text
}

#[test]
fn every_cpu_level_and_thread_count_gives_the_same_bits() {
    let dir = small("levels");
    let samples = noise(30000, 0.5);
    for exact in [false, true] {
        let run = |cpu: &str, threads| {
            let engine = Engine::load(&dir.0, &Options { threads, exact, cpu: Some(cpu.into()) }).unwrap();
            let seen = Mutex::new(Vec::new());
            let text = engine.probe(&samples, &Request::default(), &|_, x| seen.lock().unwrap().extend(x.iter().map(|v| v.to_bits()))).unwrap().text;
            assert!(text.len() > 20, "{text}");
            (text, seen.into_inner().unwrap())
        };
        let plain = run("plain", 3);
        for isa in Isa::available() {
            for threads in [1, 2, 7] {
                assert!(plain == run(isa.name(), threads), "{} with {threads} threads differs", isa.name());
            }
        }
    }
}

#[test]
fn rounding_the_weights_changes_little() {
    let dir = small("exact");
    let samples = noise(30000, 0.5);
    let run = |exact| {
        let engine = Engine::load(&dir.0, &Options { threads: 2, exact, ..Options::default() }).unwrap();
        let seen = Mutex::new(Vec::new());
        let keep = |name: &str, x: &[f32]| {
            if name == "layer1" {
                seen.lock().unwrap().extend_from_slice(x);
            }
        };
        engine.probe(&samples, &Request::default(), &keep).unwrap();
        seen.into_inner().unwrap()
    };
    let (rounded, exact) = (run(false), run(true));
    let off: f32 = rounded.iter().zip(&exact).map(|(a, b)| (a - b).powi(2)).sum();
    let size: f32 = exact.iter().map(|v| v * v).sum();
    assert!(off > 0.0 && (off / size).sqrt() < 0.05, "{}", (off / size).sqrt());
}

#[test]
fn pieces_computed_together_are_as_if_alone() {
    let dir = small("pieces");
    let engine = Engine::load(&dir.0, &options(4)).unwrap();
    let mut long = noise(170 * split::RATE, 0.5);
    // The model writes different things for different loudness.
    long.chunks_mut(5 * split::RATE).enumerate().for_each(|(i, c)| c.iter_mut().for_each(|v| *v *= 0.1 + (i % 7) as f32));
    let pieces = split::pieces(&long);
    assert!(pieces.len() > TOGETHER);
    let alone: Vec<String> = pieces.into_iter().map(|p| say(&engine, &long[p])).filter(|t| !t.is_empty()).collect();
    assert_eq!(say(&engine, &long), alone.join(" "));
}

/// Like the real model it is mostly sure of the next token, so that a word list leaves much of the text alone.
fn sure(name: &str) -> Folder {
    let dir = small(name);
    let sure = |name: &str, x: &mut [f32]| {
        if name.ends_with("_decoder.final_norm.weight") {
            x.iter_mut().for_each(|v| *v *= 6.0);
        }
    };
    std::fs::write(dir.0.join("model.safetensors"), weights(sure)).unwrap();
    dir
}

#[test]
fn a_recording_that_goes_on_gives_the_same_text_as_a_whole() {
    let mut long = noise(80 * split::RATE, 0.5);
    long.chunks_mut(3 * split::RATE).enumerate().for_each(|(i, c)| c.iter_mut().for_each(|v| *v *= 0.1 + (i % 5) as f32));
    let ends = [1000, 16_000, 40_000, 40_000, 39_000, 90_000, 300_000, 555_000, 575_000, 700_000, 640_000, long.len()];
    for dir in [small("live"), sure("live-sure")] {
        let engine = Engine::load(&dir.0, &options(4)).unwrap();
        for phrases in [&[][..], &["A B", "Q", "XY"]] {
            let request = Request { phrases, ..Request::default() };
            let mut live = Live::default();
            for end in ends {
                let whole = engine.transcribe(&long[..end], &request).unwrap();
                let again = engine.transcribe_live(&long[..end], &request, &mut live).unwrap();
                assert_eq!(again.text, whole.text, "after {end} samples");
            }
            // Nothing new was said.
            assert_eq!(engine.transcribe_live(&long, &request, &mut live).unwrap().timings.tokens, 0);
            // A wrong draft costs time, not words.
            live.pieces.iter_mut().for_each(|p| p.1.iter_mut().step_by(3).for_each(|t| *t = (*t + 5) % 60));
            live.pieces.iter_mut().for_each(|p| p.0.end -= 1);
            assert_eq!(engine.transcribe_live(&long, &request, &mut live).unwrap().text, engine.transcribe(&long, &request).unwrap().text);
            // Another list is not overlooked.
            let other = Request { phrases: &["B", "C A"], ..Request::default() };
            assert_eq!(engine.transcribe_live(&long, &other, &mut live).unwrap().text, engine.transcribe(&long, &other).unwrap().text);
        }
    }
}

#[test]
fn a_draft_saves_steps_with_a_word_list_too() {
    let dir = sure("steps");
    let engine = Engine::load(&dir.0, &options(4)).unwrap();
    let long = noise(30 * split::RATE, 0.5);
    let run = |request: &Request<'_>, live: &mut Live| {
        let work = Mutex::new((0, 0));
        let count = |name: &str, x: &[f32]| {
            if name == "step" {
                let mut work = work.lock().unwrap();
                *work = (work.0 + 1, work.1 + x[0] as usize);
            }
        };
        let said = engine.run(&long, request, live, &count).unwrap();
        (work.into_inner().unwrap(), said.text)
    };
    for phrases in [&[][..], &["A B", "Q", "XY"]] {
        let request = Request { phrases, ..Request::default() };
        let mut live = Live::default();
        let ((steps, rows), text) = run(&request, &mut live);
        live.pieces[0].0.end -= 1;
        let draft = live.clone();
        let ((fewer, _), same) = run(&request, &mut live);
        assert_eq!(same, text);
        assert!(steps > 50 && fewer * 3 < steps, "{steps} steps, {fewer} with a draft");
        // One that is wrong all over costs little.
        live = draft;
        live.pieces[0].1.iter_mut().skip(2).step_by(3).for_each(|t| *t = (*t + 5) % 60);
        let ((_, more), same) = run(&request, &mut live);
        assert_eq!(same, text);
        assert!(more < rows * 3, "{rows} rows, {more} with a wrong draft");
    }
}

#[test]
fn a_copied_past_is_the_same() {
    let dir = small("copies");
    let engine = Engine::load(&dir.0, &options(3)).unwrap();
    let mut pool = engine.pool.lock().unwrap();
    let samples = noise(48000, 0.5);
    let mut sound = vec![0.0; features::frames(samples.len()) * features::MELS];
    engine.mel.compute(engine.isa, &mut pool, &[&samples], &mut sound);
    let encoded = encoder::encode(engine.isa, &mut pool, &engine.model, &sound, &[features::frames(samples.len())], &Cancel::default(), &|_, _| {}).unwrap();
    decoder::test_copies(engine.isa, &mut pool, &engine.model, &encoded);
}

#[test]
fn a_word_list_changes_what_is_written_only_where_it_fits() {
    let dir = small("list");
    let engine = Engine::load(&dir.0, &options(3)).unwrap();
    let samples: Vec<f32> = noise(40 * split::RATE, 0.5);
    let with = |list: &[&str]| engine.transcribe(&samples, &Request { phrases: list, ..Request::default() }).unwrap().text;
    let plain = with(&[]);
    assert_eq!(with(&["", "  ", "日本"]), plain);
    let all: Vec<String> = ('A'..='Z').map(String::from).collect();
    with(&all.iter().map(String::as_str).collect::<Vec<_>>());
    let count = |text: &str, word: &str| text.split(' ').filter(|t| *t == word).count();
    assert!(all.iter().any(|w| count(&with(&[w]), w) > count(&plain, w)), "{plain}");
}

#[test]
fn odd_audio_and_cancelling() {
    let dir = small("odd");
    let engine = Engine::load(&dir.0, &options(3)).unwrap();
    for n in [0, 1, 159, 799] {
        assert_eq!(say(&engine, &vec![0.1; n]), "");
    }
    for n in [800, 801, 1279, 1280, 1281, 2719, 16000, 35 * 16000, 35 * 16000 + 1, 35 * 16000 + 900] {
        say(&engine, &noise(n, 1.0));
    }
    assert_eq!(say(&engine, &vec![0.0; 16000]), "");
    let mut broken = noise(32000, 1.0);
    broken[100] = f32::NAN;
    broken[2000] = f32::INFINITY;
    broken[3000] = f32::NEG_INFINITY;
    broken[4000] = f32::MAX;
    say(&engine, &broken);
    for v in [f32::NAN, f32::INFINITY, 1.0, -1.0, f32::MIN_POSITIVE, 1e-45] {
        say(&engine, &vec![v; 20000]);
    }

    for (at, layers) in [("layer0", 1), ("logits1", 2)] {
        let cancel = Cancel::default();
        let seen = Mutex::new(Vec::new());
        let r = engine.probe(&noise(160000, 0.5), &Request { cancel: Some(&cancel), ..Request::default() }, &|name, _| {
            if name == at {
                cancel.cancel();
            }
            seen.lock().unwrap().push(name.to_owned());
        });
        assert!(matches!(r, Err(Error::Cancelled)));
        let seen = seen.into_inner().unwrap();
        assert_eq!((seen.iter().filter(|n| n.starts_with("layer")).count(), seen.last().map(String::as_str)), (layers, Some(at)));
    }
    assert!(!say(&engine, &noise(16000, 0.5)).is_empty());
}

#[test]
fn damaged_files_are_errors() {
    let dir = small("damaged");
    let file = dir.0.join("model.safetensors");
    let good = std::fs::read(&file).unwrap();
    let list = 8 + u64::from_le_bytes(*good.first_chunk().unwrap()) as usize;
    let refused = |bytes: &[u8]| {
        std::fs::write(&file, bytes).unwrap();
        Engine::load(&dir.0, &options(2)).err().map(|e| e.to_string())
    };
    assert_eq!(refused(&good), None);
    for cut in [0, 7, 8, 100, list, list + 1, good.len() - 1] {
        assert!(refused(&good[..cut]).is_some(), "cut at {cut}");
    }
    for (at, value) in [(3, 0xff), (7, 0x7f), (8, b'x')] {
        let mut b = good.clone();
        b[at] = value;
        assert!(refused(&b).is_some(), "byte {at}");
    }
    for (from, to) in [("BF16", "FP16"), ("encoder_bridge", "encoder_brigde"), ("[64,4096]", "[4096,64]"), ("\"data_offsets\":[0,", "\"data_offsets\":[2,")] {
        let text = String::from_utf8(good[8..list].to_vec()).unwrap();
        assert!(text.contains(from), "{from}");
        let b = [&good[..8], text.replacen(from, to, 1).as_bytes(), &good[list..]].concat();
        assert!(refused(&b).is_some(), "{from}");
    }
    for part in ["linear_q.weight", "batch_norm.running_var", "token_embedding"] {
        let nan = weights(|name, x| {
            if name.contains(part) {
                x[5] = f32::NAN;
            }
        });
        assert!(refused(&nan).unwrap().contains("not numbers"), "{part}");
    }
    std::fs::remove_file(&file).unwrap();
    assert!(matches!(Engine::load(&dir.0, &options(1)), Err(Error::Io(..))));
    assert!(matches!(Engine::load(&dir.0, &Options { cpu: Some("abacus".into()), ..options(1) }), Err(Error::Request(_))));
}
