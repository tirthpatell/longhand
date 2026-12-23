//! `tokenizer.json`: from token numbers to text, and the numbers of the marks a prompt is made of.

use crate::error::{Error, Result, bad};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// The languages the models were trained on.
pub const LANGUAGES: [&str; 14] = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"];

/// Longest phrase in bytes. Splitting takes time by the square of a word's length.
const LONGEST: usize = 400;

pub struct Tokens {
    /// UTF-8 of each token, not always whole characters; marks are empty.
    pieces: Vec<Vec<u8>>,
    /// The numbers of all pieces and marks.
    numbers: HashMap<String, u32>,
    /// Which neighbours become one piece, the lowest rank first: rank and result.
    merges: HashMap<(u32, u32), (usize, u32)>,
}

#[derive(Deserialize)]
struct Raw {
    model: RawModel,
    added_tokens: Vec<Added>,
}

#[derive(Deserialize)]
struct RawModel {
    vocab: HashMap<String, u32>,
    merges: Vec<(String, String)>,
}

#[derive(Deserialize)]
struct Added {
    id: u32,
    special: bool,
}

impl Tokens {
    pub fn read(path: &Path, vocab: usize) -> Result<Tokens> {
        let text = std::fs::read(path).map_err(|e| Error::Io(format!("cannot read {}", path.display()), e))?;
        Self::parse(&text, vocab)
    }

    fn parse(text: &[u8], vocab: usize) -> Result<Tokens> {
        let raw: Raw = serde_json::from_slice(text).map_err(|e| Error::Model(format!("tokenizer.json: {e}")))?;
        let marks: HashSet<u32> = raw.added_tokens.iter().filter(|t| t.special).map(|t| t.id).collect();
        let mut pieces = vec![Vec::new(); vocab];
        for (piece, &id) in &raw.model.vocab {
            let Some(to) = pieces.get_mut(id as usize) else {
                return bad("tokenizer.json has more tokens than the model");
            };
            if marks.contains(&id) {
                continue;
            }
            let byte = piece.strip_prefix("<0x").and_then(|p| p.strip_suffix('>')).filter(|p| p.len() == 2);
            *to = match byte.and_then(|b| u8::from_str_radix(b, 16).ok()) {
                Some(b) => vec![b],
                None => piece.replace('▁', " ").into_bytes(),
            };
        }
        let numbers = raw.model.vocab;
        let merge = |(rank, (a, b)): (usize, &(String, String))| Some(((*numbers.get(a)?, *numbers.get(b)?), (rank, *numbers.get(&format!("{a}{b}"))?)));
        let merges = raw.model.merges.iter().enumerate().filter_map(merge).collect();
        let tokens = Tokens { pieces, numbers, merges };
        if [true, false].iter().any(|&verbatim| tokens.prompt(None, verbatim).is_none()) {
            return bad("tokenizer.json lacks a mark of the prompt");
        }
        Ok(tokens)
    }

    /// The tokens of a phrase as it stands within a sentence; none if it cannot be written with them or is too long to be one.
    pub fn split(&self, phrase: &str) -> Vec<u32> {
        if phrase.len() > LONGEST {
            return Vec::new();
        }
        phrase.split_whitespace().map(|word| self.split_word(word)).collect::<Option<Vec<_>>>().unwrap_or_default().concat()
    }

    fn split_word(&self, word: &str) -> Option<Vec<u32>> {
        let mut out = Vec::new();
        for c in std::iter::once('▁').chain(word.chars()) {
            let mut utf8 = [0; 4];
            let piece: &str = c.encode_utf8(&mut utf8);
            match self.numbers.get(piece) {
                Some(&id) => out.push(id),
                None => {
                    for b in piece.bytes() {
                        out.push(*self.numbers.get(&format!("<0x{b:02X}>"))?);
                    }
                }
            }
        }
        while let Some((_, id, i)) = out.windows(2).enumerate().filter_map(|(i, p)| self.merges.get(&(p[0], p[1])).map(|m| (m.0, m.1, i))).min() {
            out[i] = id;
            out.remove(i + 1);
        }
        Some(out)
    }

    /// Whether this token is more of the word before it.
    pub fn goes_on(&self, token: u32) -> bool {
        let piece = self.pieces.get(token as usize).map(Vec::as_slice).unwrap_or_default();
        piece.first().is_some_and(|b| b.is_ascii_alphanumeric() || !b.is_ascii())
    }

    /// What the decoder starts with. Without a language the model finds it out from the sound.
    pub fn prompt(&self, language: Option<&str>, verbatim: bool) -> Option<Vec<u32>> {
        let style = if verbatim { "<|verbatim|>" } else { "<|clean|>" };
        let language = format!("<|{}|>", language.unwrap_or("unklang"));
        let words = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", style, &language];
        words.iter().map(|w| self.numbers.get(*w).copied()).collect()
    }

    pub fn text(&self, tokens: &[u32]) -> String {
        let bytes: Vec<u8> = tokens.iter().filter_map(|&t| self.pieces.get(t as usize)).flatten().copied().collect();
        String::from_utf8_lossy(&bytes).trim().to_owned()
    }
}

/// Whether most letters are Chinese characters or kana: these languages are written without spaces.
pub fn is_chinese_or_japanese(texts: &[String]) -> bool {
    let (mut all, mut those) = (0, 0);
    for c in texts.iter().flat_map(|t| t.chars()).filter(|c| c.is_alphabetic()) {
        all += 1;
        those += matches!(c, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '\u{f900}'..='\u{faff}' | '\u{ff66}'..='\u{ff9f}' | '\u{20000}'..='\u{323af}')
            as usize;
    }
    2 * those > all
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = r#"{"added_tokens": [{"id": 0, "special": true}, {"id": 1, "special": true}, {"id": 2, "special": true}, {"id": 3, "special": true},
        {"id": 4, "special": true}, {"id": 5, "special": true}], "model": {"vocab": {"<|startofcontext|>": 0, "<|startoftranscript|>": 1, "<|pnc|>": 2,
        "<|clean|>": 3, "<|verbatim|>": 4, "<|unklang|>": 5, "▁": 6, "▁caf": 7, "<0xC3>": 8, "<0xA9>": 9, "s": 10, "c": 11, "a": 12, "f": 13, "▁c": 14, "af": 15},
        "merges": [["a", "f"], ["▁", "c"], ["▁c", "af"], ["s", "x"]]}}"#;

    #[test]
    fn joins_pieces_and_bytes() {
        let t = Tokens::parse(FILE.as_bytes(), 16).unwrap();
        assert_eq!(t.prompt(None, false).unwrap(), [6, 0, 1, 2, 3, 5]);
        assert_eq!(t.prompt(None, true).unwrap(), [6, 0, 1, 2, 4, 5]);
        assert_eq!(t.prompt(Some("de"), true), None);
        assert_eq!(t.text(&[6, 3, 7, 8, 9, 10, 7, 5, 99]), "cafés caf");
        assert_eq!(t.text(&[7, 8]), "caf\u{fffd}");
    }

    #[test]
    fn splits_phrases_as_the_model_writes_them() {
        let t = Tokens::parse(FILE.as_bytes(), 16).unwrap();
        assert_eq!(t.split("café  cafs "), [7, 8, 9, 7, 10]);
        assert_eq!(t.split("cé"), [14, 8, 9]);
        assert_eq!((t.split(""), t.split("caf caf日")), (vec![], vec![]));
        assert!(t.split(&"caf ".repeat(200)).is_empty());
        assert_eq!([7, 8, 10, 5, 99].map(|i| t.goes_on(i)), [false, true, true, false, false]);
    }

    #[test]
    fn refuses_other_files() {
        assert!(matches!(Tokens::parse(FILE.as_bytes(), 8), Err(Error::Model(_))));
        assert!(matches!(Tokens::parse(FILE.replace("pnc", "xyz").as_bytes(), 16), Err(Error::Model(_))));
        assert!(matches!(Tokens::parse(b"{}", 16), Err(Error::Model(_))));
    }

    #[test]
    fn tells_chinese_and_japanese_by_their_letters() {
        let of = |t: &str| is_chinese_or_japanese(&[t.into()]);
        assert!(of("今日はGoの話です。") && of("你好，世界") && of("カタカナ"));
        assert!(!of("Tokyo (東京) is large") && !of("안녕하세요") && !of("123") && !of(""));
    }
}
