//! Cuts long audio at quiet spots into pieces of at most 35 s, the longest the model was trained on.

use std::ops::Range;

pub const RATE: usize = 16000;
const LONGEST: usize = 35 * RATE;
/// A cut is looked for in the last five seconds.
const SEARCH: usize = 5 * RATE;
/// 20 ms.
const STEP: usize = RATE / 50;
/// Steps that have to be quiet together, 0.2 s: the stop before a "t" is quiet too, but shorter.
const QUIET: usize = 10;

pub fn pieces(x: &[f32]) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    while x.len() - start > LONGEST {
        let from = start + LONGEST - SEARCH;
        let level: Vec<f32> = x[from..from + SEARCH].chunks_exact(STEP).map(|s| s.iter().map(|v| v * v).sum()).collect();
        let sums = level.windows(QUIET).map(|w| w.iter().sum::<f32>()).enumerate();
        let quietest = sums.reduce(|a, b| if b.1 < a.1 { b } else { a }).map_or(0, |q| q.0);
        let end = from + (quietest + QUIET / 2) * STEP;
        out.push(start..end);
        start = end;
    }
    out.push(start..x.len());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_in_the_middle_of_a_pause() {
        let mut x = vec![0.5; 100 * RATE];
        x[32 * RATE..33 * RATE].fill(0.0);
        x[31 * RATE..31 * RATE + 1000].fill(0.0);
        let cuts = pieces(&x);
        assert_eq!((cuts[0].start, cuts[cuts.len() - 1].end), (0, x.len()));
        assert!((32 * RATE..33 * RATE).contains(&cuts[0].end), "{cuts:?}");
        assert!(cuts.iter().all(|c| c.len() <= LONGEST) && cuts.windows(2).all(|c| c[0].end == c[1].start), "{cuts:?}");
    }

    #[test]
    fn short_audio_stays_whole() {
        for n in [0, 1, LONGEST - 1, LONGEST] {
            assert_eq!(pieces(&vec![0.1; n]), std::iter::once(0..n).collect::<Vec<_>>());
        }
        assert_eq!(pieces(&vec![0.1; LONGEST + 1]).len(), 2);
    }
}
