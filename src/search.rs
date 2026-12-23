//! Chooses the tokens. Without a word list that is always the likeliest one. A listed phrase that might fit is followed as a second path
//! beside the first; when both agree again, the one that explains the sound better stays.

use std::ops::Range;

/// Paths of one clip followed at a time.
pub const PATHS: usize = 4;
/// How much likelier, as a logarithm, a phrase is for being on the list.
const BONUS: f32 = 4.0;
/// A phrase is tried if its next token is at most this much less likely than the likeliest one.
const MARGIN: f32 = 9.0;
/// A phrase that costs this much more than its bonus is given up.
const SLACK: f32 = 5.0;
/// Paths that do not agree again after this many tokens will not; then the list is ignored.
const PATIENCE: usize = 16;
/// Phrases that count for a path until it agrees with the others again. Without a limit, saying names over and over would pay off.
const COUNTED: usize = 2;

/// What the model says about the next token of one path.
pub trait Next {
    /// The likeliest token and its log probability.
    fn best(&self) -> (u32, f32);
    fn of(&self, token: u32) -> f32;
}

#[derive(Default)]
struct Node {
    next: Vec<(u32, usize)>,
    ends: bool,
}

/// Phrases as a tree of tokens; the first node is the root.
#[derive(Default)]
pub struct Phrases(Vec<Node>);

impl Phrases {
    pub fn new(phrases: impl Iterator<Item = Vec<u32>>) -> Phrases {
        let mut nodes = vec![Node::default()];
        for phrase in phrases.filter(|p| !p.is_empty()) {
            let mut at = 0;
            for token in phrase {
                at = match nodes[at].next.iter().find(|n| n.0 == token) {
                    Some(n) => n.1,
                    None => {
                        nodes.push(Node::default());
                        let new = nodes.len() - 1;
                        nodes[at].next.push((token, new));
                        new
                    }
                };
            }
            nodes[at].ends = true;
        }
        Phrases(if nodes.len() > 1 { nodes } else { Vec::new() })
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn child(&self, node: usize, token: u32) -> Option<usize> {
        self.0.get(node)?.next.iter().find(|n| n.0 == token).map(|n| n.1)
    }

    fn next(&self, node: usize) -> &[(u32, usize)] {
        self.0.get(node).map_or(&[], |n| &n.next)
    }
}

#[derive(Clone)]
pub struct Path {
    /// Which of the clip's memories holds its past.
    pub slot: usize,
    pub tokens: Vec<u32>,
    /// Log probability up to and including each token, with what phrases earned.
    scores: Vec<f32>,
    /// The phrase it is held to, and its score when that began.
    held: Option<(usize, f32)>,
    /// Phrases that its last tokens began by themselves.
    begun: Vec<usize>,
    /// The phrases that earned a bonus since the paths last agreed.
    counted: Vec<usize>,
    /// Its last token earned one, if that is not the beginning of a longer word.
    earned: bool,
    ended: bool,
}

impl Path {
    pub fn is_held(&self) -> bool {
        self.held.is_some()
    }

    fn score(&self) -> f32 {
        self.scores.last().copied().unwrap_or(0.0)
    }

    fn push(&mut self, token: u32, score: f32) {
        self.tokens.push(token);
        self.scores.push(self.score() + score);
    }

    /// For completing the phrase that ends at this node.
    fn earn(&mut self, node: usize) {
        if self.counted.contains(&node) || self.counted.len() >= COUNTED {
            return;
        }
        self.counted.push(node);
        self.earned = true;
        if let Some(s) = self.scores.last_mut() {
            *s += BONUS;
        }
    }
}

/// A path that begins as a copy of another one's past.
pub struct Copy {
    pub from: usize,
    pub to: usize,
}

pub struct Search<'a> {
    phrases: &'a Phrases,
    end: u32,
    most: usize,
    /// Whether a token goes on with the word before it.
    goes_on: &'a dyn Fn(u32) -> bool,
    paths: Vec<Path>,
}

impl<'a> Search<'a> {
    pub fn new(phrases: &'a Phrases, end: u32, most: usize, goes_on: &'a dyn Fn(u32) -> bool) -> Self {
        let first =
            Path { slot: 0, tokens: Vec::new(), scores: Vec::new(), held: None, begun: Vec::new(), counted: Vec::new(), earned: false, ended: most == 0 };
        Search { phrases, end, most, goes_on, paths: vec![first] }
    }

    /// The paths that need another token.
    pub fn live(&self) -> impl Iterator<Item = &Path> {
        self.paths.iter().filter(|p| !p.ended)
    }

    /// Goes one token further on every live path; `next` are what the model says about them, in the same order.
    pub fn advance(&mut self, next: &[impl Next]) -> Vec<Copy> {
        let mut rivals = Vec::new();
        let mut next = next.iter();
        for path in self.paths.iter_mut().filter(|p| !p.ended) {
            let Some(next) = next.next() else { break };
            match path.held {
                Some((node, from)) => {
                    let ways = self.phrases.next(node).iter().map(|&(token, to)| (token, to, next.of(token)));
                    let Some((token, to, score)) = ways.reduce(|a, b| if b.2 > a.2 { b } else { a }) else {
                        path.ended = true;
                        continue;
                    };
                    path.push(token, score);
                    Self::hold(self.phrases, path, to, from);
                }
                None => {
                    let (best, score) = next.best();
                    // At the last token there is no room for another way.
                    let nodes = [0].iter().chain(&path.begun).take(if path.tokens.len() + 1 < self.most { usize::MAX } else { 0 });
                    for &node in nodes {
                        for &(token, to) in self.phrases.next(node) {
                            let likely = next.of(token);
                            if token != best && likely >= score - MARGIN {
                                let mut rival = path.clone();
                                rival.begun.clear();
                                rival.earned = false;
                                rival.push(token, likely);
                                Self::hold(self.phrases, &mut rival, to, path.score());
                                rivals.push(rival);
                            }
                        }
                    }
                    let taken_back = if path.earned && (self.goes_on)(best) { BONUS } else { 0.0 };
                    if taken_back > 0.0 {
                        path.counted.pop();
                    }
                    path.earned = false;
                    path.push(best, score - taken_back);
                    let begun = path.begun.iter().chain(&[0]).filter_map(|&n| self.phrases.child(n, best)).collect::<Vec<_>>();
                    if let Some(&node) = begun.iter().find(|&&n| self.phrases.0[n].ends) {
                        path.earn(node);
                    }
                    path.begun = begun;
                    path.ended = best == self.end;
                }
            }
            path.ended |= path.tokens.len() >= self.most;
        }
        self.paths.retain(|p| p.held.is_none_or(|(_, from)| p.score() - from > -(BONUS + SLACK) && !p.ended));
        self.settle();
        if let [alone] = &mut self.paths[..] {
            alone.counted.clear();
        }
        self.admit(rivals)
    }

    /// Holds the path to the phrase, or lets it go if this was its end.
    fn hold(phrases: &Phrases, path: &mut Path, node: usize, from: f32) {
        path.held = Some((node, from));
        if phrases.0[node].ends {
            path.held = None;
            path.earn(node);
            path.begun = vec![node];
        }
    }

    /// Finds free memories for new paths, the most likely first.
    fn admit(&mut self, mut rivals: Vec<Path>) -> Vec<Copy> {
        rivals.sort_by(|a, b| b.score().total_cmp(&a.score()));
        let mut copies = Vec::new();
        let mut rivals = std::collections::VecDeque::from(rivals);
        while let Some(mut rival) = rivals.pop_front() {
            // Its past is that of a path that may itself just have been given up, but whose memory is still there and must stay for others.
            let is_free = |slot: &usize| self.paths.iter().chain(&rivals).all(|p| p.slot != *slot);
            let Some(to) = (0..PATHS).find(is_free) else { continue };
            copies.push(Copy { from: rival.slot, to });
            rival.slot = to;
            self.paths.push(rival);
        }
        copies
    }

    /// Drops the less likely one of two paths that agree again.
    fn settle(&mut self) {
        let mut a = 0;
        while a < self.paths.len() {
            let mut b = a + 1;
            while b < self.paths.len() {
                match worse(&self.paths[a], &self.paths[b]) {
                    Some(true) => {
                        // It takes the other one's place, as those after it are measured against the first.
                        self.paths[a] = self.paths.remove(b);
                        self.paths[a].counted.clear();
                        b = a + 1;
                    }
                    Some(false) => {
                        self.paths.remove(b);
                        self.paths[a].counted.clear();
                    }
                    None => b += 1,
                }
            }
            a += 1;
        }
    }

    pub fn result(self) -> Vec<u32> {
        let best = self.paths.into_iter().reduce(|a, b| if b.score() > a.score() { b } else { a });
        let mut tokens = best.map(|p| p.tokens).unwrap_or_default();
        tokens.retain(|&t| t != self.end);
        tokens
    }
}

/// Whether the first path (true) or the second (false) can go, or neither yet.
fn worse(a: &Path, b: &Path) -> Option<bool> {
    if a.held.is_some() || b.held.is_some() {
        return None;
    }
    let same = a.tokens.iter().zip(&b.tokens).take_while(|(a, b)| a == b).count();
    if a.tokens.len() == b.tokens.len() && same == a.tokens.len() {
        return Some(false);
    }
    // The last two tokens of one path, found again in the other after the point where they parted.
    let meeting = |x: &Path, y: &Path| -> Option<(usize, usize)> {
        let end = x.tokens.len();
        let tail = |r: Range<usize>, p: &Path| (r.start >= same).then(|| p.tokens.get(r).map(<[u32]>::to_vec)).flatten();
        let last = tail(end.checked_sub(2)?..end, x)?;
        (same + 2..=y.tokens.len()).rev().find(|&e| tail(e - 2..e, y).as_ref() == Some(&last)).map(|e| (end - 1, e - 1))
    };
    if let Some((i, j)) = meeting(a, b) {
        return Some(b.scores[j] > a.scores[i]);
    }
    if let Some((j, i)) = meeting(b, a) {
        return Some(b.scores[j] > a.scores[i]);
    }
    // The later one is the one that follows the list. A model led astray by it may repeat itself, which costs little.
    if a.tokens.len().max(b.tokens.len()) > same + PATIENCE {
        return Some(false);
    }
    (a.ended && b.ended).then(|| b.score() > a.score())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Log probabilities after each past; whatever is not named is very unlikely, and the end follows where nothing is.
    struct Model(HashMap<Vec<u32>, Likely>);
    struct Row(Likely);
    type Likely = Vec<(u32, f32)>;

    const END: u32 = 0;

    impl Next for Row {
        fn best(&self) -> (u32, f32) {
            self.0.iter().copied().reduce(|a, b| if b.1 > a.1 { b } else { a }).unwrap_or((END, 0.0))
        }
        fn of(&self, token: u32) -> f32 {
            self.0.iter().find(|n| n.0 == token).map_or(-30.0, |n| n.1)
        }
    }

    impl Model {
        fn write(&self, phrases: &[&[u32]], most: usize) -> Vec<u32> {
            let phrases = Phrases::new(phrases.iter().map(|p| p.to_vec()));
            let goes_on = |t: u32| t >= 100;
            let mut search = Search::new(&phrases, END, most, &goes_on);
            let mut pasts = vec![Vec::new(); PATHS];
            while search.live().next().is_some() {
                let rows: Vec<Row> = search.live().map(|p| Row(self.0.get(&p.tokens).cloned().unwrap_or_default())).collect();
                let slots: Vec<usize> = search.live().map(|p| p.slot).collect();
                for p in search.live() {
                    assert_eq!(pasts[p.slot], p.tokens[..p.tokens.len().max(1) - 1], "the memory is another path's");
                }
                search.live().for_each(|p| pasts[p.slot] = p.tokens.clone());
                assert!(slots.iter().all(|s| *s < PATHS && slots.iter().filter(|t| *t == s).count() == 1));
                for c in search.advance(&rows) {
                    pasts[c.to] = pasts[c.from].clone();
                }
            }
            search.result()
        }
    }

    type After<'a> = (&'a [u32], &'a [(u32, f32)]);

    fn model(rows: &[After]) -> Model {
        Model(rows.iter().map(|(k, v)| (k.to_vec(), v.to_vec())).collect())
    }

    #[test]
    fn a_listed_phrase_wins_if_the_sound_allows_it() {
        // 1 2 5 6 is what the model hears, 1 3 104 5 6 what was said.
        let hears = |cost: f32| {
            model(&[
                (&[], &[(1, -0.1)]),
                (&[1], &[(2, -0.5), (3, -0.5 - cost)]),
                (&[1, 2], &[(5, -0.1)]),
                (&[1, 2, 5], &[(6, -0.1)]),
                (&[1, 3], &[(104, -0.2), (7, -0.1)]),
                (&[1, 3, 104], &[(5, -0.1)]),
                (&[1, 3, 104, 5], &[(6, -0.1)]),
            ])
        };
        assert_eq!(hears(2.0).write(&[], 99), [1, 2, 5, 6]);
        assert_eq!(hears(2.0).write(&[&[3, 104]], 99), [1, 3, 104, 5, 6]);
        assert_eq!(hears(2.0).write(&[&[8, 9], &[3, 104], &[3, 105]], 99), [1, 3, 104, 5, 6]);
        assert_eq!(hears(5.0).write(&[&[3, 104]], 99), [1, 2, 5, 6]);
        assert_eq!(hears(20.0).write(&[&[3, 104]], 99), [1, 2, 5, 6]);
    }

    #[test]
    fn a_phrase_that_is_heard_anyway_is_not_replaced_by_a_similar_one() {
        let m = model(&[(&[], &[(1, -0.3), (2, -2.0)]), (&[1], &[(5, -0.1)]), (&[2], &[(5, -0.1)]), (&[1, 5], &[(6, -0.1)]), (&[2, 5], &[(6, -0.1)])]);
        assert_eq!(m.write(&[&[2]], 99), [2, 5, 6]);
        assert_eq!(m.write(&[&[2], &[1]], 99), [1, 5, 6]);
    }

    #[test]
    fn the_beginning_of_a_longer_word_is_not_the_phrase() {
        let m = model(&[
            (&[], &[(1, -0.3), (2, -2.0)]),
            (&[1], &[(5, -0.1)]),
            (&[1, 5], &[(6, -0.1)]),
            (&[2], &[(105, -0.1)]),
            (&[2, 105], &[(5, -0.1)]),
            (&[2, 105, 5], &[(6, -0.1)]),
        ]);
        assert_eq!(m.write(&[&[2]], 99), [1, 5, 6]);
    }

    #[test]
    fn a_phrase_begun_by_itself_is_carried_on() {
        let m = model(&[(&[], &[(1, -0.1)]), (&[1], &[(2, -0.2), (103, -2.0)]), (&[1, 2], &[(5, -0.1)]), (&[1, 103], &[(5, -0.1)])]);
        assert_eq!(m.write(&[&[1, 103]], 99), [1, 103, 5]);
    }

    #[test]
    fn phrases_heard_before_do_not_use_up_the_list() {
        let m = model(&[
            (&[], &[(1, -0.1)]),
            (&[1], &[(2, -0.1)]),
            (&[1, 2], &[(5, -0.1)]),
            (&[1, 2, 5], &[(4, -0.3), (3, -2.0)]),
            (&[1, 2, 5, 4], &[(6, -0.1)]),
            (&[1, 2, 5, 4, 6], &[(7, -0.1)]),
            (&[1, 2, 5, 3], &[(6, -0.1)]),
            (&[1, 2, 5, 3, 6], &[(7, -0.1)]),
        ]);
        assert_eq!(m.write(&[&[3]], 99), [1, 2, 5, 3, 6, 7]);
        assert_eq!(m.write(&[&[1], &[2], &[3]], 99), [1, 2, 5, 3, 6, 7]);
    }

    #[test]
    fn repeating_a_phrase_does_not_pay_off() {
        // After the phrase 2, more of it costs next to nothing.
        let mut rows: Vec<(Vec<u32>, Likely)> = vec![(vec![], vec![(1, -0.1), (2, -3.0)]), (vec![1], vec![(5, -0.1)]), (vec![1, 5], vec![(6, -0.1)])];
        for n in 1..60 {
            rows.push((vec![2; n], vec![(2, -0.01), (3, -1.5)]));
        }
        let m = Model(rows.into_iter().collect());
        assert_eq!(m.write(&[&[2]], 50), [1, 5, 6]);
        // What ends by itself may win, but nothing is gained by saying more.
        assert_eq!(m.write(&[&[2], &[3]], 50), [2, 3]);
    }

    #[test]
    fn always_ends() {
        // A model that never stops, and phrases everywhere.
        struct Endless;
        impl Next for Endless {
            fn best(&self) -> (u32, f32) {
                (1, -0.1)
            }
            fn of(&self, token: u32) -> f32 {
                -(token as f32) / 10.0
            }
        }
        let phrases = Phrases::new([vec![2, 3], vec![1, 4], vec![5], vec![2]].into_iter());
        for most in 0..40 {
            let mut search = Search::new(&phrases, END, most, &|_| false);
            let mut steps = 0;
            while search.live().next().is_some() {
                let rows: Vec<Endless> = search.live().map(|_| Endless).collect();
                assert!(rows.len() <= PATHS);
                search.advance(&rows);
                steps += 1;
            }
            assert!(steps <= most && search.result().len() == most, "{most}");
        }
    }
}
