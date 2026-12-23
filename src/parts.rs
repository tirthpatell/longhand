use std::sync::{Mutex, PoisonError};

/// Disjoint pieces of one slice that pool tasks pick up by index.
pub struct Parts<'a, T>(Vec<Mutex<Option<&'a mut [T]>>>);

impl<'a, T> Parts<'a, T> {
    pub fn new(data: &'a mut [T], size: usize) -> Self {
        Parts(data.chunks_mut(size.max(1)).map(|c| Mutex::new(Some(c))).collect())
    }

    pub fn sizes(mut data: &'a mut [T], sizes: impl IntoIterator<Item = usize>) -> Self {
        let cut = sizes.into_iter().map(|n| Mutex::new(data.split_off_mut(..n.min(data.len()))));
        Parts(cut.collect())
    }

    /// The piece, or an empty slice if it was already taken.
    pub fn take(&self, i: usize) -> &'a mut [T] {
        self.0.get(i).and_then(|p| p.lock().unwrap_or_else(PoisonError::into_inner).take()).unwrap_or_default()
    }
}

/// Cuts `total` units into `(first, count)` runs that get shorter towards the end, so that threads finish together.
pub fn guided(total: usize, threads: usize, longest: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut first = 0;
    while first < total {
        let count = ((total - first) / (2 * threads)).clamp(1, longest);
        out.push((first, count));
        first += count;
    }
    out
}
