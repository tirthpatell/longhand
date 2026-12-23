//! Reads tensors out of a `safetensors` file: a length, a JSON list of names, shapes and places, then the plain values.

use crate::error::{Error, Result, bad};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::Path;

/// The list of the largest known model has 0.2 MB.
const LONGEST_LIST: u64 = 16 << 20;

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: (u64, u64),
}

pub struct Tensors {
    file: File,
    start: u64,
    entries: HashMap<String, Entry>,
}

/// Where a tensor's values are in the file.
#[derive(Clone, Copy, Debug)]
pub struct Place(u64);

impl Tensors {
    pub fn open(path: &Path) -> Result<Tensors> {
        let unreadable = |e| Error::Io(format!("cannot read {}", path.display()), e);
        let file = File::open(path).map_err(unreadable)?;
        let size = file.metadata().map_err(unreadable)?.len();
        let mut length = [0; 8];
        read_at(&file, &mut length, 0).map_err(unreadable)?;
        let length = u64::from_le_bytes(length);
        if length > LONGEST_LIST || length + 8 > size {
            return bad("the weights' list is longer than the file");
        }
        let mut list = vec![0; length as usize];
        read_at(&file, &mut list, 8).map_err(unreadable)?;
        let mut all: HashMap<String, serde_json::Value> = serde_json::from_slice(&list).map_err(|e| Error::Model(format!("the weights' list: {e}")))?;
        all.remove("__metadata__");
        let start = 8 + length;
        let mut entries = HashMap::with_capacity(all.len());
        for (name, value) in all {
            let e: Entry = serde_json::from_value(value).map_err(|e| Error::Model(format!("{name}: {e}")))?;
            if e.data_offsets.0 > e.data_offsets.1 || e.data_offsets.1 > size - start {
                return bad(format!("{name} lies outside the file"));
            }
            entries.insert(name, e);
        }
        Ok(Tensors { file, start, entries })
    }

    /// The place of a tensor of brain floats with exactly this shape.
    pub fn find(&self, name: &str, shape: &[usize]) -> Result<Place> {
        let Some(e) = self.entries.get(name) else {
            return bad(format!("{name} is missing"));
        };
        let bytes = 2 * shape.iter().product::<usize>() as u64;
        if e.dtype != "BF16" || e.shape != shape || e.data_offsets.1 - e.data_offsets.0 != bytes {
            return bad(format!("{name} is {} {:?}, not BF16 {shape:?}", e.dtype, e.shape));
        }
        Ok(Place(self.start + e.data_offsets.0))
    }

    /// Fills `out` with the values from the `first`th on. `raw` is working memory.
    pub fn read(&self, place: Place, first: usize, raw: &mut Vec<u8>, out: &mut [u16]) -> Result<()> {
        raw.resize(2 * out.len(), 0);
        read_at(&self.file, raw, place.0 + 2 * first as u64).map_err(|e| Error::Io("cannot read the weights".into(), e))?;
        for (o, b) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
            *o = u16::from_le_bytes(*b);
        }
        Ok(())
    }

    pub fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let place = self.find(name, shape)?;
        let mut half = vec![0; shape.iter().product()];
        self.read(place, 0, &mut Vec::new(), &mut half)?;
        let out: Vec<f32> = half.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
        if !out.iter().all(|v| v.is_finite()) {
            return bad(format!("{name} has values that are not numbers"));
        }
        Ok(out)
    }
}

/// Does not depend on where the last read ended, so several threads can use `file`.
#[cfg(unix)]
fn read_at(file: &File, out: &mut [u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, out, at)
}

#[cfg(windows)]
fn read_at(file: &File, mut out: &mut [u8], mut at: u64) -> io::Result<()> {
    while !out.is_empty() {
        match std::os::windows::fs::FileExt::seek_read(file, out, at) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                out = &mut out[n..];
                at += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}
