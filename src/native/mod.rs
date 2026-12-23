//! The only module with `unsafe`: CPU intrinsics, anonymous memory mappings, and lending a borrowed closure to pool threads.
#![allow(unsafe_code)]

mod mem;
mod pool;
mod simd;

pub use mem::{Buf, Pod};
pub use pool::Pool;
pub use simd::{Isa, Kernel, Simd};
