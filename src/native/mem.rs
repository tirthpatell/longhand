use std::io;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};

mod sealed {
    pub trait Sealed {}
}

/// Element types for which any bit pattern, including zero, is a valid value.
pub trait Pod: Copy + Send + Sync + sealed::Sealed + 'static {}
macro_rules! pod {
    ($($t:ty)*) => { $(impl sealed::Sealed for $t {} impl Pod for $t {})* };
}
pod!(u8 i8 u16 f32);

/// Zeroed memory straight from the system: dropping it returns the pages at once (on Unix), which `malloc` does not promise.
pub struct Buf<T: Pod> {
    data: *mut T,
    len: usize,
    _own: PhantomData<T>,
}

// SAFETY: the mapping is owned by exactly one `Buf`, and `T` itself is `Send + Sync`.
unsafe impl<T: Pod> Send for Buf<T> {}
// SAFETY: shared access only hands out `&[T]`.
unsafe impl<T: Pod> Sync for Buf<T> {}

impl<T: Pod> Buf<T> {
    pub fn new(len: usize) -> io::Result<Self> {
        if len == 0 {
            return Ok(Buf::default());
        }
        let bytes = len.checked_mul(size_of::<T>()).filter(|&b| b <= isize::MAX as usize);
        let bytes = bytes.ok_or_else(|| io::Error::from(io::ErrorKind::OutOfMemory))?;
        let data = map(bytes)?;
        Ok(Buf { data: data.cast(), len, _own: PhantomData })
    }
}

impl<T: Pod> Default for Buf<T> {
    fn default() -> Self {
        Buf { data: std::ptr::NonNull::dangling().as_ptr(), len: 0, _own: PhantomData }
    }
}

impl<T: Pod> Deref for Buf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: `data` is aligned and valid for `len` initialised (zeroed) elements while `self` lives.
        unsafe { std::slice::from_raw_parts(self.data, self.len) }
    }
}

impl<T: Pod> DerefMut for Buf<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `deref`, and `&mut self` makes the access exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.data, self.len) }
    }
}

impl<T: Pod> Drop for Buf<T> {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: exactly the memory `new` got from `map`, given back once.
            unsafe { unmap(self.data.cast(), self.len * size_of::<T>()) };
        }
    }
}

#[cfg(unix)]
fn map(bytes: usize) -> io::Result<*mut u8> {
    // SAFETY: a fresh private anonymous mapping, no existing memory is touched.
    let data = unsafe { libc::mmap(std::ptr::null_mut(), bytes, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
    if data == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    // With pages of 4 KB, finding the next page of a large matrix takes longer than reading it.
    #[cfg(target_os = "linux")]
    if bytes >= 16 << 20 {
        // SAFETY: advice about the mapping just made. If the system does not follow it, only speed is lost.
        unsafe { libc::madvise(data, bytes, libc::MADV_HUGEPAGE) };
    }
    Ok(data.cast())
}

/// # Safety
/// `data` and `bytes` are from one call of `map`, and nothing uses that memory any more.
#[cfg(unix)]
unsafe fn unmap(data: *mut u8, bytes: usize) {
    // SAFETY: as this function's own.
    unsafe { libc::munmap(data.cast(), bytes) };
}

#[cfg(not(unix))]
fn layout(bytes: usize) -> io::Result<std::alloc::Layout> {
    std::alloc::Layout::from_size_align(bytes, 4096).map_err(|_| io::ErrorKind::OutOfMemory.into())
}

#[cfg(not(unix))]
fn map(bytes: usize) -> io::Result<*mut u8> {
    // SAFETY: `Buf::new` never asks for zero bytes.
    let data = unsafe { std::alloc::alloc_zeroed(layout(bytes)?) };
    if data.is_null() { Err(io::ErrorKind::OutOfMemory.into()) } else { Ok(data) }
}

/// # Safety
/// `data` and `bytes` are from one call of `map`, and nothing uses that memory any more.
#[cfg(not(unix))]
unsafe fn unmap(data: *mut u8, bytes: usize) {
    if let Ok(layout) = layout(bytes) {
        // SAFETY: as this function's own, with the layout `map` used.
        unsafe { std::alloc::dealloc(data, layout) };
    }
}
