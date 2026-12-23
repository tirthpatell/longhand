use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

type Task<'a> = dyn Fn(usize, usize) + Sync + 'a;

/// How long a thread stays awake for the next job. Writing one word is a few dozen jobs of some microseconds, and waking up takes longer.
const AWAKE: Duration = Duration::from_micros(60);

#[derive(Default)]
struct State {
    job: Option<&'static Task<'static>>,
    active: usize,
    asleep: usize,
    stop: bool,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    work: Condvar,
    idle: Condvar,
    /// Number of the current job. Changed under the lock; read without it only as a hint.
    epoch: AtomicU64,
    /// A copy of `State::active`, likewise only a hint.
    busy: AtomicUsize,
    next: AtomicUsize,
    total: AtomicUsize,
    panicked: AtomicBool,
}

/// Waits a short while for `ready` without giving up the CPU.
fn linger(ready: impl Fn() -> bool) {
    let start = Instant::now();
    loop {
        for _ in 0..32 {
            if ready() {
                return;
            }
            std::hint::spin_loop();
        }
        if start.elapsed() > AWAKE {
            return;
        }
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Never unwinds.
    fn drain(&self, task: &Task<'_>, worker: usize) {
        let work = AssertUnwindSafe(|| {
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                if i >= self.total.load(Ordering::Relaxed) {
                    break;
                }
                task(i, worker);
            }
        });
        if let Err(payload) = catch_unwind(work) {
            // Its destructor is the task's code too and might panic.
            std::mem::forget(payload);
            self.panicked.store(true, Ordering::Relaxed);
            self.next.store(usize::MAX / 2, Ordering::Relaxed);
        }
    }
}

/// On drop, even by unwinding, withdraws the job and waits until no worker uses it.
struct Lent<'a>(&'a Shared);

impl Drop for Lent<'_> {
    fn drop(&mut self) {
        self.0.lock().job = None;
        // From here on `active` only falls.
        linger(|| self.0.busy.load(Ordering::Relaxed) == 0);
        let mut st = self.0.lock();
        while st.active > 0 {
            st = self.0.idle.wait(st).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// A worker counted in `active` for as long as this lives.
struct Active<'a>(&'a Shared);

impl Drop for Active<'_> {
    fn drop(&mut self) {
        let mut st = self.0.lock();
        st.active -= 1;
        self.0.busy.store(st.active, Ordering::Relaxed);
        if st.active == 0 {
            self.0.idle.notify_one();
        }
    }
}

/// Threads that sleep between jobs, except for a moment after each. The caller always works too and never waits for a thread that has
/// not joined yet.
pub struct Pool {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl Pool {
    pub fn new(threads: usize) -> std::io::Result<Pool> {
        let shared = Arc::new(Shared::default());
        let mut pool = Pool { shared, threads: Vec::new() };
        for w in 1..threads.max(1) {
            let sh = pool.shared.clone();
            let t = std::thread::Builder::new().name(format!("speech-{w}")).spawn(move || worker(&sh, w))?;
            pool.threads.push(t);
        }
        Ok(pool)
    }

    pub fn threads(&self) -> usize {
        self.threads.len() + 1
    }

    /// Calls `task(index, worker)` once for every index below `total`; `worker` is below `threads()` and unique among running calls.
    pub fn run(&mut self, total: usize, task: &(dyn Fn(usize, usize) + Sync)) {
        if total <= 1 || self.threads.is_empty() {
            (0..total).for_each(|i| task(i, 0));
            return;
        }
        let sh = &*self.shared;
        let lent = Lent(sh);
        // SAFETY: only the lifetime changes. Workers use the reference only while they are counted in `active`, and take it and
        // raise the count under one lock. `lent` outlives every use of `job` and keeps this call from ending before the count is zero.
        let job = unsafe { std::mem::transmute::<&Task<'_>, &'static Task<'static>>(task) };
        let asleep = {
            let mut st = sh.lock();
            sh.next.store(0, Ordering::Relaxed);
            sh.total.store(total, Ordering::Relaxed);
            st.job = Some(job);
            sh.epoch.fetch_add(1, Ordering::Relaxed);
            st.asleep
        };
        if asleep > 0 {
            sh.work.notify_all();
        }
        sh.drain(task, 0);
        drop(lent);
        if sh.panicked.swap(false, Ordering::Relaxed) {
            panic!("a worker task panicked");
        }
    }
}

fn worker(sh: &Shared, id: usize) {
    let mut seen = 0;
    loop {
        linger(|| sh.epoch.load(Ordering::Relaxed) != seen);
        let mut st = sh.lock();
        let job = loop {
            if st.stop {
                return;
            }
            let epoch = sh.epoch.load(Ordering::Relaxed);
            if let Some(job) = st.job.filter(|_| epoch != seen) {
                seen = epoch;
                break job;
            }
            // A job that came and went meanwhile is not waited for.
            seen = epoch;
            st.asleep += 1;
            st = sh.work.wait(st).unwrap_or_else(PoisonError::into_inner);
            st.asleep -= 1;
        };
        st.active += 1;
        sh.busy.store(st.active, Ordering::Relaxed);
        drop(st);
        let active = Active(sh);
        sh.drain(job, id);
        drop(active);
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.lock().stop = true;
        self.shared.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_every_index_once() {
        let mut pool = Pool::new(6).unwrap();
        for n in (0..200).chain([5000]).chain([3; 3000]) {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.run(n, &|i, w| {
                assert!(w < 6);
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        }
    }

    #[test]
    fn survives_a_panicking_task() {
        let mut pool = Pool::new(4).unwrap();
        let r = catch_unwind(AssertUnwindSafe(|| pool.run(64, &|i, _| assert_ne!(i, 40))));
        assert!(r.is_err());
        let n = AtomicUsize::new(0);
        pool.run(64, &|_, _| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.into_inner(), 64);
    }

    struct Nasty;
    impl Drop for Nasty {
        fn drop(&mut self) {
            panic!("a payload that panics when dropped");
        }
    }

    #[test]
    fn a_nasty_panic_neither_ends_the_loan_early_nor_blocks() {
        let (done, wait) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut pool = Pool::new(4).unwrap();
            for who in 0..4 {
                let running = AtomicUsize::new(0);
                let r = catch_unwind(AssertUnwindSafe(|| {
                    pool.run(64, &|_, worker| {
                        running.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(2));
                        running.fetch_sub(1, Ordering::SeqCst);
                        if worker == who {
                            std::panic::panic_any(Nasty);
                        }
                    })
                }));
                assert_eq!(running.load(Ordering::SeqCst), 0);
                assert!(r.is_err_and(|e| e.is::<&str>()));
            }
            let _ = done.send(());
        });
        assert!(wait.recv_timeout(std::time::Duration::from_secs(20)).is_ok());
    }
}
