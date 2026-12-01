//! What limits the frame rate, in one line: `perf:` every 5 seconds of real
//! rendering and `perf-run:` once at the end, so two runs compare with
//! `grep perf-run a.log b.log` instead of a page of per-second counters
//! (`VICTORY_PERF=0` leaves both out).
//!
//! Why. A gameplay minute of the play log is 1-4 MB: 40-60 lines every second.
//! In the profiles of 2026-12-01 (5600G, RTX 4070 SUPER) the answer to "what
//! limits the frame" was always the same five numbers among them: how busy our
//! submitting thread is of a frame, how busy the card is, how busy the list
//! translators are, what the submitting thread's time is made of, and how
//! uneven the frames are. The counters are read where they are already made
//! once a second (each `*_line` hands its value to [`put`] just before it logs
//! it; they are swapped to zero there, so this cannot read them again).
//!
//! A real second is one with at least 200 draws a frame and at least 5 frames:
//! the title's menus draw 1-14 and run at 90-900 fps, a loading stall runs at
//! 0.5-1.5 fps, the world draws 650 and more (play logs of 2026-12-01).
//!
//! `bound=` names what is saturated: the submitting thread (its busy time over
//! the frame's), the card (its busy share) or the list translators (their
//! processor time over the frame times their threads), whichever is highest
//! and at least 0.85 (`cardmeter.rs` has a card-limited run at 85-98% busy; a
//! resource under it has 15% to spare, so it is not the limit). With none at
//! 0.85 it says `title`: nothing of ours is full, so the title's own threads
//! or the frame pacing set the frame. On the gameplay of 2026-12-01 the
//! submitting thread read 0.94 against the card's 0.55-0.65 and the
//! translators' 0.70.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the lines are made (on unless `VICTORY_PERF=0`).
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_PERF")
}

/// Seconds of real rendering in a `perf:` line.
const WINDOW_SECS: u32 = 5;
/// A second counts as real rendering from this many draws a frame and frames.
const MIN_DRAWS: f64 = 200.0;
const MIN_FRAMES: f64 = 5.0;
/// A resource is the limit from this share of the frame.
const LIMIT: f64 = 0.85;
/// The most frame intervals kept for the run's percentiles (about 4 hours at 25 fps).
const MAX_GAPS: usize = 400_000;

const BOUNDS: [&str; 4] = ["submit", "card", "translate", "title"];

// The cells a `*_line` hands over (ms or % a frame; unset reads as 0).
pub(crate) const BUSY: usize = 0;
pub(crate) const WAIT: usize = 1;
pub(crate) const TR_MS: usize = 2;
pub(crate) const TR_CALLS: usize = 3;
pub(crate) const CARD_BUSY: usize = 4;
const REFRESH: usize = 5;
const PART0: usize = 6;
/// `host::SPLIT` indices of the submitting thread's parts that add up to its
/// preparing time (`submit_split_line`), and their names; the last name is
/// the time after each sending.
const PART_AT: [usize; 11] = [0, 1, 2, 3, 4, 5, 11, 12, 13, 14, 15];
const PART_NAMES: [&str; 12] =
    ["wwatch", "tbytes", "steps", "snap", "cardcopy", "send", "lock", "plan", "fwait", "heaps", "heapend", "after"];
const CELLS: usize = PART0 + PART_NAMES.len();
const UNSET: u64 = u64::MAX;

static CELL: [AtomicU64; CELLS] = [const { AtomicU64::new(UNSET) }; CELLS];
/// Threads that translate lists (`list::thin::start`).
pub(crate) static TRANSLATE_THREADS: AtomicU64 = AtomicU64::new(0);
/// Committed MB, the card's MB in use and its budget (`host::memory_now`).
static MEMORY_MB: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static STATE: Mutex<Option<State>> = Mutex::new(None);

/// This second's value of `cell`, taken by [`second`].
pub(crate) fn put(cell: usize, value: f64) {
    CELL[cell].store(value.to_bits(), Relaxed);
}

fn take(cell: usize) -> f64 {
    match CELL[cell].swap(UNSET, Relaxed) {
        UNSET => 0.0,
        bits => f64::from_bits(bits),
    }
}

/// From `host::submit_split_line`: the submitting thread's ms a frame by part
/// (`ms` is `SPLIT` per frame) and the time after each sending.
pub(crate) fn parts(ms: &[f64; 16], after: f64) {
    for (k, &i) in PART_AT.iter().enumerate() {
        put(PART0 + k, ms[i]);
    }
    put(PART0 + PART_AT.len(), after);
    put(REFRESH, ms[6]);
}

/// From `host::memory_now`: committed MB, the card's MB in use, its budget.
pub(crate) fn memory(committed: u64, used: u64, budget: u64) {
    for (cell, value) in MEMORY_MB.iter().zip([committed, used, budget]) {
        cell.store(value, Relaxed);
    }
}

/// The present intervals (ms) of the second, handed over before
/// `frame_times_line` clears them.
pub(crate) fn intervals(gaps: &[f32]) {
    if !on() {
        return;
    }
    STATE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(State::default).pending.extend_from_slice(gaps);
}

/// Sums over real seconds, each second weighted by its frames.
#[derive(Default, Clone, Copy)]
struct Acc {
    secs: u32,
    frames: f64,
    wall: f64,
    draws: f64,
    busy: f64,
    wait: f64,
    tr_ms: f64,
    tr_calls: f64,
    card: f64,
    refresh: f64,
    parts: [f64; 12],
}

impl Acc {
    fn add(&mut self, frames: f64, wall: f64, draws: f64, c: &[f64; CELLS]) {
        self.secs += 1;
        self.frames += frames;
        self.wall += wall;
        self.draws += draws * frames;
        self.busy += c[BUSY] * frames;
        self.wait += c[WAIT] * frames;
        self.tr_ms += c[TR_MS] * frames;
        self.tr_calls += c[TR_CALLS] * frames;
        self.card += c[CARD_BUSY] * frames;
        self.refresh += c[REFRESH] * frames;
        for (k, part) in self.parts.iter_mut().enumerate() {
            *part += c[PART0 + k] * frames;
        }
    }

    /// A sum, per frame.
    fn per(&self, sum: f64) -> f64 {
        sum / self.frames.max(1.0)
    }

    /// The frame's mean length, ms.
    fn frame_ms(&self) -> f64 {
        (self.wall * 1000.0 / self.frames.max(1.0)).max(1e-6)
    }

    /// How full the submitting thread, the card and the translators are, 0 to 1.
    fn utils(&self) -> [f64; 3] {
        let ms = self.frame_ms();
        let threads = TRANSLATE_THREADS.load(Relaxed).max(1) as f64;
        [self.per(self.busy) / ms, self.per(self.card) / 100.0, self.per(self.tr_ms) / (ms * threads)]
    }

    fn bound(&self) -> &'static str {
        let [submit, card, translate] = self.utils();
        let top = submit.max(card).max(translate);
        if top < LIMIT {
            BOUNDS[3]
        } else if submit >= top {
            BOUNDS[0]
        } else if card >= top {
            BOUNDS[1]
        } else {
            BOUNDS[2]
        }
    }

    /// The three largest parts of the submitting thread's time, ms a frame.
    fn top3(&self) -> String {
        let mut all: Vec<(&str, f64)> = PART_NAMES.iter().copied().zip(self.parts.iter().map(|&p| self.per(p))).collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all.iter().take(3).map(|(name, ms)| format!("{name}:{ms:.1}")).collect::<Vec<_>>().join(",")
    }
}

#[derive(Default)]
struct Pcts {
    p50: f32,
    p95: f32,
    p99: f32,
    max: f32,
    over50: usize,
    over100: usize,
}

/// Percentiles of the intervals (sorted by the call).
fn pcts(gaps: &mut [f32]) -> Pcts {
    if gaps.is_empty() {
        return Pcts::default();
    }
    gaps.sort_unstable_by(f32::total_cmp);
    let at = |q: f32| gaps[((gaps.len() - 1) as f32 * q).round() as usize];
    Pcts {
        p50: at(0.5),
        p95: at(0.95),
        p99: at(0.99),
        max: gaps[gaps.len() - 1],
        over50: gaps.iter().filter(|&&t| t > 50.0).count(),
        over100: gaps.iter().filter(|&&t| t > 100.0).count(),
    }
}

/// The fields both lines share, as `key=value` words. `fps` is the title's
/// presents a second and `shown` what the screen gets with frame generation.
fn render(tag: &str, a: &Acc, p: &Pcts) -> String {
    let ms = a.frame_ms();
    let fps = 1000.0 / ms;
    let times = crate::streamline::shown_per_frame();
    let fg = if times > 1 { format!("{times}x") } else { "off".to_owned() };
    let shown = fps * f64::from(times.max(1));
    let [u_submit, _, u_translate] = a.utils();
    let [committed, used, budget]: [u64; 3] = std::array::from_fn(|i| MEMORY_MB[i].load(Relaxed));
    let (busy, wait, card) = (a.per(a.busy), a.per(a.wait), a.per(a.card));
    let (tr, calls, draws, refresh) = (a.per(a.tr_ms), a.per(a.tr_calls), a.per(a.draws), a.per(a.refresh));
    let (secs, top, bound) = (a.secs, a.top3(), a.bound());
    let (p50, p95, p99, max, over50, over100) = (p.p50, p.p95, p.p99, p.max, p.over50, p.over100);
    let (u_submit, u_translate) = (u_submit * 100.0, u_translate * 100.0);
    format!(
        "{tag} secs={secs} fps={fps:.1} shown={shown:.1} fg={fg} ms={ms:.1} p50={p50:.1} p95={p95:.1} p99={p99:.1} \
         max={max:.0} over50={over50} over100={over100} submit={busy:.1}({u_submit:.0}%) top={top} refresh={refresh:.1} \
         card={card:.0}% tr={tr:.0}ms({u_translate:.0}%) calls={calls:.0} draws={draws:.0} gate={wait:.1} \
         mem={committed}MB card_mem={used}/{budget}MB bound={bound}"
    )
}

#[derive(Default)]
struct State {
    /// The present intervals of the second being closed, and those of the window and the run.
    pending: Vec<f32>,
    window: Acc,
    window_gaps: Vec<f32>,
    run: Acc,
    run_gaps: Vec<f32>,
    /// Seconds that were menus or loading, not counted.
    menu: u32,
    stall: u32,
    /// Real seconds by what bound them.
    bound: [u32; 4],
    mem_max: u64,
    done: bool,
}

impl State {
    fn flush_window(&mut self) {
        if self.window.secs == 0 {
            return;
        }
        let p = pcts(&mut self.window_gaps);
        tracing::info!("{}", render("perf:", &self.window, &p));
        self.window = Acc::default();
        self.window_gaps.clear();
    }
}

/// Once a second from `Meter::frame`, after the counter lines have handed over
/// their cells: `frames` the title presented in `wall_s` seconds, `draws` a frame.
pub(crate) fn second(frames: f64, wall_s: f64, draws: f64) {
    if !on() {
        return;
    }
    let cells: [f64; CELLS] = std::array::from_fn(take);
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.get_or_insert_with(State::default);
    let gaps = std::mem::take(&mut state.pending);
    if frames < 1.0 || wall_s <= 0.0 {
        return;
    }
    if frames / wall_s < MIN_FRAMES {
        state.stall += 1;
        return;
    }
    if draws < MIN_DRAWS {
        state.menu += 1;
        return;
    }
    let mut now = Acc::default();
    now.add(frames, wall_s, draws, &cells);
    let which = BOUNDS.iter().position(|b| *b == now.bound()).unwrap_or(3);
    state.bound[which] += 1;
    state.window.add(frames, wall_s, draws, &cells);
    state.run.add(frames, wall_s, draws, &cells);
    state.window_gaps.extend_from_slice(&gaps);
    let room = MAX_GAPS.saturating_sub(state.run_gaps.len());
    state.run_gaps.extend(gaps.iter().take(room));
    state.mem_max = state.mem_max.max(MEMORY_MB[0].load(Relaxed));
    if state.window.secs >= WINDOW_SECS {
        state.flush_window();
    }
}

/// The end of the run (`pipeline::save_pipeline_cache`, `host::fail`): the
/// window not yet written, then `perf-run:`. Once; it does not wait for a lock.
pub(crate) fn finish() {
    if !on() {
        return;
    }
    let mut guard = match STATE.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return,
    };
    let Some(state) = guard.as_mut() else { return };
    if state.done {
        return;
    }
    state.done = true;
    state.flush_window();
    if state.run.secs == 0 {
        tracing::info!("perf-run: real_s=0 menu_s={} stall_s={} (no second of real rendering)", state.menu, state.stall);
        return;
    }
    let p = pcts(&mut state.run_gaps);
    let [submit, card, translate, title] = state.bound;
    tracing::info!(
        "{} real_s={} menu_s={} stall_s={} bound_s=submit:{submit},card:{card},translate:{translate},title:{title} mem_max={}MB",
        render("perf-run:", &state.run, &p),
        state.run.secs,
        state.menu,
        state.stall,
        state.mem_max
    );
}
