//! `VICTORY_STREAM_STATS=1`: count repeats in the words the translators see.
//!
//! Observation only: `Recording::translated` visits chunks in recording order,
//! including the inline bake path. While that recording still owns the turn,
//! the translator borrows its progress and kept chunks, so equal state
//! arguments can be compared word for word even after a worker hand-off.
//! Neither equality nor a hash hit says that descriptors, memory, or barrier
//! dependencies match. Counts are of recorded calls, even on abandoned lists.
//! Nothing here feeds back into translation. With the switch off only the
//! switch check remains; an A/B gap invalidates an in-progress list hash.

use super::{
    BARRIER, BARRIER_GROUPS, COMPUTE_CONSTANTS, GRAPHICS_CONSTANTS, INDEX_BUFFER, Plain, RESET,
    SCISSORS, TARGETS, VERTEX_BUFFERS, VIEWPORTS, held, is_draw, mix,
};
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

pub(super) fn on() -> bool {
    crate::asked_for!("VICTORY_STREAM_STATS")
}

const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
const WINDOWS: [u64; 3] = [1, 2, 8];
const HISTORY_LIMIT: usize = 16_384; // per stream variant, plus a separate list history
const STATE_KINDS: usize = 14;
const STATE_ROWS: usize = 7;

type Fingerprint = (u64, usize);

#[derive(Clone, Copy, Default)]
struct Count {
    total: u64,
    repeats: u64,
}

/// Where the previous call of an opcode begins, in `kept` or the current chunk.
#[derive(Clone, Copy)]
struct At {
    chunk: usize,
    head: usize,
}

pub(super) struct Progress {
    list: u64,
    words: usize,
    next: usize,
    complete: bool,
    last: [Option<At>; STATE_KINDS],
}

#[derive(Default)]
pub(super) struct Sample {
    chunk: Fingerprint,
    masked: Fingerprint,
    list: Option<Fingerprint>,
    state: [Count; STATE_ROWS],
    draws: [u64; 2],
}

/// One slot per opcode (graphics and compute are distinct), one row per
/// family in the log. Root signature setters are ignored by the thin vtable:
/// the host binds a pipeline's own root in `State::bind`, not from stream words.
fn state_kind(op: u64) -> Option<(usize, usize)> {
    Some(match op {
        n if n == Plain::SET_PIPELINE as u64 => (0, 0),
        n if n == Plain::COMPUTE_CONSTANT as u64 => (1, 1),
        n if n == Plain::GRAPHICS_CONSTANT as u64 => (2, 1),
        COMPUTE_CONSTANTS => (3, 1),
        GRAPHICS_CONSTANTS => (4, 1),
        n if n == Plain::COMPUTE_TABLE as u64 => (5, 2),
        n if n == Plain::GRAPHICS_TABLE as u64 => (6, 2),
        VIEWPORTS => (7, 3),
        SCISSORS => (8, 3),
        INDEX_BUFFER => (9, 4),
        VERTEX_BUFFERS => (10, 4),
        TARGETS => (11, 5),
        BARRIER => (12, 6),
        BARRIER_GROUPS => (13, 6),
        _ => return None,
    })
}

impl Progress {
    fn new(piece: usize) -> Self {
        Self { list: SEED, words: 0, next: piece, complete: piece == 0, last: [None; STATE_KINDS] }
    }

    fn chunk(&mut self, kept: &[Vec<u64>], chunk: &[u64], closed: bool) -> Sample {
        let piece = kept.len();
        if self.next != piece {
            *self = Self::new(piece); // A/B was off for at least one piece.
        }
        self.next += 1;
        self.words += chunk.len();
        let mut sample = Sample::default();
        let (mut raw, mut masked) = (SEED, SEED);
        let mut i = 0;
        while i < chunk.len() {
            let head = chunk[i];
            let (op, len) = (head & 0xffff, (head >> 16) as usize);
            let end = i + 1 + len;
            let args = &chunk[i + 1..end];
            if op == RESET || op == Plain::CLEAR_STATE as u64 {
                self.last = [None; STATE_KINDS];
            } else if let Some((slot, row)) = state_kind(op) {
                // A scalar and an array setter can overwrite the same root
                // constant; do not compare across the other encoding.
                if (1..=4).contains(&slot) {
                    let other = if slot <= 2 { slot + 2 } else { slot - 2 };
                    self.last[other] = None;
                }
                let count = &mut sample.state[row];
                count.total += 1;
                // A global enhanced barrier is encoded as a count only;
                // unlike a packed barrier, its arguments cannot be compared.
                let at = (op != BARRIER_GROUPS || args[0] & (1u64 << 63) != 0)
                    .then_some(At { chunk: piece, head: i });
                let prev = self.last[slot];
                self.last[slot] = at;
                if let (Some(prev), Some(_)) = (prev, at) {
                    let words = if prev.chunk == piece { chunk } else { kept[prev.chunk].as_slice() };
                    count.repeats += u64::from(
                        words.get(prev.head..prev.head + 1 + len) == Some(&chunk[i..end]),
                    );
                }
            } else if is_draw(op) {
                let indirect = op == Plain::EXECUTE_INDIRECT as u64
                    || (op == Plain::DISPATCH_MESH_X as u64 && args[2] != 0);
                sample.draws[usize::from(indirect)] += 1;
            }
            raw = mix(raw, head);
            masked = mix(masked, head);
            self.list = mix(self.list, head);
            let root_view = op == Plain::COMPUTE_VIEW as u64 || op == Plain::GRAPHICS_VIEW as u64;
            for (arg, &word) in args.iter().enumerate() {
                raw = mix(raw, word);
                // These opcodes encode (slot, GPU VA). Preserve nullness.
                // Generic memory writes/waits do not identify fence values.
                let shape = if root_view && arg == 1 { u64::from(word != 0) } else { word };
                masked = mix(masked, shape);
                self.list = mix(self.list, word);
            }
            i = end;
        }
        sample.chunk = (raw, chunk.len());
        sample.masked = (masked, chunk.len());
        sample.list = (closed && self.complete).then_some((self.list, self.words));
        sample
    }
}

pub(super) fn observe(
    progress: &mut Option<Box<Progress>>,
    kept: &[Vec<u64>],
    chunk: &[u64],
    closed: bool,
) -> Sample {
    if closed {
        // Most short lists need no per-recording allocation.
        if let Some(mut p) = progress.take() {
            p.chunk(kept, chunk, true)
        } else {
            Progress::new(kept.len()).chunk(kept, chunk, true)
        }
    } else {
        progress.get_or_insert_with(|| Box::new(Progress::new(kept.len()))).chunk(kept, chunk, false)
    }
}

#[derive(Default)]
struct History(HashMap<Fingerprint, [u64; 2]>);

impl History {
    fn expire(&mut self, now: u64, window: u64) {
        self.0.retain(|_, seen| now.saturating_sub(seen[0]) <= window);
    }

    /// Keep the two latest DISTINCT frames. A second occurrence in `now`
    /// must still see the preceding frame, never the first occurrence in `now`.
    fn age(&mut self, key: Fingerprint, now: u64, missed: &mut u64) -> u64 {
        if let Some(seen) = self.0.get_mut(&key) {
            if seen[0] != now {
                *seen = [now, seen[0]];
            }
            let age = now.saturating_sub(seen[1]);
            if age != 0 {
                return age;
            }
        } else if self.0.len() < HISTORY_LIMIT {
            self.0.insert(key, [now; 2]);
        } else {
            *missed += 1;
        }
        u64::MAX
    }
}

#[derive(Default)]
struct Counts {
    chunks: u64,
    words: u64,
    // [exact / masked][window][chunks / words]
    hits: [[[u64; 2]; 3]; 2],
    lists: Count,
    state: [Count; STATE_ROWS],
    draws: [u64; 2],
    missed: u64,
}

#[derive(Default)]
struct Shared {
    frame: u64,
    reported_frame: u64,
    chunks: [History; 2],
    lists: History,
    counts: Counts,
}

static SHARED: LazyLock<Mutex<Shared>> = LazyLock::new(Mutex::default);

/// Accumulate in the translating thread's `Sample`, then publish on hand-off,
/// once per chunk, outside the recording lock. Stamp inside the history lock
/// so concurrent publishers cannot insert frames out of order. Frame ages
/// use title frame starts; per-frame rates use the usual log's presents.
pub(super) fn flush(sample: Sample) {
    let mut shared = held(&SHARED);
    let Shared { frame, chunks, lists, counts, .. } = &mut *shared;
    let now = crate::frame::current();
    if *frame != now {
        *frame = now;
        for history in chunks.iter_mut() {
            history.expire(now, WINDOWS[2]);
        }
        lists.expire(now, 1);
    }
    let words = sample.chunk.1 as u64;
    counts.chunks += 1;
    counts.words += words;
    for (variant, key) in [sample.chunk, sample.masked].into_iter().enumerate() {
        let age = chunks[variant].age(key, now, &mut counts.missed);
        for (hits, window) in counts.hits[variant].iter_mut().zip(WINDOWS) {
            if age <= window {
                hits[0] += 1;
                hits[1] += words;
            }
        }
    }
    if let Some(key) = sample.list {
        counts.lists.total += 1;
        counts.lists.repeats += u64::from(lists.age(key, now, &mut counts.missed) == 1);
    }
    for (sum, local) in counts.state.iter_mut().zip(sample.state) {
        sum.total += local.total;
        sum.repeats += local.repeats;
    }
    for (sum, local) in counts.draws.iter_mut().zip(sample.draws) {
        *sum += local;
    }
}

pub(super) fn line(frames: f64) {
    let (c, title_frames) = {
        let mut shared = held(&SHARED);
        let now = crate::frame::current();
        let title_frames = now.saturating_sub(std::mem::replace(&mut shared.reported_frame, now));
        (std::mem::take(&mut shared.counts), title_frames)
    };
    if c.chunks == 0 {
        return;
    }
    let rate = |n: u64| n as f64 / frames;
    let percent = |hits: [u64; 2]| {
        [100.0 * hits[0] as f64 / c.chunks as f64, 100.0 * hits[1] as f64 / c.words.max(1) as f64]
    };
    let [[a, b], [d, e], [f, g]] = c.hits[0].map(percent);
    let [[ma, mb], [md, me], [mf, mg]] = c.hits[1].map(percent);
    let pair = |n: Count| [rate(n.repeats), rate(n.total)];
    let [[p, pt], [r, rt], [t, tt], [v, vt], [i, it], [o, ot], [s, st]] = c.state.map(pair);
    let [direct, indirect] = c.draws.map(rate);
    tracing::info!(
        "stream stats per frame (VICTORY_STREAM_STATS): chunks {:.1}, words {:.0}; seen last frame {a:.1}% of chunks / {b:.1}% of words, within 2 frames {d:.1}% / {e:.1}%, within 8 frames {f:.1}% / {g:.1}%; root-view VA masked (1/2/8, chunks / words) {ma:.1}% / {mb:.1}%, {md:.1}% / {me:.1}%, {mf:.1}% / {mg:.1}%; lists repeated {:.1} of {:.1}; redundant state calls {:.0} of {:.0} (pipeline {p:.0}/{pt:.0}, root sig n/a, root consts {r:.0}/{rt:.0}, tables {t:.0}/{tt:.0}, viewport/scissor {v:.0}/{vt:.0}, ib/vb {i:.0}/{it:.0}, rtv {o:.0}/{ot:.0}, barriers {s:.0}/{st:.0}); draws/dispatches direct {direct:.0} indirect {indirect:.0}; history overflow {:.1}, title frame ticks {title_frames}",
        rate(c.chunks),
        rate(c.words),
        rate(c.lists.repeats),
        rate(c.lists.total),
        p + r + t + v + i + o + s,
        pt + rt + tt + vt + it + ot + st,
        rate(c.missed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::CLOSE;

    #[test]
    fn a_chunk_repeated_in_one_frame_still_sees_the_previous_frame() {
        let mut h = History::default();
        let mut missed = 0;
        let key = (42, 10);
        assert_eq!(h.age(key, 0, &mut missed), u64::MAX);
        assert_eq!(h.age(key, 0, &mut missed), u64::MAX);
        assert_eq!(h.age(key, 1, &mut missed), 1);
        assert_eq!(h.age(key, 1, &mut missed), 1);
        assert_eq!(h.age(key, 3, &mut missed), 2);
        h.expire(11, 8);
        assert_eq!(h.age(key, 11, &mut missed), 8);
        h.expire(20, 8);
        assert_eq!(h.age(key, 20, &mut missed), u64::MAX);
        assert_eq!(missed, 0);
    }

    #[test]
    fn the_full_list_and_previous_call_cross_chunk_boundaries() {
        let bind = Plain::SET_PIPELINE as u64 | (1 << 16);
        let kept = [vec![RESET | (1 << 16), 0, bind, 7]];
        let last = [bind, 7, Plain::CLEAR_STATE as u64 | (1 << 16), 0, bind, 7, CLOSE];
        let mut progress = None;
        let first = observe(&mut progress, &[], &kept[0], false);
        assert_eq!(first.state[0].repeats, 0);
        let split = observe(&mut progress, &kept, &last, true);
        assert_eq!((split.state[0].repeats, split.state[0].total), (1, 2));
        let joined = observe(&mut progress, &[], &[kept[0].as_slice(), &last].concat(), true);
        assert_eq!(split.list, joined.list);
        assert!(split.list.is_some());
        let gap = observe(&mut progress, &kept, &last, true);
        assert_eq!(gap.list, None);
        assert_eq!(gap.state[0].repeats, 0);
    }

    #[test]
    fn masking_only_changes_the_root_view_address_fingerprint() {
        let view = Plain::GRAPHICS_VIEW as u64 | (2 << 16);
        let a = observe(&mut None, &[], &[view, 2, 0x1000, CLOSE], true);
        let b = observe(&mut None, &[], &[view, 2, 0x2000, CLOSE], true);
        let null = observe(&mut None, &[], &[view, 2, 0, CLOSE], true);
        assert_ne!(a.chunk, b.chunk);
        assert_ne!(a.list, b.list);
        assert_eq!(a.masked, b.masked);
        assert_ne!(a.masked, null.masked);
    }

    #[test]
    fn indirect_mesh_uses_its_address_argument_and_global_barriers_are_opaque() {
        let mesh_x = Plain::DISPATCH_MESH_X as u64 | (4 << 16);
        let stream = [
            mesh_x, 8, 0, 0, 0,
            mesh_x, 8, 0, 0x1000, 0,
            BARRIER_GROUPS | (1 << 16), 1,
            BARRIER_GROUPS | (1 << 16), 1,
            CLOSE,
        ];
        let sample = observe(&mut None, &[], &stream, true);
        assert_eq!(sample.draws, [1, 1]);
        assert_eq!((sample.state[6].repeats, sample.state[6].total), (0, 2));
    }
}
