//! **Where a value's bytes are** (ADR-0055 D2.4): the IR's residence fact is
//! bytes and a working set ([`mapal_ir::ResidencePlan`]); which place holds
//! them is the machine's. A cache holds a working set while it fits its room,
//! else the reader fetches from the place backing the cache.

use super::*;
use mapal_ir::{ObjectId, ResidencePlan};
use mapal_place::PlaceId;

/// Where `o`'s bytes are when its reader runs: `cache` while its working set
/// fits `room`, else the cache's backing place; `None` for a value with no
/// array bytes (it is in the reader's registers).
pub(crate) fn lives_in(
    m: &Machine,
    res: &ResidencePlan,
    o: ObjectId,
    cache: PlaceId,
    room: u64,
) -> Option<PlaceId> {
    if !res.has_bytes(o) {
        return None;
    }
    match res.working_set(o) <= room {
        true => Some(cache),
        false => m.places[cache].backing,
    }
}

/// **Whether a value's reader fetches it from the device cache's backing
/// place** (a GPU's DRAM) against a cache holding `room` bytes: the question
/// every pricing site asks, each passing the capacity it passes today (the
/// nominal L2 size or the measured keep — not unified here: that changes
/// decisions). The machine is the part's memoized translation; a profile with
/// no device cache answers `false`.
pub(crate) fn backing_reads<'a>(
    p: &TargetProfile,
    res: &'a ResidencePlan,
) -> impl Fn(ObjectId, u64) -> bool + 'a {
    let m = p.gpu().and_then(|_| search::machine(p));
    move |o, room| {
        m.as_ref().is_some_and(|m| {
            let backing = m.places[L2].backing;
            backing.is_some() && lives_in(m, res, o, L2, room) == backing
        })
    }
}
