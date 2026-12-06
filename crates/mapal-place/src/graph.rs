//! **The machine as a graph** (ADR-0055 D1): executor *instances* and place
//! *instances*, the reach edges from executors to places, the move edges
//! between places, and the one rule that says what an executor instance
//! reaches. Everything here is read off a [`Machine`]'s ids, instance counts
//! and edges — never a level's or place's name, never an [`ExecKind`]
//! (`ExecKind` labels roles for the ADR-0050 evaluator only).
//!
//! The move edges are deduced from [`Place::backing`] and [`Machine::movers`],
//! never stored beside them; the reach rule ([`Machine::reaches`]) is the one
//! function the checker and every placer use. [`Machine::check`] says whether
//! a machine is a well-formed graph.

use crate::Reach;
use crate::machine::{ExecId, InstanceMap, Machine, Mgmt, PlaceId};

mod check;

pub use check::{GraphError, IdKind, ZeroKind};

/// One executor **instance**: the `index`-th instance of `level` on the whole
/// machine (`index < instances(level)`). Instance `i` of a level is child
/// `i % per_parent` of instance `i / per_parent` of its parent level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExecAt {
    pub level: ExecId,
    pub index: u64,
}

/// One place **instance**. A place has one *owner* instance per instance of
/// its `exec` level: an explicit place one instance per owner (`index` = the
/// owner's index); a cache `cache.instances` per owner
/// (`index = owner · cache.instances + local`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PlaceAt {
    pub place: PlaceId,
    pub index: u64,
}

/// An edge from an executor level to a place: an explicit [`Reach`], or the
/// **owner edge** of a [`Place::direct`] place (`facts: None` — the owning
/// level addresses it with no cost of its own).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReachEdge {
    pub from: ExecId,
    pub to: PlaceId,
    pub facts: Option<Reach>,
}

/// Who moves bytes along a move edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Issuer {
    /// The memory system: a miss fills `backing → place`, an eviction writes
    /// `place → backing`.
    Hardware,
    /// `Machine::movers[i]`.
    Mover(usize),
}

/// A move edge between places: bytes go `from → to` issued by `by`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MoveEdge {
    pub from: PlaceId,
    pub to: PlaceId,
    pub by: Issuer,
}

impl Machine {
    /// Instances of executor level `e` on the whole machine: the product of
    /// `per_parent` from `e` to its root.
    pub fn instances(&self, e: ExecId) -> u64 {
        let mut n = 1u64;
        let mut at = Some(e);
        while let Some(i) = at {
            n = n.saturating_mul(self.exec[i].per_parent.v);
            at = self.exec[i].parent;
        }
        n
    }

    /// `a` is an ancestor-or-self level of `b`.
    pub fn is_above(&self, a: ExecId, b: ExecId) -> bool {
        let mut at = Some(b);
        while let Some(i) = at {
            if i == a {
                return true;
            }
            at = self.exec[i].parent;
        }
        false
    }

    /// The ancestor instance of `x` at level `to` (`x` itself for its own
    /// level); none when `to` is not an ancestor-or-self level of `x`'s.
    pub fn up(&self, x: ExecAt, to: ExecId) -> Option<ExecAt> {
        if !self.is_above(to, x.level) {
            return None;
        }
        let mut at = x;
        while at.level != to {
            let pp = self.exec[at.level].per_parent.v.max(1);
            at = ExecAt {
                level: self.exec[at.level].parent?,
                index: at.index / pp,
            };
        }
        Some(at)
    }

    /// The two instances are on one root path: one is the other's
    /// ancestor-or-self.
    pub fn covers(&self, a: ExecAt, b: ExecAt) -> bool {
        self.up(b, a.level) == Some(a) || self.up(a, b.level) == Some(b)
    }

    /// Instances of a cache per owner (1 for an explicit place).
    fn per_owner(&self, p: PlaceId) -> u64 {
        match &self.places[p].mgmt {
            Mgmt::Explicit => 1,
            Mgmt::Cache(c) => c.instances.v,
        }
    }

    /// Instances of place `p`: its owners times a cache's instances.
    pub fn place_instances(&self, p: PlaceId) -> u64 {
        self.instances(self.places[p].exec)
            .saturating_mul(self.per_owner(p))
    }

    /// The owner instance of a place instance.
    pub fn owner(&self, q: PlaceAt) -> ExecAt {
        ExecAt {
            level: self.places[q.place].exec,
            index: q.index / self.per_owner(q.place).max(1),
        }
    }

    /// Bytes one instance of `p` holds: an explicit place its capacity; a
    /// cache its measured cyclic keep divided by its instances (the keep,
    /// never the nominal size).
    pub fn room(&self, p: PlaceId) -> u64 {
        match &self.places[p].mgmt {
            Mgmt::Explicit => self.places[p].capacity.v,
            Mgmt::Cache(c) => c.keep.cyclic.v / c.instances.v.max(1),
        }
    }

    /// The reach edges into `p`: its explicit ones and, for a `direct` place,
    /// the owner edge from its `exec` level.
    pub fn reach_edges(&self, p: PlaceId) -> Vec<ReachEdge> {
        let pl = &self.places[p];
        let mut out: Vec<ReachEdge> = pl
            .reach
            .iter()
            .map(|r| ReachEdge {
                from: r.from,
                to: p,
                facts: Some(*r),
            })
            .collect();
        if pl.direct {
            out.push(ReachEdge {
                from: pl.exec,
                to: p,
                facts: None,
            });
        }
        out
    }

    /// The local cache instances (within owner `owner`) some dispatch unit
    /// under both `x` and the owner maps to, as an inclusive range, for an
    /// `Executor { per }` cache. `None`: no unit, or no unit in common — and
    /// none for an `x` on another branch than the units (no unit is at,
    /// above or under it).
    fn local_range(&self, x: ExecAt, p: PlaceId, owner: ExecAt, per: u64) -> Option<(u64, u64)> {
        let unit = self.dispatch.unit;
        let pl = &self.places[p];
        if !self.is_above(pl.exec, unit) || per == 0 {
            return None;
        }
        let n = self.count(unit, pl.exec);
        let first = owner.index.checked_mul(n)?;
        let (lo, hi) = if self.is_above(unit, x.level) {
            let u = self.up(x, unit)?.index;
            (u, u + 1)
        } else if self.is_above(x.level, unit) {
            let m = self.count(unit, x.level);
            (x.index.checked_mul(m)?, (x.index + 1).checked_mul(m)?)
        } else {
            return None;
        };
        let (lo, hi) = (lo.max(first), hi.min(first + n));
        (lo < hi).then(|| ((lo - first) / per, (hi - 1 - first) / per))
    }

    /// **The instance rule.** `x` reaches the place instance `q` when some
    /// reach edge of `q`'s place leaves a level on one root path with
    /// `x.level` and the instances agree: an explicit place
    /// `covers(x, owner(q))`; a cache the same, and `q`'s local index is one
    /// its instance map gives `x` (`One`: 0; `Address`: any; `Executor`
    /// `{ per }`: `u / per` for a dispatch unit `u` at, above or under `x`,
    /// counted within the owner).
    pub fn reaches(&self, x: ExecAt, q: PlaceAt) -> bool {
        let p = q.place;
        let on_path = self
            .reach_edges(p)
            .iter()
            .any(|e| self.is_above(e.from, x.level) || self.is_above(x.level, e.from));
        let o = self.owner(q);
        if !on_path || !self.covers(x, o) {
            return false;
        }
        let Mgmt::Cache(c) = &self.places[p].mgmt else {
            return true;
        };
        let local = q.index % c.instances.v.max(1);
        match c.map {
            InstanceMap::One => local == 0,
            InstanceMap::Address { .. } => true,
            InstanceMap::Executor { per } => self
                .local_range(x, p, o, per)
                .is_some_and(|(a, b)| (a..=b).contains(&local)),
        }
    }

    /// The one instance of place `p` that `x` uses, when `p`'s owner level is
    /// `x`'s or above it and the instance map gives one (`Address`: the
    /// first); none otherwise, and none when `x` does not reach it.
    pub fn near(&self, x: ExecAt, p: PlaceId) -> Option<PlaceAt> {
        let o = self.up(x, self.places[p].exec)?;
        let c = self.per_owner(p);
        let local = match &self.places[p].mgmt {
            Mgmt::Explicit => 0,
            Mgmt::Cache(cache) => match cache.map {
                InstanceMap::One | InstanceMap::Address { .. } => 0,
                InstanceMap::Executor { per } => {
                    if !self.is_above(self.dispatch.unit, x.level) {
                        return None;
                    }
                    self.local_range(x, p, o, per)?.0
                }
            },
        };
        let q = PlaceAt {
            place: p,
            index: o.index.checked_mul(c)?.checked_add(local)?,
        };
        (local < c && self.reaches(x, q)).then_some(q)
    }

    /// **The move edges**, deduced: each `backing` gives `backing → place`
    /// (a miss fills) and `place → backing` (an eviction writes), both by the
    /// hardware; each mover gives `from → to` by itself.
    pub fn moves(&self) -> Vec<MoveEdge> {
        let mut out = Vec::new();
        for (p, pl) in self.places.iter().enumerate() {
            if let Some(b) = pl.backing {
                for (from, to) in [(b, p), (p, b)] {
                    out.push(MoveEdge {
                        from,
                        to,
                        by: Issuer::Hardware,
                    });
                }
            }
        }
        for (i, m) in self.movers.iter().enumerate() {
            out.push(MoveEdge {
                from: m.from,
                to: m.to,
                by: Issuer::Mover(i),
            });
        }
        out
    }

    /// The edge `e` connects instance `a` to instance `b`: hardware — the
    /// owners are on one root path; a mover — some instance of its issuer
    /// level covers both owners (candidates: each owner's ancestor at the
    /// issuer level and its first descendant there).
    pub fn joins(&self, e: MoveEdge, a: PlaceAt, b: PlaceAt) -> bool {
        if a.place != e.from || b.place != e.to {
            return false;
        }
        let (oa, ob) = (self.owner(a), self.owner(b));
        let Issuer::Mover(i) = e.by else {
            return self.covers(oa, ob);
        };
        let issuer = self.movers[i].issuer;
        [oa, ob].into_iter().any(|o| {
            let up = self.up(o, issuer);
            let down = self.is_above(o.level, issuer).then(|| ExecAt {
                level: issuer,
                index: o.index.saturating_mul(self.count(issuer, o.level)),
            });
            [up, down]
                .into_iter()
                .flatten()
                .any(|c| self.covers(c, oa) && self.covers(c, ob))
        })
    }

    /// A shortest sequence of move edges from `from` to `to` (empty for the
    /// same place); none when there is none.
    pub fn path(&self, from: PlaceId, to: PlaceId) -> Option<Vec<MoveEdge>> {
        if from == to {
            return Some(Vec::new());
        }
        let edges = self.moves();
        let mut via: Vec<Option<usize>> = vec![None; self.places.len()];
        let mut seen = vec![false; self.places.len()];
        seen[from] = true;
        let mut queue = std::collections::VecDeque::from([from]);
        while let Some(p) = queue.pop_front() {
            for (i, e) in edges.iter().enumerate().filter(|(_, e)| e.from == p) {
                if !seen[e.to] {
                    seen[e.to] = true;
                    via[e.to] = Some(i);
                    if e.to == to {
                        let mut out = Vec::new();
                        let mut at = to;
                        while let Some(k) = via[at] {
                            out.push(edges[k]);
                            at = edges[k].from;
                        }
                        out.reverse();
                        return Some(out);
                    }
                    queue.push_back(e.to);
                }
            }
        }
        None
    }
}
