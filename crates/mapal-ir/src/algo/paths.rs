//! `path_plan`: independent parallel paths, tasks and host checkpoints.

use super::path_dag::{Draft, members};
use super::path_spine::Spine;
use super::*;

impl CategoryIr {
    /// The per-function parallel path query. Tasks are emitted in first topo
    /// occurrence order, so their vector indices are deterministic task ids.
    /// Token-bearing morphisms and every morphism in an effectful loop region
    /// remain on the host spine; Print/TimeMs morphisms still contribute
    /// checkpoints.
    /// Trap capability follows Call/Map/Fold function closures and is attributed
    /// to each reference site's topo position. A task containing a pure Call to
    /// a trap-capable named function is pinned; Map/Fold sites never pin.
    /// Checkpoint trap guards use the last earlier site as their watermark
    /// threshold; consumed-value producers require completion.
    pub fn path_plan(&self, f: FuncId) -> PathPlan {
        self.fact(f, |s| &s.path_plan, || self.path_plan_compute(f))
    }

    pub(super) fn path_plan_compute(&self, f: FuncId) -> PathPlan {
        let topo = self.topo_order(f);
        let bounds = self.bounds_proof(f);
        let trap_capable = self.fn_trap_capabilities();
        let Spine {
            loop_members,
            host_loop_member,
            loop_of,
            gated,
            host_cone,
            host_read_bulk,
            host_site,
            site_work,
        } = self.path_spine(f, &topo);
        let loops = self.loop_structure(f);
        let is_token = |m: MorphismId| self.path_is_token(m);
        // ADR-0053 P1: an acting arm's clock and read run on the spine, in
        // the branch — never a launch task (`path_spine`).
        let is_clock = |m: MorphismId| {
            matches!(self.morphisms[m].op, Operation::TimeMs) && !host_site.contains_key(m)
        };
        let is_read = |m: MorphismId| {
            (matches!(self.morphisms[m].op, Operation::Read)
                || self.read_of(self.morphisms[m].target).is_some())
                && !host_site.contains_key(m)
        };

        // plan-s33b: a clock read is a DAG node, not a spine instruction. It is
        // token-bearing, so it would be host by `is_token` — but then the only
        // ordering it has is `before` (the source-order fence below), and the
        // tasks written AFTER it are free to start the moment their data is
        // ready, which is before the host reaches the read. Making it a task
        // gives it `after` too, as ordinary dependency edges (§3: one mechanism,
        // not two). A clock inside an effectful loop region stays host —
        // `host_loop_member` still claims it — and keeps its checkpoint.
        let is_host = |m: MorphismId| {
            (is_token(m) && !is_clock(m) && !is_read(m))
                || host_loop_member.contains_key(m)
                || host_cone.contains_key(m)
                || host_site.contains_key(m)
        };
        // plan-s40: an arm-owned loop (its LoopEnter handle is gated) must not
        // mint its own launch-dispatched Seq task — like a gated bulk op, its
        // whole region folds into the Phi's sequential component, and the Phi
        // drives it only when the condition picks that arm.
        let gated_loop: Vec<bool> = loop_members
            .iter()
            .map(|members| {
                members.iter().any(|&m| {
                    matches!(self.morphisms[m].op, Operation::LoopEnter) && gated.contains_key(m)
                })
            })
            .collect();
        let in_gated_loop = |m: MorphismId| loop_of.get(m).is_some_and(|&id| gated_loop[id]);
        let is_scalar = |m: MorphismId| {
            !is_host(m)
                && !is_clock(m)
                && !is_read(m)
                // A gated loop's whole region is scalar — bulk ops inside it
                // run sequentially under the driver, under the gate.
                && (in_gated_loop(m)
                    || (!loop_of.contains_key(m)
                        && (gated.contains_key(m)
                            || !matches!(
                                self.morphisms[m].op,
                                Operation::Map { .. }
                                    | Operation::Fold { .. }
                                    | Operation::Zip
                                    | Operation::Enumerate
                                    | Operation::Iota
                                    | Operation::Fill
                            ))))
        };

        let mut drafts: Vec<Draft> = Vec::new();
        let mut task_of: SecondaryMap<MorphismId, TaskId> = SecondaryMap::new();
        let mut scalar_seen: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
        let mut loop_seen = vec![false; loops.len()];

        // First topo occurrence fixes task order. Scalar components are
        // undirected components of the scalar-only object/morphism subgraph.
        for &m in &topo {
            if is_host(m) || task_of.contains_key(m) {
                continue;
            }

            let (kind, weight, scalar) =
                if let Some(loop_id) = loop_of.get(m).copied().filter(|&id| !gated_loop[id]) {
                    if loop_seen[loop_id] {
                        continue;
                    }
                    loop_seen[loop_id] = true;
                    let morphisms: Vec<_> = topo
                        .iter()
                        .copied()
                        .filter(|&candidate| loop_of.get(candidate).copied() == Some(loop_id))
                        .collect();
                    (TaskKind::Seq { morphisms }, 1, false)
                } else {
                    match self.morphisms[m].op {
                        // plan-s39: a gated bulk op falls through to the scalar
                        // component (`_` arm) — it joins its Phi's Seq task, since
                        // a Split site is dispatched at launch, before the guard
                        // condition's value exists.
                        Operation::Map { .. }
                        | Operation::Zip
                        | Operation::Enumerate
                        | Operation::Iota
                        | Operation::Fill
                            if !gated.contains_key(m) && loop_of.get(m).is_none() =>
                        {
                            let n = self.bulk_element_count(m);
                            (
                                TaskKind::Split { site: m, n },
                                n.min(u32::MAX as u64) as u32,
                                false,
                            )
                        }
                        Operation::Fold { .. }
                            if !gated.contains_key(m) && loop_of.get(m).is_none() =>
                        {
                            let n = self.bulk_element_count(m);
                            (
                                TaskKind::Seq { morphisms: vec![m] },
                                n.min(u32::MAX as u64) as u32,
                                false,
                            )
                        }
                        // plan-s33b: the read alone, never grouped with the scalar
                        // arithmetic around it — the whole point is that its edges
                        // fence work, and a shared task would drag that work inside.
                        Operation::TimeMs => (TaskKind::Seq { morphisms: vec![m] }, 1, false),
                        // ADR-0045 D8: the read and its array's `Proj`, alone.
                        Operation::Read => {
                            let mut morphisms = vec![m];
                            morphisms.extend(
                                self.out_edges(self.morphisms[m].target)
                                    .iter()
                                    .filter(|&&p| self.read_of(self.morphisms[p].target).is_some()),
                            );
                            (TaskKind::Seq { morphisms }, 1, false)
                        }
                        _ => {
                            if scalar_seen.contains_key(m) {
                                continue;
                            }
                            let mut component: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
                            let mut stack = vec![m];
                            scalar_seen.insert(m, ());
                            while let Some(current) = stack.pop() {
                                component.insert(current, ());
                                let morph = &self.morphisms[current];
                                // plan-s49: adjacency is DATAFLOW plus CO-WRITING, and
                                // deliberately NOT "shares an object in any role".
                                //   in_edges(source)  — who produced my input   (chain)
                                //   out_edges(target) — who reads my output     (chain)
                                //   in_edges(target)  — who else writes my output:
                                //                       product slot writers ARE one
                                //                       producer and must share a task
                                // What is dropped is `out_edges(source)`: two morphisms
                                // that merely READ one object are siblings, not a chain.
                                // Merging siblings merges work with no order between it,
                                // and once one sibling's cone consumes a bulk output the
                                // other sibling feeds, that single task is both before
                                // and after the bulk task — a CYCLE (two chained
                                // matmuls sharing one `k` range: every multi-layer net
                                // emitted single-threaded). The same cycle still forms
                                // through a common PRODUCER (`out_edges(target)`): an
                                // input field's `Proj` read by a fold's captures and by
                                // a later map's, whose other slot is the fold's result.
                                // `path_dag` cuts such a component by stage.
                                for &neighbor in self
                                    .in_edges(morph.source)
                                    .iter()
                                    .chain(self.in_edges(morph.target))
                                    .chain(self.out_edges(morph.target))
                                {
                                    if is_scalar(neighbor) && !scalar_seen.contains_key(neighbor) {
                                        scalar_seen.insert(neighbor, ());
                                        stack.push(neighbor);
                                    }
                                }
                            }
                            let morphisms = topo
                                .iter()
                                .copied()
                                .filter(|candidate| component.contains_key(*candidate))
                                .collect();
                            (TaskKind::Seq { morphisms }, 1, true)
                        }
                    }
                };

            for &member in members(&kind) {
                task_of.insert(member, drafts.len());
            }
            drafts.push(Draft {
                kind,
                weight,
                scalar,
            });
        }

        let mut topo_pos: SecondaryMap<MorphismId, u32> = SecondaryMap::new();
        for (i, &m) in topo.iter().enumerate() {
            topo_pos.insert(m, i.min(u32::MAX as usize) as u32);
        }
        // clock-order: where each morphism runs. A gated arm's own work runs
        // when the outermost gated `Phi` whose arm owns it (through nested
        // arms) fires it — the interpreter, the sequential walk and the
        // arm's task all run it there (`PathPlan::fired_at`) — so its clock
        // order (`path_dag`'s edges and cuts), its traps (no checkpoint
        // before that `Phi` waits for them: the oracle has run none of them)
        // and a pinned task's run are keyed there; any other morphism runs
        // at its topo position. ADR-0053 P2 (step-2 review): the members of
        // a loop an arm owns run there too — the `Phi` drives the loop from
        // its handle — so `site_work` (own lists, nested gated sites' work,
        // owned loops' members) is what each outermost gated `Phi` fires.
        let inner: SecondaryMap<MorphismId, ()> = site_work
            .iter()
            .flat_map(|(phi, work)| work.iter().filter(move |&&m| m != phi))
            .filter(|&&m| site_work.contains_key(m))
            .map(|&m| (m, ()))
            .collect();
        let mut fired_at: SecondaryMap<MorphismId, u32> = SecondaryMap::new();
        for (phi, work) in site_work.iter() {
            if inner.contains_key(phi) {
                continue;
            }
            for &m in work {
                fired_at.insert(m, topo_pos[phi]);
            }
        }
        let mut run_pos = topo_pos.clone();
        for (m, &at) in fired_at.iter() {
            run_pos.insert(m, at);
        }
        // The dependency relation (dataflow + clock fences) and its repair
        // where the grouping above closed a cycle or put a component across a
        // clock read (`path_dag`): what a split keeps whole — a gated guard's
        // arm work with its `Phi`, a gated loop.
        let mut together: Vec<Vec<MorphismId>> = self
            .guard_plan(f)
            .into_iter()
            .filter(GuardSite::gated)
            .map(|site| {
                std::iter::once(site.phi)
                    .chain(site.on_true.own.iter().copied())
                    .chain(site.on_false.own.iter().copied())
                    .collect()
            })
            .collect();
        together.extend(
            loop_members
                .iter()
                .zip(&gated_loop)
                .filter(|&(_, &gated)| gated)
                .map(|(members, _)| members.clone()),
        );
        // clock-order: the host loops that read the clock, at their
        // `LoopEnter` (the host runs the whole loop there), and the calls on
        // the host spine outside every loop that read it (a helper kept as a
        // call: the host runs it whole there) — `reads_clock`. Work written
        // after one is held until the host has run it (`Task::release`,
        // below), and `path_dag` cuts a scalar component across one like a
        // clock task's. A gated loop is none: its `Phi` drives it only when
        // its arm is taken, so its release would not come otherwise (no such
        // loop lowers today — a guard arm holds no effect; nor a call).
        let mut fences: Vec<u32> = loop_members
            .iter()
            .zip(&gated_loop)
            .filter(|&(_, &gated)| !gated)
            .map(|(ms, _)| ms)
            .filter(|ms| {
                ms.iter()
                    .any(|&m| self.reads_clock(m) && host_loop_member.contains_key(m))
            })
            .filter_map(|ms| {
                ms.iter()
                    .filter(|&&m| self.morphisms[m].op == Operation::LoopEnter)
                    .map(|&m| topo_pos[m])
                    .min()
            })
            .collect();
        fences.extend(
            topo.iter()
                .copied()
                .filter(|&m| {
                    matches!(self.morphisms[m].op, Operation::Call(_))
                        && self.reads_clock(m)
                        && is_host(m)
                        && !host_loop_member.contains_key(m)
                        && !gated.contains_key(m)
                })
                .map(|m| topo_pos[m]),
        );
        fences.sort_unstable();
        let (drafts, deps, repair) =
            self.path_dag(&topo, &topo_pos, &run_pos, drafts, &together, &fences);
        let weights: Vec<u32> = drafts.iter().map(|d| d.weight).collect();
        let mut task_of: SecondaryMap<MorphismId, TaskId> = SecondaryMap::new();
        let mut tasks: Vec<Task> = Vec::with_capacity(drafts.len());
        for (task_id, (draft, deps)) in drafts.into_iter().zip(deps).enumerate() {
            for &member in members(&draft.kind) {
                task_of.insert(member, task_id);
            }
            tasks.push(Task {
                kind: draft.kind,
                deps,
                rank: 0,
                trap_min: None,
                pinned: false,
                fence: None,
                release: None,
            });
        }
        let mut trap_sites = vec![Vec::new(); tasks.len()];
        // The last SOURCE and topo positions each task occupies: a clock read
        // left on the host spine (inside an effectful loop) waits at its
        // checkpoint for every task written entirely before it that the walk
        // also puts before it. A clock read that is a task fences by
        // dependency edges instead (`path_deps`: by topo position, which
        // `topo_order` already orders by source position where dataflow
        // allows).
        // Source positions are `text_pos` (clock-order: an inlined member at
        // its call site).
        let task_last: Vec<(Vec<u32>, u32)> = tasks
            .iter()
            .map(|task| {
                let ms = members(&task.kind);
                let loc = ms.iter().map(|&m| self.text_pos(m)).max();
                let at = ms.iter().map(|&m| topo_pos[m]).max();
                (loc.unwrap_or_default(), at.unwrap_or(0))
            })
            .collect();

        // A task produces every target written by one of its morphisms. Product
        // slot writers are in the same scalar component (and one stage piece),
        // hence the same task.
        let mut producer: SecondaryMap<ObjectId, TaskId> = SecondaryMap::new();
        for (task_id, task) in tasks.iter().enumerate() {
            for &member in members(&task.kind) {
                let target = self.morphisms[member].target;
                let old = producer.insert(target, task_id);
                debug_assert!(old.is_none_or(|id| id == task_id));
            }
        }

        // Dependencies are `path_dag`'s (dataflow + clock fences); here each
        // task's trap sites and whether the host spine runs it.
        for (task_id, task) in tasks.iter_mut().enumerate() {
            for &member in members(&task.kind) {
                let morph = &self.morphisms[member];
                if self.path_trap_capable(member, &bounds, &trap_capable) {
                    let pos = run_pos[member];
                    task.trap_min = Some(task.trap_min.map_or(pos, |old| old.min(pos)));
                    trap_sites[task_id].push(pos);
                }
                if let Operation::Call(g) = morph.op
                    && !is_token(member)
                    && trap_capable.get(g).copied().unwrap_or(true)
                {
                    task.pinned = true;
                }
                // The read runs on the host spine at its own topo position, the
                // same as a trap-capable call: a worker running it would put the
                // clock wherever the pool happened to be, which is the ordering
                // this task exists to remove. A bulk op reading a host value
                // runs there too (the host-value cone above).
                if matches!(morph.op, Operation::TimeMs) || host_read_bulk.contains_key(member) {
                    task.pinned = true;
                }
            }
        }

        // Critical-path weight to a sink. A scalar component may first appear
        // before all of its product slots are produced, so derive a task-level
        // topo order rather than assuming task ids are already topological.
        let mut dependents = vec![Vec::new(); tasks.len()];
        let mut remaining: Vec<usize> = tasks.iter().map(|task| task.deps.len()).collect();
        for (task_id, task) in tasks.iter().enumerate() {
            for &dep in &task.deps {
                dependents[dep].push(task_id);
            }
        }
        let mut task_topo: Vec<TaskId> = remaining
            .iter()
            .enumerate()
            .filter_map(|(id, &deps)| (deps == 0).then_some(id))
            .collect();
        let mut cursor = 0;
        while cursor < task_topo.len() {
            let task_id = task_topo[cursor];
            cursor += 1;
            for &dependent in &dependents[task_id] {
                remaining[dependent] -= 1;
                if remaining[dependent] == 0 {
                    task_topo.push(dependent);
                }
            }
        }
        // Every build, not only debug ones: a task left off this order would
        // be silently unranked (`path_dag` makes the graph acyclic).
        assert_eq!(
            task_topo.len(),
            tasks.len(),
            "path_plan: a dependency cycle survived path_dag"
        );
        for &task_id in task_topo.iter().rev() {
            let tail = dependents[task_id]
                .iter()
                .map(|&dependent| tasks[dependent].rank)
                .max()
                .unwrap_or(0);
            tasks[task_id].rank = weights[task_id].saturating_add(tail);
        }
        let is_checkpoint = |m: MorphismId| {
            let op = self.morphisms[m].op;
            matches!(op, Operation::Print { .. })
                || matches!(op, Operation::TimeMs | Operation::Read) && !task_of.contains_key(m)
                || matches!(op, Operation::Call(_)) && is_token(m)
        };
        // The progress a checkpoint at topo `point` waits for.
        let checkpoint_wait = |m: MorphismId, point: u32| -> Vec<WaitEntry> {
            let morph = &self.morphisms[m];
            let mut wait: Vec<WaitEntry> = trap_sites
                .iter()
                .enumerate()
                .filter_map(|(task, sites)| {
                    sites
                        .iter()
                        .copied()
                        .filter(|&site| site < point)
                        .max()
                        .map(|threshold| WaitEntry {
                            task,
                            threshold: Some(threshold),
                        })
                })
                .collect();

            // Token products are host-built, so walk through their unassigned
            // structural edges until reaching each consumed value's producer
            // task. That producer's own deps have already completed.
            let mut seen: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
            let mut stack = vec![morph.source];
            while let Some(o) = stack.pop() {
                if seen.contains_key(o) {
                    continue;
                }
                seen.insert(o, ());
                if let Some(task_id) = producer.get(o).copied() {
                    if let Some(entry) = wait.iter_mut().find(|entry| entry.task == task_id) {
                        entry.threshold = None;
                    } else {
                        wait.push(WaitEntry {
                            task: task_id,
                            threshold: None,
                        });
                    }
                    continue;
                }
                for &incoming in self.in_edges(o) {
                    stack.push(self.morphisms[incoming].source);
                }
            }
            // plan-time-builtin composition rule 1: a clock read must not be
            // reordered across the work it brackets. Under the parallel
            // orchestrator that reordering is the default — a `TimeMs` on the
            // host spine consumes only the token, so it has NO value producer
            // to wait for and would read the clock while the tasks it is meant
            // to measure are still in flight. So `TimeMs` FENCES: every task
            // written entirely BEFORE it in the source must have completed.
            // Source order is the right key precisely because the dataflow
            // graph gives none — pure work is unordered against a clock read,
            // so topo order legally puts all of it on either side. `t1 - t0`
            // therefore measures the work written between the two reads, which
            // is what a bracket means in any normal language, and what lets one
            // opened after the data generation exclude it (the S28 finding).
            // path-dag: and placed before it by the walk. Before clock-order
            // an inlined callee's morphisms kept the callee's positions (above
            // `main`), so its work on a value the host makes after the read —
            // a pinned map of the loop's exit — was "written before" it; the
            // host would wait, inside the loop, for a task it runs only after
            // the loop. Positions are `text_pos` now; the walk's order stays
            // the guard. clock-order: a call of a helper that reads the clock
            // (`reads_clock`) fences the same way — the helper's reads run
            // inside it.
            if self.reads_clock(m) {
                let read_at = self.text_pos(m);
                for (task, (last, last_at)) in task_last.iter().enumerate() {
                    if *last >= read_at || *last_at >= point {
                        continue;
                    }
                    match wait.iter_mut().find(|entry| entry.task == task) {
                        Some(entry) => entry.threshold = None,
                        None => wait.push(WaitEntry {
                            task,
                            threshold: None,
                        }),
                    }
                }
            }
            wait.sort_unstable_by_key(|entry| entry.task);
            wait
        };
        // Where each task starts — its first working member's run position
        // (`run_pos`: a gated arm's work at its `Phi`; a literal write does
        // no work, `working_span`) — and where the host spine runs a pinned
        // one (`mapal_par_run_pinned`, `PathPlan::run_at`).
        let first: Vec<u32> = tasks
            .iter()
            .map(|task| self.working_span(members(&task.kind), &run_pos).0)
            .collect();
        let run_at: Vec<Option<u32>> = tasks
            .iter()
            .zip(&first)
            .map(|(task, &at)| task.pinned.then_some(at))
            .collect();
        let mut member_loop: SecondaryMap<MorphismId, usize> = SecondaryMap::new();
        for (id, members) in loop_members.iter().enumerate() {
            for &m in members {
                member_loop.entry(m).expect("live key").or_insert(id);
            }
        }
        // Where the host is when it waits at a topo position: inside a host
        // loop, at the loop's entry — the emitter hoists a checkpoint among its
        // members there (every loop holding it: the outermost's entry).
        let mut loop_start: SecondaryMap<MorphismId, u32> = SecondaryMap::new();
        for members in &loop_members {
            let Some(start) = members.iter().map(|&m| topo_pos[m]).min() else {
                continue;
            };
            for &m in members {
                let at = loop_start.entry(m).expect("live key").or_insert(start);
                *at = (*at).min(start);
            }
        }
        let host_at = |point: u32| -> u32 {
            loop_start
                .get(topo[point as usize])
                .copied()
                .unwrap_or(point)
        };
        // The checkpoints, given each task's release (`Task::release`): a
        // wait goes after the release of a held task it needs
        // (`pinned_floor`). Run twice: without holds, for where the host
        // waits for each task (the fences below), then with them.
        let plan_checkpoints = |release: &[Option<u32>]| -> Vec<Checkpoint> {
            let mut checkpoints = Vec::new();
            // The tasks an ungated earlier checkpoint already waited to complete:
            // a later host read of their objects needs no wait of its own.
            let mut waited: Vec<bool> = vec![false; tasks.len()];

            // The latest pinned run a wait needs behind it: a wait on a task that
            // is — or depends on — a pinned task the host runs later never returns
            // (the host is the one waiting).
            let pinned_floor = |wait: &[WaitEntry]| -> u32 {
                let mut seen = vec![false; tasks.len()];
                let mut stack: Vec<TaskId> = wait.iter().map(|entry| entry.task).collect();
                let mut floor = 0;
                while let Some(t) = stack.pop() {
                    if std::mem::replace(&mut seen[t], true) {
                        continue;
                    }
                    if let Some(at) = run_at[t] {
                        floor = floor.max(at);
                    }
                    // A held task starts once the host is past its loop.
                    if let Some(at) = release[t] {
                        floor = floor.max(at + 1);
                    }
                    stack.extend(tasks[t].deps.iter().copied());
                }
                floor
            };
            // Where each checkpoint's wait goes (`Checkpoint::at`) and the
            // host-built edges it already precedes. Its value is assembled through
            // `Pair` / `Proj` edges; the wait goes before the earliest of them that
            // reads a task's object — not a token alone (it reads no bytes), and
            // none before a pinned run the wait needs (`pinned_floor`). Covered:
            // the walked edges at or after the wait, except — for a checkpoint
            // inside a loop, whose wait is hoisted to the loop's entry — the edges
            // outside that loop, which run before the entry. An edge left
            // uncovered takes its own host-read wait below.
            let mut covered: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
            let mut planned: SecondaryMap<MorphismId, (u32, Vec<WaitEntry>)> = SecondaryMap::new();
            for &m in &topo {
                if !is_checkpoint(m) {
                    continue;
                }
                let point = topo_pos[m];
                // ADR-0053 P2: a gated checkpoint waits as if it stood at the
                // outermost gated `Phi` that fires it (`run_pos`): the oracle
                // runs every task's trap written before that `Phi` first.
                let wait = checkpoint_wait(m, run_pos[m]);
                let floor = pinned_floor(&wait);
                let home = member_loop.get(m).copied();
                let mut at = point;
                let mut walked: Vec<MorphismId> = Vec::new();
                let mut seen: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
                let mut stack = vec![self.morphisms[m].source];
                while let Some(o) = stack.pop() {
                    if seen.insert(o, ()).is_some() || producer.contains_key(o) {
                        continue;
                    }
                    for &incoming in self.in_edges(o) {
                        let edge = &self.morphisms[incoming];
                        if !matches!(edge.op, Operation::Pair { .. } | Operation::Proj { .. }) {
                            continue;
                        }
                        if producer.contains_key(edge.source)
                            && self.objects[edge.target].ty != Ty::IoToken
                            && topo_pos[incoming] >= floor
                        {
                            at = at.min(topo_pos[incoming]);
                        }
                        walked.push(incoming);
                        stack.push(edge.source);
                    }
                }
                for edge in walked {
                    if topo_pos[edge] >= at
                        && (home.is_none() || member_loop.get(edge).copied() == home)
                    {
                        covered.insert(edge, ());
                    }
                }
                planned.insert(m, (at, wait));
            }
            for (i, &m) in topo.iter().enumerate() {
                let morph = &self.morphisms[m];
                // plan-s33b: a clock read that became a task carries its fence in
                // its own dependency edges, and the emitter's pinned sequence still
                // emits the `mapal_par_check` at this topo position — a second
                // wait list here would be the same ordering stated twice (§3).
                // A clock left on the spine (inside an effectful loop) keeps its
                // checkpoint, which is the only fence it has.
                // ADR-0045 D8: a read left on the spine (in an effectful loop)
                // can fail there, so it observes like a print: every earlier
                // trap is decided and delivered before it runs.
                let Some((at, wait)) = planned.remove(m) else {
                    // structure (host reads): any other host-spine morphism that
                    // reads a task's object — a `Pair` building a printing loop's
                    // entry state from a struct a task filled, a `Proj` of it, the
                    // scalar host cone — waits for that task first. A checkpoint's
                    // wait list covers what it reaches through host-built edges; this
                    // covers the rest, once per task. A token alone (a read's
                    // `Proj` of it) reads no bytes: the read stays asynchronous,
                    // its next checkpoint waits for it.
                    if is_host(m)
                        && !covered.contains_key(m)
                        && self.objects[morph.target].ty != Ty::IoToken
                        && let Some(t) = producer.get(morph.source).copied()
                        && !waited[t]
                    {
                        if !gated.contains_key(m) {
                            waited[t] = true;
                        }
                        let point = i.min(u32::MAX as usize) as u32;
                        checkpoints.push(Checkpoint {
                            topo: point,
                            at: point,
                            wait: vec![WaitEntry {
                                task: t,
                                threshold: None,
                            }],
                        });
                    }
                    continue;
                };
                if !gated.contains_key(m) {
                    for entry in wait.iter().filter(|e| e.threshold.is_none()) {
                        waited[entry.task] = true;
                    }
                }
                checkpoints.push(Checkpoint {
                    topo: i.min(u32::MAX as usize) as u32,
                    at,
                    wait,
                });
            }
            checkpoints.push(Checkpoint {
                topo: u32::MAX,
                at: u32::MAX,
                wait: (0..tasks.len())
                    .map(|task| WaitEntry {
                        task,
                        threshold: None,
                    })
                    .collect(),
            });

            checkpoints
        };
        // clock-order: a task written after a host loop that reads the clock
        // (its work past the loop's `LoopEnter`) or a host call that reads it
        // may not start before the host has run it — dispatched at launch, it
        // ran during the loop's trips (the call's), timed by their reads
        // instead of the next one. `reach[t]`: the first place the host waits
        // for `t` or for a task waiting for it — a checkpoint's wait (one
        // inside a loop at the loop's entry) or a pinned run, in the plan
        // without holds (a hold only moves a wait later: `pinned_floor`).
        // `fence[t]`: the last fence before it — a hold to a fence at or
        // after it would make the host wait for itself. A task the host waits
        // for nowhere before the fence is held whatever it holds of earlier
        // text: a gated arm's work, written before the fence or not, runs at
        // its `Phi` (its traps are observed there, `fired_at`), and every
        // other task written before the fence is waited for by the fence's
        // first read (the source-order wait of a clock read). `passed[t]`: the
        // last host position `t` cannot start before (a pinned task: the one
        // before its run; a held task: its release; else its deps'). A task
        // whose deps pass its fence already waits for it; any other is held
        // and released there.
        let mut reach = vec![u32::MAX; tasks.len()];
        // A checkpoint is emitted with the morphism at its place (`at`): a
        // gated arm's host read at the `Phi` that fires it.
        let wait_at = |p: u32| host_at(run_pos[topo[p as usize]]);
        for cp in plan_checkpoints(&vec![None; tasks.len()])
            .iter()
            .filter(|cp| cp.topo != u32::MAX)
        {
            let at = wait_at(cp.topo).min(wait_at(cp.at));
            for entry in &cp.wait {
                reach[entry.task] = reach[entry.task].min(at);
            }
        }
        for (t, run) in run_at.iter().enumerate() {
            if let Some(at) = *run {
                reach[t] = reach[t].min(host_at(at));
            }
        }
        for &t in task_topo.iter().rev() {
            for &d in &dependents[t] {
                reach[t] = reach[t].min(reach[d]);
            }
        }
        let mut fence: Vec<Option<u32>> = vec![None; tasks.len()];
        let mut release: Vec<Option<u32>> = vec![None; tasks.len()];
        let mut passed: Vec<Option<u32>> = vec![None; tasks.len()];
        for &t in &task_topo {
            let deps_pass = tasks[t].deps.iter().filter_map(|&d| passed[d]).max();
            fence[t] = fences.iter().copied().filter(|&at| at < reach[t]).max();
            if tasks[t].pinned {
                passed[t] = Some(first[t].saturating_sub(1)).max(deps_pass);
                continue;
            }
            if let Some(at) = fence[t]
                && deps_pass.is_none_or(|p| p < at)
            {
                release[t] = Some(at);
                passed[t] = Some(at);
            } else {
                passed[t] = deps_pass;
            }
        }
        let checkpoints = plan_checkpoints(&release);
        for (t, task) in tasks.iter_mut().enumerate() {
            task.fence = fence[t];
            task.release = release[t];
        }

        PathPlan {
            tasks,
            checkpoints,
            repair,
            fired_at,
            run_at: first,
        }
    }
}
