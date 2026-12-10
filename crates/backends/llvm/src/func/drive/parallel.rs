//! `emit_parallel`: the parallel-path driver

use super::*;

impl<'a> FnEmit<'a> {
    pub(crate) fn emit_parallel(
        ir: &'a CategoryIr,
        f: FuncId,
        fnames: &'a SecondaryMap<FuncId, String>,
        strings: &'a SecondaryMap<ObjectId, StrGlobal>,
        attrs: &'a FnAttrs,
        plan: &PathPlan,
        perf_timing: bool,
        tiling: bool,
        packing: bool,
        contract: bool,
        order: crate::Order,
        kc_nest: bool,
        move_panel: MovePanel,
        profile: &'static TargetProfile,
        arms: crate::GpuArms,
    ) -> String {
        let mut host = FnEmit::new(
            ir, f, fnames, strings, attrs, tiling, packing, contract, order, kc_nest, move_panel,
            profile,
        );
        // The rung arms (S65 `by-ref` decides the frame's layout): the host and
        // every task read the same ones.
        host.gpu_arms = arms;
        let par = std::rc::Rc::new(super::super::frame::ParOrder::new(ir, f, plan));
        host.par = Some(par.clone());
        host.perf_timing = perf_timing;
        // The host runs once per program, so its blocks may go to the arena.
        host.heap_ok = true;
        let fd = ir.func(f).expect("func resolves");
        let in_llt = host.prepare_storage();
        let frame = host.build_frame_layout(&in_llt, plan);
        host.frame = Some(frame.clone());
        // The parallel flavor packs every array into ONE `%Frame`, so THAT is
        // the block that blows the stack — heap-lower it as a unit. Tasks take
        // `ptr %frame` either way, and every field access is a `getelementptr
        // %Frame, ptr %frame, …`, so nothing below this line changes.
        let frame_bytes = llt_bytes(&frame.struct_llt());
        if host.heap_block(frame_bytes) {
            let align = frame.align;
            host.allocas.push_str(&format!(
                "  %frame = call ptr @mapal_rt_alloc(i64 {frame_bytes}, i64 {align})\n"
            ));
        } else if frame.pads.is_empty() {
            host.allocas.push_str("  %frame = alloca %Frame\n");
        } else {
            host.allocas.push_str(&format!(
                "  %frame = alloca %Frame, align {}\n",
                frame.align
            ));
        }
        host.materialize_frame_slots();
        host.allocate_frame_packs();

        let topo = ir.topo_order(f);
        let mut assigned = SecondaryMap::new();
        let mut pinned = SecondaryMap::new();
        for (task_id, task) in plan.tasks.iter().enumerate() {
            let members: &[MorphismId] = match &task.kind {
                TaskKind::Split { site, .. } => std::slice::from_ref(site),
                TaskKind::Seq { morphisms } => morphisms,
            };
            for &m in members {
                assigned.insert(m, ());
            }
            if task.pinned {
                // Where it starts (clock-order: a gated arm's work at its
                // `Phi`, `PathPlan::run_at`).
                let first_topo = plan.run_at[task_id];
                let first = topo[first_topo as usize];
                assert!(
                    members.contains(&first),
                    "a pinned task starts at one of its members"
                );
                pinned.insert(
                    first,
                    PinnedEmit {
                        task: task_id,
                        topo: first_topo,
                        len: task.deps.len(),
                    },
                );
            }
        }
        let mut checkpoints: SecondaryMap<MorphismId, Vec<CheckpointEmit>> = SecondaryMap::new();
        for (ordinal, checkpoint) in plan
            .checkpoints
            .iter()
            .filter(|checkpoint| checkpoint.topo != u32::MAX)
            .enumerate()
        {
            let emit = CheckpointEmit {
                ordinal,
                topo: checkpoint.topo,
                len: checkpoint.wait.len(),
            };
            let at = topo[checkpoint.at as usize];
            if let Some(list) = checkpoints.get_mut(at) {
                list.push(emit);
            } else {
                checkpoints.insert(at, vec![emit]);
            }
        }
        let mut pre_loop: SecondaryMap<MorphismId, Vec<CheckpointEmit>> = SecondaryMap::new();
        for scc in ir.loop_structure(f) {
            let mut objects: SecondaryMap<ObjectId, ()> = SecondaryMap::new();
            for &o in &scc.objects {
                objects.insert(o, ());
            }
            let mut members: SecondaryMap<MorphismId, ()> = SecondaryMap::new();
            for &m in &topo {
                let morph = ir.morphism(m).expect("morphism resolves");
                if objects.contains_key(morph.source) || objects.contains_key(morph.target) {
                    members.insert(m, ());
                }
            }
            for &merge in &scc.merges {
                if let Some(plan) = ir.loop_plan(f, merge) {
                    for &m in plan
                        .decide_order
                        .iter()
                        .chain(&plan.advance_order)
                        .chain(&plan.exits)
                    {
                        members.insert(m, ());
                    }
                }
            }
            // A checkpoint site inside this loop ⟹ the loop is effectful (a
            // print is token-bearing), hence host-emitted; hoist its wait+check
            // to the loop's first LoopEnter.
            let first_enter = topo.iter().copied().find(|&m| {
                members.contains_key(m)
                    && matches!(
                        ir.morphism(m).expect("morphism resolves").op,
                        Operation::LoopEnter
                    )
            });
            let Some(first_enter) = first_enter else {
                continue;
            };
            for (ordinal, checkpoint) in plan
                .checkpoints
                .iter()
                .filter(|checkpoint| checkpoint.topo != u32::MAX)
                .enumerate()
            {
                if members.contains_key(topo[checkpoint.topo as usize]) {
                    let emit = CheckpointEmit {
                        ordinal,
                        topo: checkpoint.topo,
                        len: checkpoint.wait.len(),
                    };
                    if let Some(list) = pre_loop.get_mut(first_enter) {
                        list.push(emit);
                    } else {
                        pre_loop.insert(first_enter, vec![emit]);
                    }
                }
            }
        }
        // clock-order: `path_plan`'s holds (`Task::release`) — each task held
        // at registration, released by the host right after the loop or the
        // call it waits for (its fence). `--gpu-off=clock-fence` (a
        // measurement arm) launches them free.
        let hold = !host.gpu_arms.off.clock_fence;
        let gated = host.gated.clone();
        let fence_of = |at: u32| -> MorphismId {
            let m = topo[at as usize];
            let op = ir.morphism(m).expect("morphism resolves").op;
            assert!(
                (matches!(op, Operation::LoopEnter)
                    || matches!(op, Operation::Call(_)) && ir.reads_clock(m))
                    && !gated.contains_key(m),
                "a clock fence is an ungated loop's LoopEnter or a call reading the clock"
            );
            m
        };
        let mut released: SecondaryMap<MorphismId, Vec<usize>> = SecondaryMap::new();
        for (task_id, task) in plan.tasks.iter().enumerate() {
            if let Some(at) = task.release.filter(|_| hold) {
                released
                    .entry(fence_of(at))
                    .expect("live key")
                    .or_default()
                    .push(task_id);
            }
        }
        host.host = Some(HostEmit {
            checkpoints,
            pinned,
            pre_loop,
            released,
        });

        if let Some(t) = &in_llt
            && let Some(slot) = host.slot(fd.input)
        {
            host.line(format!("store {t} %arg, ptr {slot}"));
        }
        // plan-s50 P0: a packed tile site is TWO TASKS IN THIS RUN — the B pack
        // and the tile matmul, joined by a dep edge — not a `kind = 0` wrapper
        // that opens two nested runs of its own.
        //
        // The nested form cost 36.8 us per inner run at 14 lanes
        // (`mapal-rt/examples/dispatch_cost.rs`), paid per site per invocation
        // INSIDE the timed region: `nn2` opened four of them and spent ~95% of
        // its d=128 parallel wall in the runtime. Two outer tasks pay the outer
        // run's dispatch, which is already being paid.
        //
        // S43 §7 rejected exactly this shape, and the reason has now been
        // removed rather than ignored: a dep-unlocked task was scheduled
        // `Placement::Local(lane)`, which would have put every matmul slice on
        // one deque instead of spreading it. `mapal-rt`'s `schedule` now keeps
        // `Local` only for a SINGLE-piece task and spreads a multi-piece one
        // from its producer's lane, so the matmul's placement survives the move.
        //
        // The pack inherits the matmul's dependencies because it reads the same
        // operand; `mapal_par_dep(pack, matmul)` is the happens-before edge that
        // `mapal_par_finish` used to provide by returning.
        let packed_sites: Vec<(usize, u64, u64)> = plan
            .tasks
            .iter()
            .enumerate()
            .filter_map(|(task_id, task)| {
                let TaskKind::Split { site, .. } = &task.kind else {
                    return None;
                };
                let elided = host
                    .ir
                    .morphism(*site)
                    .is_some_and(|m| host.elided_arrays.contains_key(m.target));
                if elided || !host.packing {
                    return None;
                }
                let record = host.tile_plan.as_ref()?.sites.get(*site)?;
                if !packing_site(record, profile, host.contract) || host.panel_split_site(record) {
                    return None;
                }
                // The pack's range is j-tiles, a different axis in different
                // units from the matmul's `ti·t·c` — see `emit_task`.
                let tiles = record.c.div_ceil(profile.tile_j(&record.elem));
                // plan-s50 P3, the pack half: a pure copy, so its cost is bytes
                // over the streaming rate with no compute term at all. At d=128
                // that is a 128 KB copy, ~1 us against a 30 us wave, and handing
                // it to the pool cannot pay. At N=4096 it is 33 MB and S43
                // measured it at 30.2% of the threaded wall, so it must still
                // dispatch.
                let pack_bytes = 2u64
                    .saturating_mul(record.k)
                    .saturating_mul(record.c)
                    .saturating_mul(crate::profile::elem_bytes(&record.elem));
                Some((task_id, tiles, pack_bytes))
            })
            .collect();
        let pack_task_of: std::collections::HashMap<usize, usize> = packed_sites
            .iter()
            .enumerate()
            .map(|(k, (task_id, ..))| (*task_id, plan.tasks.len() + k))
            .collect();
        let split_folds: Vec<SplitFoldInfo> = plan
            .tasks
            .iter()
            .enumerate()
            .filter_map(|(task_id, task)| host.split_fold_info(task_id, task))
            .collect();
        let fold_task_of: std::collections::HashMap<usize, usize> = split_folds
            .iter()
            .enumerate()
            .map(|(k, info)| (info.task_id, plan.tasks.len() + packed_sites.len() + k))
            .collect();
        let split_fold_by_task: std::collections::HashMap<usize, SplitFoldInfo> = split_folds
            .iter()
            .map(|info| (info.task_id, info.clone()))
            .collect();
        // clock-order: a pack is its site's own work, so it keeps the site's
        // clock order — held to the site's fence (`Task::fence`: the last
        // host loop or call reading the clock that the site's work is
        // written past), whether the site is held, pinned or waits for a task
        // that is (the pack waits only for what writes its bytes); and a
        // pinned site's run waits for its pack (the runtime requires every
        // dependency of a pinned task done).
        let mut held_packs: Vec<usize> = Vec::new();
        for (task_id, ..) in &packed_sites {
            let pack_id = pack_task_of[task_id];
            let site = &plan.tasks[*task_id];
            if let Some(at) = site.fence.filter(|_| hold) {
                held_packs.push(pack_id);
                let emit = host.host.as_mut().expect("host emit");
                emit.released
                    .entry(fence_of(at))
                    .expect("live key")
                    .or_default()
                    .push(pack_id);
            }
            if site.pinned {
                let emit = host.host.as_mut().expect("host emit");
                if let Some(pin) = emit.pinned.values_mut().find(|pin| pin.task == *task_id) {
                    pin.len += 1;
                }
            }
        }
        let mut held_folds: Vec<usize> = Vec::new();
        for info in &split_folds {
            let fold_id = fold_task_of[&info.task_id];
            let site = &plan.tasks[info.task_id];
            if let Some(at) = site.fence.or(site.release).filter(|_| hold) {
                held_folds.push(fold_id);
                let emit = host.host.as_mut().expect("host emit");
                emit.released
                    .entry(fence_of(at))
                    .expect("live key")
                    .or_default()
                    .push(fold_id);
            }
        }

        host.line(format!(
            "%h = call ptr @mapal_par_begin(i32 {})",
            plan.tasks.len() + packed_sites.len() + split_folds.len()
        ));
        for (task_id, task) in plan.tasks.iter().enumerate() {
            let (kind, n) = match &task.kind {
                // step 3b fallout: `path_plan` cut this task from the GRAPH,
                // where the producer is a real morphism making a real array.
                // The backend then decided nothing reads that array and emitted
                // no body. Registering it `Split` anyway would have the pool
                // slice a million-element range across every core to run a
                // function with zero instructions — free at MAPAL_PAR=1, one
                // dispatch per core plus a join at width. Register it as a
                // single unsplittable unit instead; the dep edges are untouched,
                // so dependents still wait on it and nothing renumbers.
                TaskKind::Split { site, .. }
                    if host
                        .ir
                        .morphism(*site)
                        .is_some_and(|m| host.elided_arrays.contains_key(m.target)) =>
                {
                    (0, 1)
                }
                TaskKind::Split { n, .. } => (1, *n),
                TaskKind::Seq { morphisms } => (0, morphisms.len().max(1) as u64),
            };
            // cpu-track `panel-split`: the slice space is panel-major.
            let panels = match &task.kind {
                TaskKind::Split { site, .. } => host
                    .tile_plan
                    .as_ref()
                    .and_then(|plan| plan.sites.get(*site))
                    .filter(|site| host.panel_split_site(site))
                    .cloned(),
                TaskKind::Seq { .. } => None,
            };
            let n = panels
                .as_ref()
                .filter(|_| kind == 1)
                .map_or(n, |site| host.panel_units(site));
            // plan-s50 P3 — DO NOT DISPATCH WHAT CANNOT PAY FOR ITS OWN WAVE.
            //
            // A dispatch buys one lane's share of the task and costs a whole
            // wave (`DispatchCost::dispatch_ns`). Below that the pool is a net
            // loss, and it is measurably so: `nn4` at d=128 runs 0.0790 ms on
            // one thread and 0.1448 ms on fourteen — parallel is 1.8x SLOWER —
            // and `conv2d_512` is 0.0476 against 0.0569. BLAS has had this
            // threshold forever (`GEMM_MULTITHREAD_THRESHOLD`); it is why numpy
            // wins these sizes with no scheduler at all.
            //
            // Registering the task `kind = 0` is the whole mechanism: a kind-0
            // task is one slice, and `mapal-rt` already runs a one-slice task on
            // the calling thread instead of queueing it. So the decision lives
            // here, in the backend, per backend, and `mapal-ir` never learns it.
            //
            // A PURE OPERATION COUNT CANNOT MAKE THIS CALL, which is why the
            // estimate is a roofline. `conv2d_1024` has HALF the flops of an
            // `nn4_256` layer (1.9e7 vs 3.4e7) and takes 3.7x LONGER (250 us vs
            // 68 us) because one is memory-bound and the other compute-bound;
            // they must go opposite ways, so no threshold on flops exists.
            // `max(flops/rate, bytes/rate)` orders all six measured cells.
            let kind = if kind == 1 && host.under_dispatch_cost(task) {
                0
            } else {
                kind
            };
            // plan-s32 step 2: the region's slice sizing, decided here because
            // both inputs are compile-time facts — the recorded reuse structure
            // and the profile's tile factors. The lane count is NOT an input;
            // the runtime multiplies `oversub` by however many lanes it has.
            let (min_slice, oversub) = match (&task.kind, &panels) {
                // cpu-track `panel-split`: one register block of rows of a panel
                // is the quantum, and two pieces a lane: each slice packs every
                // panel it touches (more pieces re-pack more panels), but the
                // first slices of a wave run cold — 185–410 µs against 120–140
                // warm for a quarter panel at 1024² (MAPAL_TRACE_SLICES) — and
                // the second piece lets a lane that finished early take a late
                // lane's (1024²: 0.50 against 0.93 ms at one piece a lane;
                // 2048², 4096²: null).
                (_, Some(site)) if kind == 1 => {
                    let ti = profile.tile_i();
                    let q = if profile.vec_bytes >= 64 && !site.rows.is_multiple_of(ti) {
                        2
                    } else {
                        ti
                    };
                    (q, 2)
                }
                (TaskKind::Split { site, .. }, _) => host
                    .tile_plan
                    .as_ref()
                    .and_then(|plan| plan.sites.get(*site))
                    .map_or_else(
                        || {
                            if let Some(rf) = host.ir.row_fold(host.f).get(*site) {
                                // Each row independently folds `rf.k` elements:
                                // size the minimum slice to ~4096 elements (1
                                // row when k >= 4096) rather than falling back
                                // to GRAIN = 4096 rows (which ran <=4096-row
                                // folds as 1 serial slice).
                                ((4096 / rf.k.max(1)).max(1), 4)
                            } else {
                                // cpu-track `move-nest`: whole move panels a slice; panels
                                // share nothing across a slice boundary, so cutting finer
                                // is free and gives stealing something to steal (the
                                // `Invariant` reuse's four pieces a lane, `slice_sizing`).
                                host.move_quantum(*site, n).map_or((0, 0), |q| (q, 4))
                            }
                        },
                        |site| host.slice_sizing(site),
                    ),
                (TaskKind::Seq { .. }, _) => (0, 0),
            };
            // plan-s50 P0: a packed site's own body is now `@task{id}_slice`;
            // `@task{id}` no longer exists, because the wrapper it named is gone.
            let body = if pack_task_of.contains_key(&task_id) {
                format!("@task{task_id}_slice")
            } else {
                format!("@task{task_id}")
            };
            // local-rtx-5080: the lanes this task wakes (`0` = the whole pool).
            let width = if kind == 1 {
                host.task_width(task).filter(|&w| w > 1).unwrap_or(0)
            } else {
                0
            };
            // cpu-track `core-lanes`: a panel-split tile is compute-bound on one
            // lane (its roofline: flops over the lane's FMA rate past its bytes
            // over the lane's stream rate), so an SMT sibling adds no FMA issue
            // and halves the core's L2: it runs one executor a physical core. The
            // runtime's fence admits a width-`W` task's lanes `0..W` *and the
            // host* (which helps at the join), and the host holds the lane
            // order's first core — so `W = cores − 1` lanes (review: at
            // `W = cores` lane `cores − 1` sat on the host core's sibling, the
            // trace's two 3.6 ms pieces on core 0 against ~1.0 ms elsewhere;
            // mm4096 0.97 [0.95, 0.97] of `W = cores`, the others null).
            // `pin-task`: the registration says so (`mapal_par_core_lanes`),
            // and the runtime pins each lane to its own core only while it
            // runs this task — no other task, and no process for life. Off
            // (`--gpu-off=core-lanes`): the whole pool, nothing pinned.
            // `core-shared`: a shared-pack tile is the same micro-kernel, its
            // one-lane roofline the same test (mm1024's whole-pool tile:
            // 0.64 ms one lane a core, pinned while it runs, against 0.74 on
            // the pool unpinned and 0.65 every lane pinned for life).
            let shared = (!host.gpu_arms.off.core_shared && pack_task_of.contains_key(&task_id))
                .then(|| match &task.kind {
                    TaskKind::Split { site, .. } => host
                        .tile_plan
                        .as_ref()
                        .and_then(|plan| plan.sites.get(*site))
                        .cloned(),
                    TaskKind::Seq { .. } => None,
                })
                .flatten();
            let core_site = panels.clone().or(shared);
            let core_width = match (&core_site, profile.dispatch, profile.cores()) {
                (Some(site), Some(cost), Some(cores))
                    if kind == 1 && !host.gpu_arms.off.core_lanes && cores < cost.lanes =>
                {
                    let flops = 2u64
                        .saturating_mul(site.rows)
                        .saturating_mul(site.c)
                        .saturating_mul(site.k);
                    let bytes = crate::profile::tile_bytes(site.rows, site.c, site.k, &site.elem);
                    let compute =
                        flops / cost.flops_per_ns.max(1) >= bytes / cost.bytes_per_ns.max(1);
                    // A narrower width already decided stands (its lanes
                    // are one a core too).
                    let lanes = (cores - 1).max(1);
                    compute.then_some(if width == 0 || width > lanes {
                        lanes
                    } else {
                        width
                    })
                }
                _ => None,
            };
            let width = core_width.unwrap_or(width);
            host.line(format!(
                "call void @mapal_par_task(ptr %h, i32 {task_id}, i32 {kind}, ptr {body}, i64 {n}, i32 {}, i64 {min_slice}, i32 {oversub}, i32 {width})",
                task.rank
            ));
            if core_width.is_some() {
                host.line(format!(
                    "call void @mapal_par_core_lanes(ptr %h, i32 {task_id})"
                ));
            }
            // ADR-0054: the task's placement descriptor — the roofline's
            // serial ns, bytes and bound the width rule read (a split task
            // the facts estimate; `--gpu-off=place-desc`: none, every task on
            // the order's prefix).
            if kind == 1
                && !host.gpu_arms.off.place_desc
                && let Some((ns, bytes, compute)) = host.task_desc(task)
            {
                host.line(format!(
                    "call void @mapal_par_place(ptr %h, i32 {task_id}, i64 {ns}, i64 {bytes}, i32 {})",
                    u32::from(compute)
                ));
            }
        }
        for (task_id, tiles, pack_bytes) in &packed_sites {
            let pack_id = pack_task_of[task_id];
            let pack_ns =
                |cost: crate::profile::DispatchCost| pack_bytes / cost.bytes_per_ns.max(1);
            let (pack_kind, pack_width) = match profile.dispatch {
                Some(cost) if cost.lanes >= 2 => registration(profile, pack_ns(cost)),
                Some(cost) => (u64::from(pack_ns(cost) >= cost.dispatch_ns), 0),
                None => (1, 0),
            };
            // `slice_elems = 0` would be the silent-nothing bug: `slice_ranges`
            // would fall back to `min(T, ceil(n/4096))`, which at 256 tiles is
            // ONE slice — the pack stays serial and nothing fails. The quantum
            // is one j-tile; `oversub = 4` reproduces the nested form exactly.
            host.line(format!(
                "call void @mapal_par_task(ptr %h, i32 {pack_id}, i32 {pack_kind}, ptr @task{task_id}_pack, i64 {tiles}, i32 {}, i64 1, i32 4, i32 {pack_width})",
                plan.tasks[*task_id].rank
            ));
        }
        for info in &split_folds {
            let fold_id = fold_task_of[&info.task_id];
            host.line(format!(
                "call void @mapal_par_task(ptr %h, i32 {fold_id}, i32 1, ptr @task{}_fold, i64 {}, i32 {}, i64 {}, i32 1, i32 {})",
                info.task_id, info.k, plan.tasks[info.task_id].rank, info.quantum, info.width
            ));
            if !host.gpu_arms.off.place_desc
                && profile.dispatch.is_some_and(|c| c.lanes >= 2)
                && info.ns > 0
            {
                host.line(format!(
                    "call void @mapal_par_place(ptr %h, i32 {fold_id}, i64 {}, i64 {}, i32 {})",
                    info.ns,
                    info.live_bytes,
                    u32::from(info.compute)
                ));
            }
        }
        for (task_id, task) in plan.tasks.iter().enumerate() {
            if task.pinned {
                host.line(format!("call void @mapal_par_pin(ptr %h, i32 {task_id})"));
            }
        }
        for (task_id, task) in plan.tasks.iter().enumerate() {
            if task.release.is_some() && hold {
                host.line(format!("call void @mapal_par_hold(ptr %h, i32 {task_id})"));
            }
        }
        for pack_id in &held_packs {
            host.line(format!("call void @mapal_par_hold(ptr %h, i32 {pack_id})"));
        }
        for fold_id in &held_folds {
            host.line(format!("call void @mapal_par_hold(ptr %h, i32 {fold_id})"));
        }
        for (after, task) in plan.tasks.iter().enumerate() {
            for &before in &task.deps {
                host.line(format!(
                    "call void @mapal_par_dep(ptr %h, i32 {before}, i32 {after})"
                ));
            }
        }
        for info in &split_folds {
            let fold_id = fold_task_of[&info.task_id];
            for &before in &plan.tasks[info.task_id].deps {
                host.line(format!(
                    "call void @mapal_par_dep(ptr %h, i32 {before}, i32 {fold_id})"
                ));
            }
            host.line(format!(
                "call void @mapal_par_dep(ptr %h, i32 {fold_id}, i32 {})",
                info.task_id
            ));
        }
        for (task_id, ..) in &packed_sites {
            let pack_id = pack_task_of[task_id];
            // The pack reads the same operand the matmul does, so it waits on
            // exactly what the matmul waited on — and the matmul now waits on it.
            // cpu-track `pack-deps`: on what writes the bytes it reads.
            let writers = (!host.gpu_arms.off.pack_deps)
                .then(|| pack_writers(&host, plan, *task_id))
                .flatten();
            let mut deps = writers.unwrap_or_else(|| plan.tasks[*task_id].deps.clone());
            // clock-order: and on the clock reads the site waits for (every
            // clock task before a task is its dependency, `path_plan`): the
            // pack of a site written after `t0` runs after it, inside the
            // bracket (`--gpu-off=clock-fence`: bytes only).
            if hold {
                for &d in &plan.tasks[*task_id].deps {
                    if ir.clock_task(&plan.tasks[d]) && !deps.contains(&d) {
                        deps.push(d);
                    }
                }
                deps.sort_unstable();
            }
            for &before in &deps {
                host.line(format!(
                    "call void @mapal_par_dep(ptr %h, i32 {before}, i32 {pack_id})"
                ));
            }
            host.line(format!(
                "call void @mapal_par_dep(ptr %h, i32 {pack_id}, i32 {task_id})"
            ));
        }
        host.line("call void @mapal_par_launch(ptr %h, ptr %frame)");
        host.walk_filtered(&assigned, false);
        host.line("call void @mapal_par_finish(ptr %h)");

        let ret_ty = host.obj_ty(fd.output);
        let sig_ret = match lower_ty(&ret_ty) {
            Some(t) => {
                let slot = host.slot(fd.output).expect("non-void return has a slot");
                let value = host.tmp();
                host.line(format!("{value} = load {t}, ptr {slot}"));
                if host.perf_timing {
                    host.line("call void @mapal_perf_end()");
                }
                host.heap_teardown();
                host.line(format!("ret {t} {value}"));
                t
            }
            None => {
                if host.perf_timing {
                    host.line("call void @mapal_perf_end()");
                }
                host.heap_teardown();
                host.line("ret void");
                "void".into()
            }
        };
        let param = in_llt
            .as_ref()
            .map(|t| format!("{t} %arg"))
            .unwrap_or_default();

        let mut out = frame.definition();
        out.push('\n');
        for (ordinal, checkpoint) in plan
            .checkpoints
            .iter()
            .filter(|checkpoint| checkpoint.topo != u32::MAX)
            .enumerate()
        {
            out.push_str(&wait_global(
                &format!("ckpt{ordinal}_entries"),
                &checkpoint.wait,
            ));
        }
        for (task_id, task) in plan.tasks.iter().enumerate() {
            if task.pinned {
                let wait = task
                    .deps
                    .iter()
                    .copied()
                    .chain(pack_task_of.get(&task_id).copied())
                    .map(|task| WaitEntry {
                        task,
                        threshold: None,
                    })
                    .collect::<Vec<_>>();
                out.push_str(&wait_global(&format!("pin{task_id}_entries"), &wait));
            }
        }
        if plan
            .checkpoints
            .iter()
            .any(|checkpoint| checkpoint.topo != u32::MAX)
            || plan.tasks.iter().any(|task| task.pinned)
        {
            out.push('\n');
        }

        for (task_id, task) in plan.tasks.iter().enumerate() {
            out.push_str(&Self::emit_task(
                ir,
                f,
                fnames,
                strings,
                attrs,
                &frame,
                task_id,
                task,
                tiling,
                packing,
                contract,
                order,
                kc_nest,
                move_panel,
                profile,
                pack_task_of.contains_key(&task_id),
                split_fold_by_task.get(&task_id),
                arms,
                &par,
            ));
            out.push('\n');
        }
        let perf_begin = if host.perf_timing {
            "  call void @mapal_perf_begin()\n"
        } else {
            ""
        };
        out.push_str(&format!(
            "define internal {sig_ret} @{}({param}) {{\nentry:\n{}{}{}{}{}\n",
            fnames[f], perf_begin, host.allocas, host.frame_geps, host.body, "}"
        ));
        out
    }
}

/// cpu-track `pack-deps`: the tasks a packed site's pack must wait on — those
/// the tile task waits on (transitively) whose members write the bytes `b`
/// reads (`access_plan` writes against `slot_byte_sources`, by storage class)
/// — or `None` (the tile task's own dependencies) where a byte source has no
/// such writer (the host walk makes it: the tile task's dependencies order it).
///
/// Only a predecessor of the tile task can make the bytes it reads. A writer
/// of `b`'s storage class that runs after the product — an in-place `Update`
/// of `b` reading the product (`mut c <- b; c[q] <- y[r]`, a WAR on `b`) —
/// already waits on the tile task, which waits on the pack: the pack waiting
/// on it is a cycle in the registration (the program hangs; review of
/// cpu-track, `tests/panel_split.rs` draws the shape).
fn pack_writers(host: &FnEmit<'_>, plan: &PathPlan, task_id: usize) -> Option<Vec<usize>> {
    let TaskKind::Split { site: m, .. } = &plan.tasks[task_id].kind else {
        return None;
    };
    let site = host.tile_plan.as_ref()?.sites.get(*m)?;
    let source = host.ir.morphism(*m)?.source;
    let access = host.ir.access_plan(host.f);
    // The tile task's transitive predecessors in the registration.
    let mut before = vec![false; plan.tasks.len()];
    let mut stack = plan.tasks[task_id].deps.clone();
    while let Some(t) = stack.pop() {
        if !std::mem::replace(&mut before[t], true) {
            stack.extend(plan.tasks[t].deps.iter().copied());
        }
    }
    let mut deps: Vec<usize> = Vec::new();
    for o in host.ir.slot_byte_sources(source, site.b.slot) {
        let writers: Vec<usize> = plan
            .tasks
            .iter()
            .enumerate()
            .filter(|&(t, _)| before[t])
            .filter(|(_, task)| {
                let members: &[MorphismId] = match &task.kind {
                    TaskKind::Split { site, .. } => std::slice::from_ref(site),
                    TaskKind::Seq { morphisms } => morphisms,
                };
                members
                    .iter()
                    .any(|&w| access.writes(w).iter().any(|&x| access.shares(x, o)))
            })
            .map(|(t, _)| t)
            .collect();
        if writers.is_empty() {
            return None;
        }
        for t in writers {
            if !deps.contains(&t) {
                deps.push(t);
            }
        }
    }
    deps.sort_unstable();
    Some(deps)
}
