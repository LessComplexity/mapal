//! **The bridge from a program to a map** (`docs/components/place/ARCHITECTURE.md`
//! section 5; `openspec/changes/ir-map-bridge` part B): the first time real
//! programs meet the five laws on real machine graphs.
//!
//! For a bounded sample of every generator family and every `examples/*.mapal`
//! program, raw and rewritten, and the machine of every registry profile (CPU
//! and GPU): `flow_of(flow_plan)` is a flow, `map_of` gives a map, the map
//! has no violation of `check` and none of `check_ends`, and the body of every
//! loop composed with itself over `carried` (two trips) has no law-1
//! violation. A program with no map on a machine is reported with the
//! machine and the reason: the tests fail on it, nothing is filtered away.
//!
//! No GPU is touched: a GPU profile is a registry profile, its machine a value.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use mapal_backend_llvm::{
    Why, device_of, flow_of, home_of, machine_of, map_body_on, map_in, map_on, resolve_profile,
};
use mapal_ir::{CategoryIr, FlowKind, FlowPlan, FuncId, ObjectId, Operation};
use mapal_place::map::{Law, Violation, check, check_ends};
use mapal_place::{Bound, Clock, FactClock, Machine, PlaceAt};

#[path = "../../../mapal-rewrite/tests/flow_plan/families.rs"]
mod families;
#[path = "../../../mapal-rewrite/tests/testgen/mod.rs"]
mod testgen;

use families::{Item, families};

/// Programs of a family the sample takes.
const PER_FAMILY: usize = 3;

// ---------------------------------------------------------------------------
// The machines: every registry profile (`native-gpu` needs a device: skipped).
// ---------------------------------------------------------------------------

struct Mach {
    name: &'static str,
    gpu: bool,
    profile: &'static mapal_backend_llvm::TargetProfile,
    machine: Machine,
}

fn machines() -> &'static [Mach] {
    static M: OnceLock<Vec<Mach>> = OnceLock::new();
    M.get_or_init(|| {
        let names = [
            "generic",
            "apple-m",
            "apple-m4-sme",
            "raptorlake",
            "raptorlake-inline",
            "x86-64-v3",
            "plain-fp",
            "native",
            "cuda-ada",
            "rtx-4090",
            "h100",
            "h100-pcie",
            "rtx-5090",
            "rtx-5080",
            "rtx-3090",
            "a100",
        ];
        let all = mapal_backend_llvm::profile_names();
        let known: Vec<&str> = all.split(", ").collect();
        let mut out: Vec<Mach> = Vec::new();
        for n in known.iter().copied().filter(|n| *n != "native-gpu") {
            let p = resolve_profile(n).unwrap_or_else(|| panic!("registry profile {n}"));
            let machine = machine_of(p).unwrap_or_else(|| panic!("no machine of {n}"));
            assert_eq!(machine.check(), vec![], "{n}");
            out.push(Mach {
                name: p.name,
                gpu: p.gpu().is_some(),
                profile: p,
                machine,
            });
        }
        // The list above is what the registry held when this was written: a
        // profile added later must be named here (and given a translation).
        for n in names {
            assert!(
                out.iter().any(|m| m.name == n) || n == "native",
                "profile {n} is no longer in the registry"
            );
        }
        out
    })
}

// ---------------------------------------------------------------------------
// The sample.
// ---------------------------------------------------------------------------

fn lower(src: &str) -> CategoryIr {
    let po = mapal_syntax::parse(src);
    assert!(po.diagnostics.is_empty(), "{:?}\n{src}", po.diagnostics);
    mapal_lower::lower(src, &po.program).unwrap_or_else(|d| panic!("{d:?}\n{src}"))
}

fn rewritten(src: &str) -> CategoryIr {
    mapal_rewrite::rewrite(lower(src)).ir
}

/// One program of the sample: where it came from and how to build it.
struct Prog {
    family: String,
    index: usize,
    item: Item,
}

fn examples() -> Vec<(String, String)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    let mut out = Vec::new();
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .expect("examples dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "mapal"))
        .collect();
    files.sort();
    for p in files {
        let src = std::fs::read_to_string(&p).expect("example source");
        // `vector.mapal` is refused by the front end (flow_plan's test says
        // so): it is no program.
        if mapal_syntax::parse(&src).diagnostics.is_empty() {
            let name = p.file_stem().unwrap().to_string_lossy().into_owned();
            out.push((name, src));
        }
    }
    out
}

fn sample() -> Vec<Prog> {
    let mut out = Vec::new();
    for (name, items) in families() {
        assert!(!items.is_empty(), "{name}: no programs");
        for (i, item) in items.into_iter().take(PER_FAMILY).enumerate() {
            out.push(Prog {
                family: name.to_string(),
                index: i,
                item,
            });
        }
    }
    for (i, (name, src)) in examples().into_iter().enumerate() {
        out.push(Prog {
            family: format!("examples/{name}"),
            index: i,
            item: Item::Src(src),
        });
    }
    out
}

/// Both builds of a program: raw and rewritten.
fn builds(item: &Item) -> [(&'static str, CategoryIr); 2] {
    match item {
        Item::Src(s) => [("raw", lower(s)), ("rewritten", rewritten(s))],
        Item::Built(b) => [("raw", b()), ("rewritten", mapal_rewrite::rewrite(b()).ir)],
    }
}

// ---------------------------------------------------------------------------
// What a check finds.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Fail {
    machine: &'static str,
    what: String,
    kind: String,
    detail: String,
}

#[derive(Default)]
struct Tally {
    /// functions mapped, by machine
    mapped: BTreeMap<&'static str, usize>,
    /// programs with every function mapped, by family
    functions: usize,
    steps: usize,
    loops: usize,
    fails: Vec<Fail>,
}

impl Tally {
    fn add(&mut self, o: Tally) {
        for (k, v) in o.mapped {
            *self.mapped.entry(k).or_default() += v;
        }
        self.functions += o.functions;
        self.steps += o.steps;
        self.loops += o.loops;
        self.fails.extend(o.fails);
    }
}

fn violations(vs: &[Violation]) -> String {
    vs.iter()
        .take(3)
        .map(|v| format!("{v:?}"))
        .collect::<Vec<_>>()
        .join("; ")
}

/// Where the results of a function go on `mach` under the strict rule (home)
/// or the one that works (the device's own memory).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ends {
    /// Inputs and results at home.
    Home,
    /// Inputs at home (they cross the link), results on the device.
    ToDevice,
    /// Inputs and results on the device.
    Device,
}

/// The bridge on every function of `ir` on every machine.
fn bridge_all(label: &str, ir: &CategoryIr, ends: Ends) -> Tally {
    let mut t = Tally::default();
    for (f, def) in ir.funcs() {
        let what = format!("{label} fn {}", def.name);
        let plan = ir.flow_plan(f);
        if let Err(e) = plan.check() {
            for mach in machines() {
                t.fails.push(Fail {
                    machine: mach.name,
                    what: what.clone(),
                    kind: "FlowPlan::check".into(),
                    detail: e.clone(),
                });
            }
            continue;
        }
        t.functions += 1;
        t.steps += plan.steps.len();
        t.loops += plan.all_loops().len();
        let (flow, _) = flow_of(&plan);
        if let Err(e) = flow.check() {
            t.fails.push(Fail {
                machine: "-",
                what: what.clone(),
                kind: "Flow::check".into(),
                detail: format!("{e:?}"),
            });
            continue;
        }
        for mach in machines() {
            let (inputs, home) = match ends {
                Ends::Home => {
                    let h = home_of(mach.profile, &mach.machine);
                    (h, h)
                }
                Ends::ToDevice => (
                    home_of(mach.profile, &mach.machine),
                    device_of(mach.profile, &mach.machine),
                ),
                Ends::Device => {
                    let d = device_of(mach.profile, &mach.machine);
                    (d, d)
                }
            };
            let fail = |kind: &str, detail: String| Fail {
                machine: mach.name,
                what: what.clone(),
                kind: kind.into(),
                detail,
            };
            match map_on(&plan, mach.profile, &mach.machine, inputs, home) {
                Ok(mp) => {
                    let a = check(&mp.flow, &mp.machine, &mp.map);
                    let b = check_ends(&mp.flow, &mp.machine, &mp.map, &mp.ends);
                    if !a.is_empty() {
                        t.fails.push(fail("check", violations(&a)));
                    } else if !b.is_empty() {
                        t.fails.push(fail("check_ends", violations(&b)));
                    } else {
                        *t.mapped.entry(mach.name).or_default() += 1;
                    }
                }
                Err(w) => {
                    let kind = match &w {
                        Why::NoMachine => "NoMachine".to_string(),
                        Why::BadFlow(_) => "BadFlow".to_string(),
                        Why::NoMap {
                            unit_clock,
                            returns,
                        } => format!("NoMap(unit_clock={unit_clock}, returns={returns})"),
                    };
                    t.fails.push(fail(&kind, format!("{w:?}")));
                }
            }
        }
    }
    t
}

fn run_sample(ends: Ends) -> (BTreeMap<String, Tally>, Tally) {
    let progs = sample();
    let per: Vec<(String, Tally)> = testgen::par_check(&progs, |_, p| {
        let mut t = Tally::default();
        for (how, ir) in builds(&p.item) {
            let label = format!("{} #{} {how}", p.family, p.index);
            t.add(bridge_all(&label, &ir, ends));
        }
        (p.family.clone(), t)
    });
    let mut by_family: BTreeMap<String, Tally> = BTreeMap::new();
    let mut total = Tally::default();
    for (fam, t) in per {
        let e = by_family.entry(fam).or_default();
        e.functions += t.functions;
        e.steps += t.steps;
        e.loops += t.loops;
        for (k, v) in &t.mapped {
            *e.mapped.entry(k).or_default() += v;
        }
        total.add(t);
        // `total.add` took the fails: keep them in the total only.
    }
    (by_family, total)
}

/// The failures grouped by (machine, kind): the count and the first example.
fn summary(fails: &[Fail]) -> String {
    let mut g: BTreeMap<(&str, &str), (usize, &Fail)> = BTreeMap::new();
    for f in fails {
        g.entry((f.machine, f.kind.as_str()))
            .and_modify(|e| e.0 += 1)
            .or_insert((1, f));
    }
    g.iter()
        .map(|((m, k), (n, ex))| format!("{m:18} {n:5} x {k}: e.g. {} -> {}", ex.what, ex.detail))
        .collect::<Vec<_>>()
        .join("\n")
}

fn report(title: &str, by_family: &BTreeMap<String, Tally>, total: &Tally) {
    eprintln!("== {title}");
    for (fam, t) in by_family {
        eprintln!(
            "{fam:26} functions {:4} steps {:5} loops {:3}",
            t.functions, t.steps, t.loops
        );
    }
    eprintln!(
        "total: {} functions, {} steps, {} loops; mapped by machine: {:?}",
        total.functions, total.steps, total.loops, total.mapped
    );
    if !total.fails.is_empty() {
        eprintln!("{} failures:\n{}", total.fails.len(), summary(&total.fails));
    }
}

// ---------------------------------------------------------------------------
// The tests.
// ---------------------------------------------------------------------------

/// `flow_of(flow_plan)` passes `Flow::check` and the tables back are the
/// plan's, for every function of every program of the sample.
#[test]
fn the_flow_of_every_plan_is_a_flow() {
    let progs = sample();
    let per: Vec<(usize, usize, usize)> = testgen::par_check(&progs, |_, p| {
        let (mut funcs, mut ops, mut vals) = (0, 0, 0);
        for (how, ir) in builds(&p.item) {
            for (f, def) in ir.funcs() {
                let plan = ir.flow_plan(f);
                plan.check().unwrap_or_else(|e| {
                    panic!("{} #{} {how} fn {}: {e}", p.family, p.index, def.name)
                });
                let (flow, index) = flow_of(&plan);
                flow.check().unwrap_or_else(|e| {
                    panic!(
                        "{} #{} {how} fn {}: Flow::check {e:?}",
                        p.family, p.index, def.name
                    )
                });
                assert_eq!(index.values.len(), index.fences.start);
                assert_eq!(index.fences.end, flow.values.len());
                assert!(
                    flow.values[index.fences.clone()]
                        .iter()
                        .all(|v| v.bytes == 0)
                );
                assert_eq!(index.ops.len(), flow.ops.len());
                for (i, s) in plan.steps.iter().enumerate() {
                    assert_eq!(index.ops[i], s.kind);
                    assert_eq!(flow.ops[i].work, s.work);
                }
                for (i, v) in plan.values.iter().enumerate() {
                    assert_eq!(index.values[i], v.object);
                    assert_eq!(flow.values[i].bytes, v.bytes);
                }
                funcs += 1;
                ops += flow.ops.len();
                vals += flow.values.len();
            }
        }
        (funcs, ops, vals)
    });
    let (f, o, v) = per
        .iter()
        .fold((0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    eprintln!(
        "{} programs, {f} functions, {o} operations, {v} values",
        progs.len()
    );
    assert!(f > 0 && o > 0 && v > 0);
}

/// **The strict bridge**: the inputs and the results at the profile's home
/// (`ram`; the GPU machine's `host`). Every registry machine maps every
/// function: a GPU machine's link carries bytes both ways, so results come
/// home.
#[test]
fn every_function_has_a_map_on_every_machine_with_its_data_at_home() {
    let (by_family, total) = run_sample(Ends::Home);
    report("results at home", &by_family, &total);
    assert!(total.fails.is_empty(), "{}", summary(&total.fails));
    for (fam, t) in &by_family {
        assert!(t.functions > 0, "{fam}: no function");
    }
    for m in machines() {
        assert_eq!(
            total.mapped.get(m.name).copied().unwrap_or(0),
            total.functions,
            "{}: every function has a map with its data at home",
            m.name
        );
    }
}

/// The inputs begin at home and cross the link; the results stay on the
/// device (a GPU machine has no move edge from the device back to `host`).
#[test]
fn every_function_has_a_map_on_every_machine_with_its_inputs_at_home_and_results_on_the_device() {
    let (by_family, total) = run_sample(Ends::ToDevice);
    report("inputs at home, results on the device", &by_family, &total);
    assert!(total.fails.is_empty(), "{}", summary(&total.fails));
    for (fam, t) in &by_family {
        assert!(t.functions > 0, "{fam}: no function");
    }
    for m in machines() {
        assert!(
            total.mapped.get(m.name).copied().unwrap_or(0) > 0,
            "{}",
            m.name
        );
    }
}

/// **What works on a GPU machine**: its inputs and results in the device's
/// own memory.
#[test]
fn every_function_has_a_map_on_every_machine_with_its_data_on_the_device() {
    let (by_family, total) = run_sample(Ends::Device);
    report("data on the device", &by_family, &total);
    assert!(total.fails.is_empty(), "{}", summary(&total.fails));
    for (fam, t) in &by_family {
        assert!(t.functions > 0, "{fam}: no function");
    }
    for m in machines() {
        assert!(
            total.mapped.get(m.name).copied().unwrap_or(0) > 0,
            "{}",
            m.name
        );
    }
}

/// A GPU machine's link carries bytes both ways: it has a path from the
/// device's memory to the host's, as well as from the host's to the device's.
#[test]
fn a_gpu_machine_has_a_way_from_the_device_back_to_the_host() {
    let mut seen = 0;
    for m in machines().iter().filter(|m| m.gpu) {
        let home = home_of(m.profile, &m.machine);
        let dev = device_of(m.profile, &m.machine);
        assert!(
            m.machine.path(home.place, dev.place).is_some(),
            "{}: host to device",
            m.name
        );
        assert!(
            m.machine.path(dev.place, home.place).is_some(),
            "{}: device to host",
            m.name
        );
        seen += 1;
    }
    assert!(seen > 0);
}

// ---------------------------------------------------------------------------
// Loops: a body composed with itself over `carried` (two trips).
// ---------------------------------------------------------------------------

fn compose_two_trips(plan: &FlowPlan, mach: &Mach, what: &str, fails: &mut Vec<Fail>) -> usize {
    let mut composed = 0;
    let at = device_of(mach.profile, &mach.machine);
    let clock = FactClock {
        bound: Bound::Value,
    };
    // A glue edge the clock cannot time is a failure, never a tick.
    let ticks = |e: mapal_place::MoveEdge, bytes: u64| -> u64 {
        clock
            .carry(&mach.machine, e, bytes)
            .unwrap_or_else(|| panic!("{}: a glue edge the clock cannot time: {e:?}", mach.name))
    };
    for (depth, lf) in plan.all_loops() {
        let body = FlowPlan {
            values: lf.body.values.clone(),
            steps: lf.body.steps.clone(),
            loops: Vec::new(),
        };
        let fail = |kind: &str, detail: String| Fail {
            machine: mach.name,
            what: format!("{what} loop {:?} depth {depth}", lf.merge),
            kind: kind.into(),
            detail,
        };
        let got = map_body_on(&body, &lf.carried, mach.profile, &mach.machine, at, at);
        let Ok(mp) = got else {
            fails.push(fail("body has no map", format!("{:?}", got.err())));
            continue;
        };
        // The carried values: (begin, next) in the body; a trip's next is
        // the following trip's begin.
        let link: Vec<(usize, usize)> = lf.carried.iter().map(|&(b, n)| (n, b)).collect();
        // `then` ends the first trip's results at the map's ends and begins
        // the second where its inputs were put: both on the device here.
        let Some(two) = mp
            .map
            .then(&mp.flow, &mp.map, &mp.flow, &link, &mach.machine, &ticks)
        else {
            fails.push(fail("Map::then is None", format!("link {link:?}")));
            continue;
        };
        let flow2 = mp.flow.then(&mp.flow, &link);
        let bad: Vec<Violation> = check(&flow2, &mach.machine, &two)
            .into_iter()
            .filter(|v| v.law().is_none() || v.law() == Some(Law::Paths))
            .collect();
        if !bad.is_empty() {
            fails.push(fail("two trips break law 1", violations(&bad)));
            continue;
        }
        let (s1, s2) = (mp.map.span(), two.span());
        if s2 < 2 * s1 {
            fails.push(fail(
                "two trips span",
                format!("span(f) {s1}, span(g . f) {s2} < 2 span(f)"),
            ));
            continue;
        }
        composed += 1;
    }
    composed
}

#[test]
fn a_loop_body_composed_with_itself_has_no_law_1_violation() {
    let progs = sample();
    let per: Vec<(usize, usize, Vec<Fail>)> = testgen::par_check(&progs, |_, p| {
        let (mut loops, mut composed, mut fails) = (0, 0, Vec::new());
        for (how, ir) in builds(&p.item) {
            for (f, def) in ir.funcs() {
                let plan = ir.flow_plan(f);
                loops += plan.all_loops().len();
                for mach in machines() {
                    let what = format!(
                        "{} #{} {how} fn {} on {}",
                        p.family, p.index, def.name, mach.name
                    );
                    composed += compose_two_trips(&plan, mach, &what, &mut fails);
                }
            }
        }
        (loops, composed, fails)
    });
    let loops: usize = per.iter().map(|p| p.0).sum();
    let composed: usize = per.iter().map(|p| p.1).sum();
    let fails: Vec<Fail> = per.into_iter().flat_map(|p| p.2).collect();
    eprintln!(
        "{loops} loops over {} machines; {composed} body compositions checked; {} failures\n{}",
        machines().len(),
        fails.len(),
        summary(&fails)
    );
    assert!(loops > 0, "no loop in the sample");
    assert!(composed > 0, "no loop composed");
    assert!(fails.is_empty(), "{}", summary(&fails));
}

// ---------------------------------------------------------------------------
// One readable map.
// ---------------------------------------------------------------------------

fn vname(ir: &CategoryIr, o: ObjectId) -> String {
    let ob = ir.object(o).unwrap();
    let n = ob.name.clone().unwrap_or_default();
    let id = format!("{o:?}");
    format!(
        "{n}{}",
        id.trim_start_matches("ObjectId(").trim_end_matches(')')
    )
}

/// A map in words: each operation (what, where, when), each value (bytes,
/// where it stays and when), the moves.
fn render(ir: &CategoryIr, f: FuncId, mp: &mapal_backend_llvm::Mapped, m: &Machine) -> String {
    let at = |q: PlaceAt| format!("{}#{}", m.places[q.place].name, q.index);
    let ex = |e: mapal_place::ExecAt| format!("{}#{}", m.exec[e.level].name, e.index);
    let mut s = String::new();
    s.push_str(&format!(
        "fn {} on {}: {} operations, {} values, {} moves, span {} ps\n",
        ir.func(f).map_or("?", |d| d.name.as_str()),
        m.label,
        mp.flow.ops.len(),
        mp.flow.values.len(),
        mp.map.moves.len(),
        mp.map.span()
    ));
    let name = |v: usize| match mp.index.values.get(v) {
        Some(&o) => vname(ir, o),
        None => format!("fence{v}"),
    };
    for (i, o) in mp.map.ops.iter().enumerate() {
        let what = match mp.index.ops[i] {
            FlowKind::Morphism(mo) => format!("{:?}", ir.morphism(mo).unwrap().op),
            FlowKind::Loop(l) => format!("loop {l}"),
        };
        let fo = &mp.flow.ops[i];
        let list = |vs: &[usize]| vs.iter().map(|&v| name(v)).collect::<Vec<_>>().join(",");
        s.push_str(&format!(
            "  op {i:2} {what:34.34} {:12} [{:>9},{:>9}) work {:7} reads ({}) writes ({})\n",
            ex(o.exec),
            o.start,
            o.end,
            fo.work,
            list(&fo.reads),
            list(&fo.writes)
        ));
    }
    for (v, stays) in mp.map.stays.iter().enumerate() {
        let st: Vec<String> = stays
            .iter()
            .map(|y| format!("{} [{},{})", at(y.at), y.from, y.to))
            .collect();
        s.push_str(&format!(
            "  value {:14} {:7} B stays {}\n",
            name(v),
            mp.flow.values[v].bytes,
            st.join(" ; ")
        ));
    }
    for mv in &mp.map.moves {
        s.push_str(&format!(
            "  move {:14} {} -> {} [{},{})\n",
            name(mv.value),
            at(mv.from),
            at(mv.to),
            mv.start,
            mv.end
        ));
    }
    s
}

fn show(
    src: &str,
    profile: &str,
    results: fn(&mapal_backend_llvm::TargetProfile, &Machine) -> PlaceAt,
) -> String {
    let ir = lower(src);
    let p = resolve_profile(profile).unwrap();
    let m = machine_of(p).unwrap();
    let mut out = format!("=== {profile}\n");
    for (f, def) in ir.funcs() {
        if def.name.contains(':') {
            continue;
        }
        match map_in(&ir, f, p, home_of(p, &m), results(p, &m)) {
            Ok(mp) => {
                assert_eq!(check(&mp.flow, &m, &mp.map), vec![]);
                assert_eq!(check_ends(&mp.flow, &m, &mp.map, &mp.ends), vec![]);
                out.push_str(&render(&ir, f, &mp, &m));
            }
            Err(w) => out.push_str(&format!("fn {}: no map: {w:?}\n", def.name)),
        }
    }
    out
}

#[test]
fn the_map_of_fir_on_the_host_and_on_an_rtx_5080() {
    let src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/fir.mapal"),
    )
    .unwrap();
    let host = show(&src, "native", home_of);
    // On the GPU machine the results may stay on the device, or come home.
    let gpu = show(&src, "rtx-5080", device_of);
    let gpu_home = show(&src, "rtx-5080", home_of);
    eprintln!("{host}\n{gpu}\n--- the strict ends on rtx-5080:\n{gpu_home}");
    assert!(host.contains("op "), "{host}");
    assert!(gpu.contains("op "), "{gpu}");
}

// ---------------------------------------------------------------------------
// Clock fences: no map runs work on the wrong side of a clock read.
// ---------------------------------------------------------------------------

/// The ends of the fence tests: the inputs and the results at home.
fn fence_ends(mach: &Mach) -> (PlaceAt, PlaceAt) {
    let h = home_of(mach.profile, &mach.machine);
    (h, h)
}

/// The maps `place` finds for `plan` on `mach` at several seeds (seed 0 is
/// the cost-driven choice; the others pick workers at random, so the maps
/// spread work over executors the way a placer that parallelizes would).
fn seeded_maps(
    plan: &FlowPlan,
    mach: &Mach,
    seeds: u64,
) -> Vec<(mapal_place::map::Flow, mapal_place::Map)> {
    let (inputs, results) = fence_ends(mach);
    let (flow, _) = flow_of(plan);
    let mut ends = mapal_place::Ends::at(&flow, inputs);
    ends.results = vec![results; ends.results.len()];
    let clock = FactClock {
        bound: Bound::Value,
    };
    (0..seeds)
        .map(|seed| {
            let map = mapal_place::place(&flow, &mach.machine, &ends, &clock, seed)
                .unwrap_or_else(|| panic!("{}: no map at seed {seed}", mach.name));
            (flow.clone(), map)
        })
        .collect()
}

/// The fences one map keeps: every step of `plan` against every clock read of
/// it. A read `r` of epoch `k` (`k` reads before it) is the `k + 1`-th: the
/// steps of epochs up to `k` end at or before it starts; the steps of later
/// epochs start at or after it ends. A loop that holds clock reads is those
/// reads (it is no side of one it holds). The number of pairs checked, or
/// the first that is on the wrong side.
fn sides(plan: &FlowPlan, map: &mapal_place::Map) -> Result<usize, String> {
    let mut n = 0;
    for (r, rs) in plan.steps.iter().enumerate() {
        for k in rs.epoch..rs.epoch + rs.clocks {
            let at = map.ops[r];
            for (i, s) in plan.steps.iter().enumerate() {
                if i == r || (s.epoch <= k && k < s.epoch + s.clocks) {
                    continue;
                }
                let o = map.ops[i];
                n += 1;
                if s.epoch <= k && o.end > at.start {
                    return Err(format!(
                        "step {i} (epoch {}) ends at {} after the read {r} (the {}-th) starts at {}",
                        s.epoch,
                        o.end,
                        k + 1,
                        at.start
                    ));
                }
                if s.epoch > k && o.start < at.end {
                    return Err(format!(
                        "step {i} (epoch {}) starts at {} before the read {r} (the {}-th) ends at {}",
                        s.epoch,
                        o.start,
                        k + 1,
                        at.end
                    ));
                }
            }
        }
    }
    Ok(n)
}

/// Placement seeds a fence test draws.
const SEEDS: u64 = 6;

/// The reviewer's program: `c` and `d` are made after the first clock read
/// and before the second.
const TIMED: &str = "
fn main() {
    64 -> iota -> i;
    i -> map { t -> t + 1 } -> a;
    a -> map { t -> t * 2 } -> b;
    () -> time -> t0;
    b -> map { t -> t - 1 } -> c;
    c -> map { t -> t + 3 } -> d;
    () -> time -> t1;
    d[0] -> println;
    t1 - t0 -> println;
}
";

#[test]
fn work_between_two_clock_reads_runs_between_them_in_every_map() {
    let ir = lower(TIMED);
    let (f, _) = ir.funcs().find(|(_, d)| d.name == "main").expect("main");
    let plan = ir.flow_plan(f);
    let named = |n: &str| {
        let steps: Vec<usize> = plan
            .steps
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.writes
                    .iter()
                    .any(|&w| ir.object(plan.values[w].object).unwrap().name.as_deref() == Some(n))
            })
            .map(|(i, _)| i)
            .collect();
        assert_eq!(steps.len(), 1, "the one step making {n}: {steps:?}");
        steps[0]
    };
    let clocks: Vec<usize> = plan
        .steps
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            matches!(s.kind, FlowKind::Morphism(m)
            if ir.morphism(m).unwrap().op == Operation::TimeMs)
        })
        .map(|(i, _)| i)
        .collect();
    assert_eq!(clocks.len(), 2, "two clock reads");
    let (c, d) = (named("c"), named("d"));
    for mach in machines() {
        for (flow, map) in seeded_maps(&plan, mach, SEEDS) {
            assert_eq!(check(&flow, &mach.machine, &map), vec![], "{}", mach.name);
            let (first, second) = (map.ops[clocks[0]], map.ops[clocks[1]]);
            assert!(
                map.ops[c].start >= first.end,
                "{}: c starts at {} before the first read ends at {}",
                mach.name,
                map.ops[c].start,
                first.end
            );
            assert!(
                second.start >= map.ops[d].end,
                "{}: the second read starts at {} before d ends at {}",
                mach.name,
                second.start,
                map.ops[d].end
            );
            assert!(sides(&plan, &map).unwrap_or_else(|e| panic!("{}: {e}", mach.name)) > 0);
        }
    }
}

#[test]
fn every_map_of_the_clock_reading_family_keeps_every_step_on_its_side() {
    let (_, items) = families()
        .into_iter()
        .find(|(n, _)| *n == "clock-calls")
        .expect("the clock-calls family");
    assert!(!items.is_empty());
    let progs: Vec<Prog> = items
        .into_iter()
        .enumerate()
        .map(|(index, item)| Prog {
            family: "clock-calls".into(),
            index,
            item,
        })
        .collect();
    let per: Vec<(usize, usize, Vec<String>)> = testgen::par_check(&progs, |_, p| {
        let (mut checked, mut maps, mut fails) = (0, 0, Vec::new());
        for (how, ir) in builds(&p.item) {
            for (f, def) in ir.funcs() {
                let plan = ir.flow_plan(f);
                if !plan.steps.iter().any(|s| s.clocks > 0) {
                    continue;
                }
                for mach in machines() {
                    let what = format!("#{} {how} fn {} on {}", p.index, def.name, mach.name);
                    for (_, map) in seeded_maps(&plan, mach, SEEDS) {
                        maps += 1;
                        match sides(&plan, &map) {
                            Ok(n) => checked += n,
                            Err(e) => fails.push(format!("{what}: {e}")),
                        }
                    }
                }
            }
        }
        (checked, maps, fails)
    });
    let checked: usize = per.iter().map(|p| p.0).sum();
    let maps: usize = per.iter().map(|p| p.1).sum();
    let fails: Vec<&String> = per.iter().flat_map(|p| &p.2).collect();
    eprintln!(
        "{maps} maps of clock-reading functions, {checked} step/read pairs checked, {} failures",
        fails.len()
    );
    assert!(checked > 0, "no fence checked");
    assert!(
        fails.is_empty(),
        "{} failures, e.g. {:?}",
        fails.len(),
        &fails[..fails.len().min(3)]
    );
}
