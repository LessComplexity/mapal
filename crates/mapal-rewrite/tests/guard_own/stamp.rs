//! ADR-0053 step 2b — the arm stamp: an unused line written in a guard arm
//! runs only when its arm is taken (the user's rule, 2026-12-04: arm
//! membership is lexical), on every walk — raw, rewritten, statically folded
//! then rewritten — through each rewrite that changed a dataflow-only
//! attribution in step 1 (ADR-0053 D7): `Inline` of a callee that ignores its
//! argument, `ConstFold`'s `x * 0`, `LiftLoops` of a dead loop, a loop whose
//! body site holds an unused line (lifted), the static fold of a decided
//! guard, a value match's later arm. Each probe runs twice: its arm not
//! taken (no trap, the other arm's value) and taken (the line runs on match:
//! it traps, as L1414's warning says).

use super::*;

/// The run-time `one` the probes build their arguments from (no
/// compile-time evaluation folds them).
const ONE: &str = "fn main() {
    -> time -> t;
    (t >= 0.0) -> {
        -true-> 1;
        -false-> 0;
    } -> one;
";

/// `fns` then a `main` printing `call` (its arguments scaled by `one`).
fn prog(fns: &str, call: &str) -> String {
    format!("{fns}\n{ONE}    {call} -> println;\n}}\n")
}

/// Every walk traps (the arm the line is written in is taken).
fn taken_traps(src: &str) {
    for (arm, ir) in arms(src) {
        assert!(validate(&ir).is_empty(), "{arm}: {:?}", validate(&ir));
        let r = run(&ir, BUDGET);
        assert!(
            matches!(r.outcome, Outcome::Trapped(_)),
            "{arm}: {:?}, want a trap\n{src}",
            r.outcome
        );
    }
}

/// `f(c, d, e)` whose true arm holds `lines` (unused) before `value`; the
/// false arm gives 7.
fn arm_with(lines: &str, value: &str) -> String {
    format!(
        "fn f(c: bool, d: i32, e: i32) -> i32 {{
    c -> {{
        -true-> {{
            {lines}
            {value}
        }}
        -false-> 7;
    }} -> ret;
}}
"
    )
}

/// The probes: (name, the functions, the call whose arm is not taken, the
/// call whose arm is taken and traps).
fn probes() -> Vec<(&'static str, String, &'static str, &'static str)> {
    let hdiv = "fn hdiv(x: i32, y: i32) -> i32 {
    10 / y
}
";
    vec![
        // A line reading nothing the arm computes (Q2's shape: L1414's
        // warning, the line runs on match).
        (
            "outer_only",
            arm_with("10 / e -> u;", "d + 1"),
            "(one == 0, one, 0 * one) -> f",
            "(one == 1, one, 0 * one) -> f",
        ),
        // `Inline` of a callee ignoring its first argument cuts the line's
        // dataflow link to the arm (`q`): the stamp keeps it.
        (
            "inline_ignores",
            format!(
                "{hdiv}\n{}",
                arm_with("100 / d -> q;\n(q, e) -> hdiv -> u;", "q * 2")
            ),
            "(one == 0, one, 0 * one) -> f",
            "(one == 1, one, 0 * one) -> f",
        ),
        // `ConstFold`'s `x * 0` turns the divisor into a constant the arm
        // does not compute.
        (
            "times_zero",
            arm_with("100 / d -> q;\nq * 0 -> z;\n10 / (z + e) -> u;", "q"),
            "(one == 0, one, 0 * one) -> f",
            "(one == 1, one, 0 * one) -> f",
        ),
        // A dead loop in the arm (`LiftLoops` lifts it into a fold).
        (
            "dead_loop",
            arm_with(
                "mut i: i32 <- 0;
            mut s: i32 <- 0;
            loop {
                (i < 3) -> {
                    -true-> {
                        s + 100 / e -> s;
                        i + 1 -> i;
                        -> loop;
                    }
                    -false-> s -> u;
                }
            }",
                "d",
            ),
            "(one == 0, one, 0 * one) -> f",
            "(one == 1, one, 0 * one) -> f",
        ),
        // A dead nested guard: only its taken arm runs, only when the
        // enclosing arm is taken.
        (
            "dead_guard",
            arm_with(
                "(d > 0) -> {
                -true-> 10 / e;
                -false-> 0;
            } -> u;",
                "d",
            ),
            "(one == 0, one, 0 * one) -> f",
            "(one == 1, one, 0 * one) -> f",
        ),
        // A value match: the second case's line runs only when the first
        // case fails and the second holds.
        (
            "value_match",
            "fn f(s: i32, d: i32, e: i32) -> i32 {
    s -> {
        -1-> d;
        -2-> {
            10 / e -> u;
            d + 2
        }
        -_-> 9;
    } -> ret;
}
"
            .to_string(),
            "(3 * one, one, 0 * one) -> f",
            "(2 * one, one, 0 * one) -> f",
        ),
        // A loop whose body site's arm holds an unused line reading a
        // loop-invariant value (`LiftLoops`: the line goes into the body with
        // its site).
        (
            "body_site",
            "fn f(c: bool, d: i32, e: i32) -> i32 {
    mut k: i32 <- 0;
    mut s: i32 <- 0;
    loop {
        (k < 3) -> {
            -true-> {
                (c && k == 1) -> {
                    -true-> {
                        10 / e -> u;
                        d
                    }
                    -false-> 1;
                } -> w;
                s + w -> s;
                k + 1 -> k;
                -> loop;
            }
            -false-> s -> t;
        }
    }
    t
}
"
            .to_string(),
            "(one == 0, one, 0 * one) -> f",
            "(one == 1, one, 0 * one) -> f",
        ),
    ]
}

/// Each probe: its arm not taken gives the other arm's value on every
/// walk, and taken it traps on every walk (the unused line runs on match).
#[test]
fn unused_arm_lines_run_only_with_their_arm() {
    for (name, fns, untaken_call, taken_call) in probes() {
        let quiet = prog(&fns, untaken_call);
        let r = run(&lower(&quiet), BUDGET);
        assert!(
            matches!(r.outcome, Outcome::Done(_)),
            "{name}: {:?}",
            r.outcome
        );
        let want = r.output.clone();
        untaken(&quiet, &want);
        taken_traps(&prog(&fns, taken_call));
    }
}

/// The lowering stamps every line of an arm with it (nested arms as a path,
/// outermost first) and each guard's `Phi` with its site; lines outside
/// every arm carry none. A value match's later case carries the earlier
/// sites' false arms.
#[test]
fn the_lowering_stamps_each_line_with_its_arms() {
    let src = "fn f(c: bool, s: i32, d: i32) -> i32 {
    d + 1 -> pre;
    c -> {
        -true-> {
            10 / d -> u;
            s -> {
                -1-> pre;
                -2-> {
                    20 / d -> w;
                    pre * 2
                }
                -_-> 3;
            }
        }
        -false-> 7;
    } -> ret;
}

fn main() {
    (true, 2, 1) -> f -> println;
}
";
    let ir = lower(src);
    let f = func(&ir, "f");
    let w = |name: &str, op: fn(&Operation) -> bool| writer(&ir, f, name, op);
    let add = |op: &Operation| matches!(op, Operation::Add);
    assert!(ir.arm_at(w("pre", add)).is_empty());
    let u = ir.arm_at(w("u", is_div)).to_vec();
    let w2 = ir.arm_at(w("w", is_div)).to_vec();
    assert_eq!(u.len(), 1);
    assert_eq!(u[0].arm, 0);
    // `w`: the outer true arm, the first case's false arm, the second's true.
    assert_eq!(w2.len(), 3, "{w2:?}");
    assert_eq!(w2[0], u[0]);
    assert_eq!((w2[1].arm, w2[2].arm), (1, 0));
    // Every `Phi` closes a site, each a different one; the outer's is `u`'s.
    let mut closed: Vec<u32> = ir
        .topo_order(f)
        .into_iter()
        .filter(|&m| ir.morphism(m).unwrap().op == Operation::Phi)
        .map(|m| {
            ir.guard_site(m)
                .expect("a lowered guard's Phi closes a site")
        })
        .collect();
    assert_eq!(closed.len(), 3);
    assert!(closed.contains(&u[0].site) && closed.contains(&w2[2].site));
    closed.sort_unstable();
    closed.dedup();
    assert_eq!(closed.len(), 3);
    // `arm_lines`: both unused divisions are the outer true arm's lines;
    // `w` the second case's too.
    let lines = ir.arm_lines(f);
    let outer = ir
        .topo_order(f)
        .into_iter()
        .find(|&m| ir.guard_site(m) == Some(u[0].site))
        .unwrap();
    assert!(lines[outer].dead[0].contains(&w("u", is_div)));
    assert!(lines[outer].dead[0].contains(&w("w", is_div)));
    assert!(lines[outer].dead[1].is_empty());
}

/// The transitive work of arm `k` of the site closing `phi` (its own list,
/// the own lists of the sites nested in it).
fn arm_closure(sites: &[GuardSite], phi: MorphismId, k: usize) -> Vec<MorphismId> {
    let mut out: Vec<MorphismId> = Vec::new();
    let site = sites.iter().find(|s| s.phi == phi).expect("a site");
    let mut stack: Vec<MorphismId> = [&site.on_true.own, &site.on_false.own][k].clone();
    while let Some(m) = stack.pop() {
        if out.contains(&m) {
            continue;
        }
        out.push(m);
        if let Some(n) = sites.iter().find(|s| s.phi == m) {
            stack.extend(n.on_true.own.iter().chain(&n.on_false.own));
        }
    }
    out
}

/// Every rewrite carries the stamp: after `rewrite` (inlining `f` into
/// `main` renames its sites in `main`'s copy; `LiftLoops` moves a body
/// site's lines into the lifted body) and after the static fold, every
/// stamped division names arms some `Phi` of its function still closes,
/// and lies in the transitive work of each.
#[test]
fn rewrites_carry_the_stamp() {
    for (name, fns, untaken_call, _) in probes() {
        let src = prog(&fns, untaken_call);
        for (arm, ir) in arms(&src) {
            let mut divisions = 0;
            for (f, def) in ir.funcs() {
                let sites = ir.guard_plan(f);
                for &m in &def.morphisms {
                    if ir.morphism(m).unwrap().op != Operation::Div || ir.arm_at(m).is_empty() {
                        continue;
                    }
                    divisions += 1;
                    for key in ir.arm_at(m) {
                        let phi = def
                            .morphisms
                            .iter()
                            .copied()
                            .find(|&p| ir.guard_site(p) == Some(key.site))
                            .unwrap_or_else(|| panic!("{name}/{arm}: no Phi closes {key:?}"));
                        assert!(
                            arm_closure(&sites, phi, usize::from(key.arm)).contains(&m),
                            "{name}/{arm}: {m:?} left arm {key:?}"
                        );
                    }
                }
            }
            assert!(
                divisions > 0 || name == "dead_loop",
                "{name}/{arm}: no stamped division"
            );
        }
    }
}

/// A layer loop (`R-UN` unrolls it: a per-trip view of an invariant array
/// of records) whose body site's arm holds an unused line reading a
/// loop-invariant value: each unrolled trip copies the line into its own
/// copy of the arm (the replay renames the trip's sites), never once
/// outside the trips. `at`: the layer whose arm is taken (2: none).
fn layers(at: i32) -> String {
    format!(
        "2 -> layer_count;
4 -> width;

type Layer {{ weight: [f32; width], bias: f32 }}

fn step(x: [f32; width], stack: [Layer; layer_count], z: i32) -> [f32; width] {{
    mut h: [f32; width] <- x;
    mut layer: i32 <- 0;
    loop {{
        (layer < layer_count) -> {{
            -true-> {{
                width -> iota -> map {{
                    i -> h[i] * stack[layer].weight[i] + stack[layer].bias
                }} -> h2;
                (layer == {at}) -> {{
                    -true-> {{
                        10 / z -> u;
                        h2
                    }}
                    -false-> h2;
                }} -> h;
                layer + 1 -> layer;
                -> loop;
            }}
            -false-> h -> ret;
        }}
    }}
}}

{ONE}    layer_count -> iota -> map {{
        l ->
        width -> iota -> map {{
            i -> (l * 3 + i) % 7 - 3 -> widen<f32>
        }} -> w;
        l -> widen<f32> -> b;
        Layer {{
            weight: w,
            bias: b,
        }} -> made;
        made
    }} -> stack;
    width -> iota -> map {{
        i -> i -> widen<f32>
    }} -> x0;
    (x0, stack, 0 * one) -> step -> y;
    y[1] -> println;
}}
"
    )
}

#[test]
fn an_unrolled_trip_copies_its_arms_unused_line() {
    let quiet = layers(2);
    let rw = mapal_rewrite::rewrite(lower(&quiet)).ir;
    assert!(
        rw.funcs().all(|(f, _)| rw.loop_structure(f).is_empty()),
        "the layer loop unrolls"
    );
    let r = run(&lower(&quiet), BUDGET);
    assert!(matches!(r.outcome, Outcome::Done(_)), "{:?}", r.outcome);
    untaken(&quiet, &r.output);
    taken_traps(&layers(1));
}

/// The static fold decides a guard whose condition is known before the run
/// (`deadtrap_sem`, step 1 review): its untaken arm's unused line goes with
/// it, and its taken arm's line still runs — at compile time it is part of
/// the guard's evaluation, so where it would trap (here: it reads a value
/// only the run knows) the guard stays for the run.
#[test]
fn a_decided_guard_takes_its_arms_lines_along() {
    let sem = "fn main() {
    0 -> z;
    (z > 0) -> {
        -true-> {
            10 / z -> q;
            1
        }
        -false-> 2;
    } -> r;
    r -> println;
}
";
    untaken(sem, "2\n");
    let taken = format!(
        "{ONE}    0 -> z;
    (z >= 0) -> {{
        -true-> {{
            10 / (one - 1) -> q;
            1
        }}
        -false-> 2;
    }} -> r;
    r -> println;
}}
"
    );
    taken_traps(&taken);
}

/// CSE: an unused line merges only within its arm. The two arms of one
/// site compute `x + x`; the false arm's is read by an unused division.
/// Merged into the true arm's copy (which only that arm fires), the false
/// arm's division would read a value its walk never wrote.
#[test]
fn twin_unused_lines_of_two_arms_stay_apart() {
    let fns = "fn f(c: bool, x: i32, z: i32) -> i32 {
    c -> {
        -true-> {
            x + x -> a;
            1
        }
        -false-> {
            x + x -> b;
            z / b -> w;
            2
        }
    } -> ret;
}
";
    untaken(&prog(fns, "(one == 0, one, one) -> f"), "2\n");
    taken_traps(&prog(fns, "(one == 0, 0 * one, one) -> f"));
}

/// Second review of step 2b: twin unused lines in the two arms of one site
/// (`testgen::twin_probes` — a pack, a helper call's argument pack, a
/// nested guard `ConstFold` decides, an unused pack with a live twin). CSE
/// merged the false arm's pack into the true arm's, which only that arm
/// fires: the rewritten graph read it unwritten. Every walk, untaken (the
/// other arm's value) and taken (the arm's unused line traps).
#[test]
fn twin_unused_packs_and_calls_stay_in_their_arm() {
    for p in testgen::twin_probes() {
        untaken(&testgen::trip_prog(&p.fns, p.quiet), p.want);
        let taken = testgen::trip_prog(&p.fns, p.taken);
        match p.taken_want {
            Some(w) => untaken(&taken, w),
            None => taken_traps(&taken),
        }
    }
}

/// `f(z)`: three trips summing the counter, `pre` written before the loop's
/// routing guard, `jump` in its jump arm and `exit` in its exit arm.
fn routing(pre: &str, jump: &str, exit: &str) -> String {
    format!(
        "fn f(z: i32) -> i32 {{
    mut k: i32 <- 0;
    mut s: i32 <- 0;
    loop {{
        {pre}
        (k < 3) -> {{
            -true-> {{
                {jump}
                s + k -> s;
                k + 1 -> k;
                -> loop;
            }}
            -false-> {{
                {exit}
                s -> ret;
            }}
        }}
    }}
}}
"
    )
}

/// Second review of step 2b: an unused line in a loop's routing arm (the
/// routing guard is no `Phi` site, so the stamp is not what places it) runs
/// on its own arm's trips only — a jump arm's on the trips that continue
/// (not the exit trip), an exit arm's once, on the exit trip (deferred
/// after the loop), never on a continuing trip; a line before the routing
/// guard read only by the exit arm's line likewise. Each division traps on
/// exactly one trip (`z` = 1): on a trip its arm runs, every walk traps;
/// on a trip its arm does not, every walk prints 3.
#[test]
fn routing_arm_lines_run_on_their_arm_s_trips() {
    let cases = [
        // The jump arm: `k == 2` continues, `k == 3` exits.
        (routing("", "10 / (k - 2 * z) -> u;", ""), None),
        (routing("", "10 / (k - 3 * z) -> u;", ""), Some("3\n")),
        // The exit arm: `k == 0` continues, `k == 3` exits.
        (routing("", "", "10 / (k * z) -> u;"), Some("3\n")),
        (routing("", "", "10 / (k - 3 * z) -> u;"), None),
        // Before the routing guard, read only by the exit arm's line.
        (routing("k * z - 1 -> b;", "", "10 / b -> u;"), Some("3\n")),
        (routing("k * z - 3 -> b;", "", "10 / b -> u;"), None),
    ];
    for (fns, want) in cases {
        let src = prog(&fns, "one -> f");
        match want {
            Some(w) => untaken(&src, w),
            None => taken_traps(&src),
        }
    }
}
