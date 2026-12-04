//! `guard_plan` over token `Phi`s: G2 seeding, `effects`, gating.

use super::*;
use mapal_ir::Operation as Op;

/// Every print of `f` is in exactly the arms' transitive work it is written
/// in: `want[k]` the prints (by position in `prints`) of the first token
/// site's arm `k`.
fn arm_prints(ir: &CategoryIr, f: FuncId) -> [Vec<usize>; 2] {
    let ps = prints(ir, f);
    let site = token_sites(ir, f).last().cloned().expect("a token site");
    let mut out: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    for (k, own) in [&site.on_true.own, &site.on_false.own]
        .into_iter()
        .enumerate()
    {
        let w = transitive(ir, f, own);
        out[k] = ps
            .iter()
            .enumerate()
            .filter(|(_, m)| w.contains(m))
            .map(|(i, _)| i)
            .collect();
    }
    out
}

#[test]
fn print_arms_are_gated_and_act() {
    let ir = print_arms();
    clean(&ir);
    let f = main_of(&ir);
    let sites = token_sites(&ir, f);
    assert_eq!(sites.len(), 1);
    let s = &sites[0];
    assert!(s.gated() && s.on_true.effects && s.on_false.effects);
    // prints: 1 (true arm), 0 (false arm), 9 (after the guard).
    assert_eq!(arm_prints(&ir, f), [vec![0], vec![1]]);
}

#[test]
fn a_missing_case_passes_the_token_and_is_gated() {
    let ir = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let a = fx.print_lit(t, 1);
        let j = fx.phi(a, t, c);
        fx.print_lit(j, 9)
    })
    .unwrap();
    clean(&ir);
    let f = main_of(&ir);
    let s = &token_sites(&ir, f)[0];
    assert!(s.gated());
    assert_eq!(
        s.on_false.own,
        vec![s.on_false.edge],
        "nothing happens on false"
    );
    assert_eq!(arm_prints(&ir, f), [vec![0], vec![]]);
}

#[test]
fn a_clock_and_its_dead_milliseconds_are_the_arms() {
    // `-true-> { -> time -> t; }` with `t` unused: the lowering's dead
    // `Proj 1` would leave `TimeMs` with an unowned consumer — G2 seeds it.
    let ir = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let p = fx.clock(t);
        let a = fx.proj(p, 0);
        let _ms = fx.proj(p, 1);
        let j = fx.phi(a, t, c);
        fx.print_lit(j, 9)
    })
    .unwrap();
    clean(&ir);
    let f = main_of(&ir);
    let s = &token_sites(&ir, f)[0];
    let clock = ops(&ir, f, |op| *op == Op::TimeMs)[0];
    let dead = ir.out_edges(target(&ir, clock)).to_vec();
    assert!(s.on_true.own.contains(&clock), "the clock is the arm's");
    for d in dead {
        assert!(s.on_true.own.contains(&d), "its projections too");
    }
    assert!(s.gated() && s.on_true.effects);
}

#[test]
fn a_read_and_what_it_feeds_are_the_arms() {
    let ir = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let p = fx.read(t, "/nonexistent/effect-arms.bin");
        let a = fx.proj(p, 0);
        let arr = fx.proj(p, 1);
        let l = fx.loc();
        let zero = fx.lit(0);
        let e = fx
            .fb
            .index(arr, zero, mapal_ir::Dest::Fresh(None), l)
            .unwrap();
        let a = fx.print(a, e);
        let j = fx.phi(a, t, c);
        fx.print_lit(j, 9)
    })
    .unwrap();
    clean(&ir);
    let f = main_of(&ir);
    let s = &token_sites(&ir, f)[0];
    let read = ops(&ir, f, |op| *op == Op::Read)[0];
    let index = ops(&ir, f, |op| *op == Op::Index)[0];
    assert!(s.on_true.own.contains(&read) && s.on_true.own.contains(&index));
}

#[test]
fn nested_sites_inherit_effects_and_are_enclosed() {
    // x > 0 → { "a"; x > 5 → { "b" } else { "c" }; "d" } else { "e" }
    let ir = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let a = fx.print_lit(t, 1);
        let c2 = fx.cmp(Op::Gt, x, 5);
        let b = fx.print_lit(a, 2);
        let cc = fx.print_lit(a, 3);
        let j2 = fx.phi(b, cc, c2);
        let d = fx.print_lit(j2, 4);
        let e = fx.print_lit(t, 5);
        let j = fx.phi(d, e, c);
        fx.print_lit(j, 9)
    })
    .unwrap();
    clean(&ir);
    let f = main_of(&ir);
    let sites = token_sites(&ir, f);
    assert_eq!(sites.len(), 2, "nested first");
    let (inner, outer) = (&sites[0], &sites[1]);
    assert!(inner.gated() && inner.enclosed);
    assert!(
        outer.on_true.own.contains(&inner.phi),
        "the inner Phi is the arm's"
    );
    // prints 1 ("a") and 4 ("d") stay in the outer arm's own list — the G1
    // hoist does not take a seed out of it; 2 and 3 are the inner site's.
    let ps = prints(&ir, f);
    assert!(outer.on_true.own.contains(&ps[0]) && outer.on_true.own.contains(&ps[3]));
    assert!(inner.on_true.own.contains(&ps[1]) && inner.on_false.own.contains(&ps[2]));
    assert_eq!(arm_prints(&ir, f), [vec![0, 1, 2, 3], vec![4]]);
}

#[test]
fn a_value_match_forks_three_ways() {
    // x == 0 → "a" | x == 1 → "b" | _ → "c": one fork, three consumers.
    let ir = program(None, |fx, t, x, _| {
        let c0 = fx.cmp(Op::Eq, x, 0);
        let c1 = fx.cmp(Op::Eq, x, 1);
        let a = fx.print_lit(t, 1);
        let b = fx.print_lit(t, 2);
        let c = fx.print_lit(t, 3);
        let j1 = fx.phi(b, c, c1);
        let j0 = fx.phi(a, j1, c0);
        fx.print_lit(j0, 9)
    })
    .unwrap();
    clean(&ir);
    let f = main_of(&ir);
    let sites = token_sites(&ir, f);
    assert!(sites.iter().all(GuardSite::gated));
    assert_eq!(arm_prints(&ir, f), [vec![0], vec![1, 2]]);
}

#[test]
fn guards_in_a_loop_body_and_its_jump_arm() {
    // Three trips: `i == 1 → "a"` before the routing (every trip), and in
    // the jump arm `i == 0 → "b" else "c"` (the routing fork has three
    // token consumers: two arm walks and the exit route).
    let ir = program(None, |fx, t, _x, _| {
        let body = |fx: &mut Fx<'_>, t, i| {
            let c = fx.cmp(Op::Eq, i, 1);
            let a = fx.print_lit(t, 1);
            fx.phi(a, t, c)
        };
        let jump = |fx: &mut Fx<'_>, t, i| {
            let c = fx.cmp(Op::Eq, i, 0);
            let b = fx.print_lit(t, 2);
            let cc = fx.print_lit(t, 3);
            fx.phi(b, cc, c)
        };
        let out = fx.counted(t, 3, &body, Some(&jump));
        fx.print_lit(out, 9)
    })
    .unwrap();
    clean(&ir);
    let f = main_of(&ir);
    let sites = token_sites(&ir, f);
    assert_eq!(sites.len(), 2);
    let ps = prints(&ir, f);
    for s in &sites {
        assert!(s.gated() && !s.enclosed);
        let w: Vec<MorphismId> = s
            .on_true
            .own
            .iter()
            .chain(&s.on_false.own)
            .copied()
            .collect();
        assert!(ps.iter().filter(|m| w.contains(m)).count() >= 1);
    }
}

#[test]
fn a_loop_in_an_arm_joins_whole() {
    let ir = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let body = |fx: &mut Fx<'_>, t, i| fx.print(t, i);
        let a = fx.counted(t, 2, &body, None);
        let j = fx.phi(a, t, c);
        fx.print_lit(j, 9)
    })
    .unwrap();
    clean(&ir);
    let f = main_of(&ir);
    let s = &token_sites(&ir, f)[0];
    let enter = ops(&ir, f, |op| *op == Op::LoopEnter)[0];
    assert!(
        s.on_true.own.contains(&enter),
        "the handle stands for the loop"
    );
    assert!(s.on_true.effects && s.gated());
    assert_eq!(arm_prints(&ir, f), [vec![0], vec![]]);
}

#[test]
fn an_effectful_call_of_an_outlined_loop_in_an_arm() {
    // `h` holds a loop whose body guards on its counter (an outlined
    // labeled loop's shape, ADR-0052 D5); `main` calls it in one arm.
    let helper = |fx: &mut Fx<'_>, t, x| {
        let body = |fx: &mut Fx<'_>, t, i| {
            let c = fx.cmp(Op::Eq, i, 0);
            let a = fx.print(t, i);
            fx.phi(a, t, c)
        };
        let _ = x;
        fx.counted(t, 2, &body, None)
    };
    let ir = program(Some(&helper), |fx, t, x, h| {
        let c = fx.cmp(Op::Gt, x, 0);
        let a = call(fx, h.unwrap(), t, x);
        let j = fx.phi(a, t, c);
        fx.print_lit(j, 9)
    })
    .unwrap();
    clean(&ir);
    let f = main_of(&ir);
    let s = &token_sites(&ir, f)[0];
    let calls = ops(&ir, f, |op| matches!(op, Op::Call(_)));
    assert!(s.on_true.own.contains(&calls[0]) && s.gated());
    let h = ir.funcs().map(|(g, _)| g).find(|&g| g != f).unwrap();
    assert!(token_sites(&ir, h).iter().all(GuardSite::gated));
}

#[test]
fn a_seed_written_before_its_arms_clock_stays() {
    // `"a"; -> time; "b"` in one arm: the arm's clock puts its `Phi` in a
    // later epoch than "a" (G5), but a seed is the arm's whatever its epoch.
    let ir = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let a = fx.print_lit(t, 1);
        let p = fx.clock(a);
        let a = fx.proj(p, 0);
        let ms = fx.proj(p, 1);
        let a = fx.print(a, ms);
        let j = fx.phi(a, t, c);
        fx.print_lit(j, 9)
    })
    .unwrap();
    clean(&ir);
    let f = main_of(&ir);
    let s = &token_sites(&ir, f)[0];
    let ps = prints(&ir, f);
    assert!(s.on_true.own.contains(&ps[0]) && s.on_true.own.contains(&ps[1]));
    // fence_clocks: the Phi follows its arm's clock; "9" follows the Phi.
    let order = ir.topo_order(f);
    let at = |m: MorphismId| order.iter().position(|&x| x == m).unwrap();
    let clock = ops(&ir, f, |op| *op == Op::TimeMs)[0];
    assert!(at(clock) < at(s.phi) && at(s.phi) < at(ps[2]));
}

/// Step-2 review (p3, p4a, p4b): an arm's dead line may read a value no
/// ancestor of the `Phi` writes — a loop's result the program prints after
/// the guard (its `LoopEnter` deferred until nothing else is ready), a value
/// written after the guard. The arm fires at the `Phi`, so `topo_order`
/// places the `Phi` after every input of its arms' walks (`token_arms`).
#[test]
fn a_token_phi_follows_its_arms_inputs() {
    let shapes = [
        ("p3", written_after_the_guard()),
        ("p4a", dead_guard_on_a_loop_result()),
        ("p4b", dead_sum_with_a_read("/nonexistent/effect-arms.bin")),
    ];
    for (name, ir) in shapes {
        clean(&ir);
        let f = main_of(&ir);
        let order = ir.topo_order(f);
        let at = |m: MorphismId| order.iter().position(|&x| x == m).unwrap();
        let arms = ir.token_arms(f);
        assert_eq!(arms.len(), 1, "{name}");
        for (phi, a) in arms.iter() {
            // An input outside the `Phi`'s dataflow ancestry (`x > 7`, the
            // sum): only the gate orders it first.
            let mut up = vec![ir.morphism(phi).unwrap().source];
            let mut i = 0;
            while i < up.len() {
                for &w in ir.in_edges(up[i]) {
                    let src = ir.morphism(w).unwrap().source;
                    if ir.morphism(w).unwrap().op != Op::LoopBack && !up.contains(&src) {
                        up.push(src);
                    }
                }
                i += 1;
            }
            assert!(
                a.inputs.iter().any(|o| !up.contains(o)),
                "{name}: every input is an ancestor of the Phi"
            );
            for &o in &a.inputs {
                for &w in ir.in_edges(o) {
                    assert!(at(w) < at(phi), "{name}: input {o:?} written after the Phi");
                }
            }
            // Every arm's work reads only what is written before the `Phi`
            // or by the arm itself (`guard_plan`'s debug check, from outside).
            let s = ir.guard_plan(f).into_iter().find(|s| s.phi == phi).unwrap();
            for own in [&s.on_true.own, &s.on_false.own] {
                let work = transitive(&ir, f, own);
                for &m in &work {
                    for &w in ir.in_edges(ir.morphism(m).unwrap().source) {
                        assert!(
                            work.contains(&w) || at(w) < at(phi),
                            "{name}: arm work {m:?} reads {w:?}, after the Phi"
                        );
                    }
                }
            }
        }
    }
    // The sum's exit precedes the `Phi` (its `LoopEnter` would not).
    let ir = dead_guard_on_a_loop_result();
    let f = main_of(&ir);
    let order = ir.topo_order(f);
    let exit = ops(&ir, f, |op| *op == Op::LoopExit)[0];
    let phi = token_sites(&ir, f)[0].phi;
    let at = |m: MorphismId| order.iter().position(|&x| x == m).unwrap();
    assert!(at(exit) < at(phi));
}

/// Null by construction: a function without a token `Phi` has no
/// `token_arms`, so its `topo_order` gains no gate.
#[test]
fn a_function_without_a_token_phi_has_no_token_arms() {
    let ir = program(None, |fx, t, x, _| {
        let c = fx.cmp(Op::Gt, x, 0);
        let one = fx.lit(1);
        let two = fx.lit(2);
        let v = fx.phi(one, two, c);
        let s = sum_loop(fx, None, 3, None);
        let t = fx.print(t, s);
        fx.print(t, v)
    })
    .unwrap();
    assert!(ir.token_arms(main_of(&ir)).is_empty());
}

/// `topo_order`, no guard (found by the generated property): `s1`; `s2` from
/// `s1`; a loop whose entry state is ready at once and whose body prints
/// `s2`. A deferred loop is entered once what its loop reads from outside is
/// complete, so the printing loop follows `s2`'s exit — first-ready-first, it
/// ran before `s2` was written.
#[test]
fn a_loop_is_entered_after_the_loops_it_reads() {
    let ir = program(None, |fx, t, _x, _| {
        let s1 = sum_loop(fx, None, 3, None);
        let s2 = sum_loop(fx, Some(s1), 2, None);
        let body = |fx: &mut Fx<'_>, t, _i| fx.print(t, s2);
        fx.counted(t, 2, &body, None)
    })
    .unwrap();
    clean(&ir);
    let f = main_of(&ir);
    let order = ir.topo_order(f);
    let at = |m: MorphismId| order.iter().position(|&x| x == m).unwrap();
    let enters = ops(&ir, f, |op| *op == Op::LoopEnter);
    let printing = enters
        .iter()
        .copied()
        .find(|&e| ty_contains_token(&ir.object(target(&ir, e)).unwrap().ty))
        .expect("the printing loop");
    let exits: Vec<MorphismId> = ops(&ir, f, |op| *op == Op::LoopExit)
        .into_iter()
        .filter(|&e| !ty_contains_token(&ir.object(target(&ir, e)).unwrap().ty))
        .collect();
    assert_eq!(exits.len(), 2, "the two sums");
    for e in exits {
        assert!(
            at(e) < at(printing),
            "a sum's exit after the loop that reads it"
        );
    }
}

/// A pure guard among an arm's G2 seeds (on its clock reading) is enclosed:
/// only the arm runs its `Phi`, and in a loop body its eager arms would be in
/// no cone of the loop (found by the generated property; the interpreter
/// read its slots unwritten: `mapal-rewrite` `token_phi/probes.rs`).
#[test]
fn a_guard_on_an_arms_clock_is_enclosed() {
    let ir = dead_guard_in_a_loop_body();
    clean(&ir);
    let f = main_of(&ir);
    let seeds: Vec<MorphismId> = ir
        .token_arms(f)
        .values()
        .flat_map(|a| a.work.iter().flatten().copied())
        .collect();
    let sites = ir.guard_plan(f);
    let dead = sites
        .iter()
        .find(|s| {
            let t = ir.morphism(s.phi).unwrap().target;
            !ty_contains_token(&ir.object(t).unwrap().ty)
        })
        .expect("the dead pure guard");
    assert!(seeds.contains(&dead.phi), "its Phi is a G2 seed");
    assert!(dead.enclosed && dead.gated(), "it fires with the arm");
}
