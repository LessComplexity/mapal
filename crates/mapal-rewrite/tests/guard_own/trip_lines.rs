//! Review of step 2b (the arm stamp): a guard in a loop body whose condition
//! and values the loop does not move, holding an unused line that reads the
//! trip's state. Dataflow made its `Phi` loop-invariant while the stamp's
//! wait ordered it after the trip's state: the interpreter panicked, the
//! rewrite's replay panicked, compiled code printed 0, and a nested variant
//! exhausted memory. The `Phi` now runs each trip (`loop_plan`'s variant set
//! follows the waits); a loop the arm itself holds is the arm's own work,
//! never a wait (`arm_lines` inputs are what the arm reads from outside);
//! the deferred-loop gate (`loop_inputs`) and a trip's clock fence
//! (`fence_trips`) see the `Phi` in its loop too. Each probe runs on every
//! walk (raw, rewritten, statically folded then rewritten), its arm not
//! taken and taken.

use super::*;
use mapal_ir::ObjectId;

/// Each probe on every walk: untaken, the other arm's value; taken, the
/// line runs each trip (a total one gives its value, a division traps).
#[test]
fn a_site_the_loop_does_not_move_runs_each_trip() {
    for testgen::TripProbe {
        name,
        fns,
        quiet,
        want,
        taken,
        taken_want,
    } in testgen::trip_probes()
    {
        untaken(&testgen::trip_prog(&fns, quiet), want);
        let src = testgen::trip_prog(&fns, taken);
        match taken_want {
            Some(w) => untaken(&src, w),
            None => {
                for (arm, ir) in arms(&src) {
                    assert!(validate(&ir).is_empty(), "{name}/{arm}");
                    let r = run(&ir, BUDGET);
                    assert!(
                        matches!(r.outcome, Outcome::Trapped(_)),
                        "{name}/{arm}: {:?}, want a trap\n{src}",
                        r.outcome
                    );
                }
            }
        }
    }
}

/// The facts: the site's `Phi` (and its triple) is a member of the loop's
/// body in `loop_plan` though dataflow makes it invariant; an outer arm
/// that holds a loop does not wait on the loop's state, and its `Phi` stays
/// out of the loop.
#[test]
fn the_site_s_phi_is_its_loop_s_and_an_outer_arm_s_is_not() {
    let is_phi = |op: &Operation| matches!(op, Operation::Phi);
    let probe = |name: &str| {
        testgen::trip_probes()
            .into_iter()
            .find(|p| p.name == name)
            .expect("a probe")
    };
    let p = probe("trip_division");
    let src = testgen::trip_prog(&p.fns, p.quiet);
    let ir = lower(&src);
    let f = func(&ir, "f");
    let merge = ir.loop_structure(f)[0].merges[0];
    let lp = ir.loop_plan(f, merge).expect("a canonical loop");
    let phi = writer(&ir, f, "w", is_phi);
    let body: Vec<MorphismId> = lp
        .decide_order
        .iter()
        .chain(&lp.advance_order)
        .copied()
        .collect();
    assert!(body.contains(&phi), "the site's Phi runs each trip");
    // The line's input from outside its arm is the trip's state (`k`, a
    // view of the merge).
    let lines = ir.arm_lines(f);
    let reads_trip = lines[phi].inputs.iter().any(|&o| {
        ir.in_edges(o)
            .iter()
            .any(|&m| ir.morphism(m).unwrap().source == merge)
    });
    assert!(reads_trip, "{:?}", lines[phi]);

    let p = probe("arm_holds_the_loop");
    let ir = lower(&testgen::trip_prog(&p.fns, p.quiet));
    let f = func(&ir, "f");
    let merge = ir.loop_structure(f)[0].merges[0];
    let lp = ir.loop_plan(f, merge).expect("a canonical loop");
    let inner = writer(&ir, f, "w", is_phi);
    let outer = ir
        .topo_order(f)
        .into_iter()
        .find(|&m| is_phi(&ir.morphism(m).unwrap().op) && m != inner)
        .expect("the outer Phi");
    let lines = ir.arm_lines(f);
    // `u` is the outer true arm's line too (nested), but what it reads is
    // written in that arm (the loop's state) or a parameter.
    let u = writer(&ir, f, "u", is_div);
    assert!(lines[outer].dead[0].contains(&u));
    let body: Vec<ObjectId> = lp
        .scc_objects
        .iter()
        .copied()
        .chain(
            lp.decide_order
                .iter()
                .chain(&lp.advance_order)
                .map(|&m| ir.morphism(m).unwrap().target),
        )
        .collect();
    assert!(
        lines[outer].inputs.iter().all(|o| !body.contains(o)),
        "the outer Phi waits only on what its arm reads from outside: {:?}",
        lines[outer].inputs
    );
    assert!(
        !lp.decide_order.contains(&outer) && !lp.advance_order.contains(&outer),
        "the outer Phi is not the loop's"
    );
}
