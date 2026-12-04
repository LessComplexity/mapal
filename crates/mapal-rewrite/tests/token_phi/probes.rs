//! The step-2 review's probe shapes under the interpreter: raw, under each
//! rewrite pass alone and the full rewrite. An arm's dead line reading a
//! value no ancestor of the `Phi` writes (p3: written after the guard; p4a /
//! p4b: a loop's result the program prints later, its `LoopEnter` deferred)
//! read it before its write until `topo_order` placed a token `Phi` after its
//! arms' inputs; p5 (a print in an arm's loop before a trapping loop the
//! condition waits for) traps first, as the oracle does. And the shapes the
//! generated property found: a dead guard on an arm's clock in a loop body
//! fires with the arm (`enclosed`); a loop reading the result of a loop
//! entered after it (no guard needed) read it before its write, raw, and
//! `Inline` / `Dce` could not replay it. And the second round's (q2, q2f,
//! q2g, q4): an arm's dead line in a loop body reading a body value only
//! dead lines read, or the carried state, read it unwritten or the last
//! trip's (a trap missed) until `loop_plan`'s decide cone followed the gate;
//! an arm input written after a later clock tripped the clock fence's check.

use super::phase_shapes::{
    dead_guard_on_the_next_state, dead_line_on_the_next_state, gate_input_after_a_later_clock,
    shared_body_value,
};
use super::shapes::{
    arm_loop_before_a_trap, dead_guard_in_a_loop_body, dead_guard_on_a_loop_result,
    dead_sum_with_a_read, written_after_the_guard,
};
use super::*;

/// `ir` under the interpreter, raw and rewritten: each run's outcome for
/// each `(x, want)`.
fn runs(name: &str, build: impl Fn() -> CategoryIr, cases: &[(i32, EOut)]) {
    let mut arms = vec![("raw".to_string(), build())];
    for &pass in PASSES {
        arms.push((format!("{pass:?}"), rewrite_with(build(), &[pass]).ir));
    }
    arms.push(("full".to_string(), rewrite(build()).ir));
    for (arm, ir) in &arms {
        let v = validate(ir);
        assert!(v.is_empty(), "{name}/{arm}: {v:?}");
        facts_hold(ir, &format!("{name}/{arm}"));
        for (x, want) in cases {
            assert_eq!(&outcome(ir, *x), want, "{name}/{arm} x={x}");
        }
    }
}

#[test]
fn a_dead_line_reading_a_value_written_after_the_guard_runs() {
    let seven = EOut::Done("7\n".into());
    runs(
        "p3",
        written_after_the_guard,
        &[(1, seven.clone()), (9, seven.clone()), (-1, seven)],
    );
}

#[test]
fn a_dead_guard_reading_a_deferred_loops_result_runs() {
    let three = EOut::Done("3\n".into());
    runs(
        "p4a",
        dead_guard_on_a_loop_result,
        &[(1, three.clone()), (-1, three)],
    );
}

#[test]
fn a_dead_sum_of_a_read_and_a_deferred_loops_result_runs() {
    let path =
        std::env::temp_dir().join(format!("mapal-effect-arms-p4b-{}.bin", std::process::id()));
    let bytes: Vec<u8> = [5i32, 6].iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    let p = path.to_str().unwrap().to_string();
    let three = EOut::Done("3\n".into());
    runs(
        "p4b",
        || dead_sum_with_a_read(&p),
        &[(1, three.clone()), (-1, three)],
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_print_in_an_arms_loop_follows_a_trap_before_its_phi() {
    runs(
        "p5",
        arm_loop_before_a_trap,
        &[(1, EOut::Trap), (-1, EOut::Trap)],
    );
}

#[test]
fn a_dead_guard_on_an_arms_clock_in_a_loop_body_runs() {
    runs(
        "loop-body",
        dead_guard_in_a_loop_body,
        &[(0, EOut::Done("9\n".into()))],
    );
}

/// `s1`; `s2` from `s1` (its `LoopEnter` waits for `s1`'s loop); a loop whose
/// entry state is ready at once and whose jump arm prints `s2`. No guard: the
/// deferred `LoopEnter`s ran first-ready-first, so the printing loop ran
/// before `s2` was written.
#[test]
fn a_loop_reading_a_loop_entered_after_it_runs() {
    use testgen::{EStmt::*, EVal, EffectProg};
    let p = EffectProg {
        main: vec![
            Sum {
                trips: 3,
                trap: None,
            },
            Sum {
                trips: 2,
                trap: None,
            },
            Loop {
                trips: 2,
                body: vec![],
                jump: Some(vec![Print(EVal::S)]),
                carry: None,
            },
        ],
        helper: vec![],
        args: vec![1],
    };
    assert_eq!(p.expect(1), EOut::Done("4\n".into()));
    runs("later-loop", || p.build(), &[(1, EOut::Done("4\n".into()))]);
}

/// The generated program that found it (#600 of 3000, reduced): the loop is
/// an arm's, its jump arm calls the helper on `s2`; replay builds the loop at
/// its merge, so `Inline` and `Dce` met `s2` unmapped.
#[test]
fn an_arms_loop_reading_a_loop_entered_after_it_replays() {
    use testgen::{ECond, EStmt::*, EVal, EffectProg};
    let inner = Guard {
        cond: ECond::Gt(-1),
        on_true: vec![Loop {
            trips: 1,
            body: vec![],
            jump: Some(vec![Call(EVal::S)]),
            carry: None,
        }],
        on_false: None,
    };
    let p = EffectProg {
        main: vec![
            Sum {
                trips: 3,
                trap: Some(3),
            },
            Sum {
                trips: 1,
                trap: None,
            },
            Guard {
                cond: ECond::S(-2),
                on_true: vec![inner],
                on_false: None,
            },
        ],
        helper: vec![],
        args: vec![1, -1],
    };
    let cases: Vec<(i32, EOut)> = p
        .args
        .iter()
        .map(|&x| (x as i32, p.expect(x as i32)))
        .collect();
    runs("arm-later-loop", || p.build(), &cases);
}

/// A temporary `[i32; 2]` file holding `[5, 6]`, removed on drop.
struct Two(std::path::PathBuf);

impl Two {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "mapal-effect-arms-{tag}-{}.bin",
            std::process::id()
        ));
        let bytes: Vec<u8> = [5i32, 6].iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();
        Two(path)
    }

    fn path(&self) -> String {
        self.0.to_str().unwrap().to_string()
    }
}

impl Drop for Two {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn q2_a_body_value_only_dead_arm_lines_read_is_written_first() {
    runs(
        "q2-loop",
        || shared_body_value(true),
        &[(1, EOut::Done("0\n1\n2\n9\n".into()))],
    );
    runs(
        "q2-flat",
        || shared_body_value(false),
        &[
            (1, EOut::Done("1\n9\n".into())),
            (-1, EOut::Done("-1\n9\n".into())),
        ],
    );
}

/// Trip 1 divides by `s2 - 1 = 0`: the arm traps, as its flat twin at `x =
/// 1` does (the stale `s2`, 0, divided by -1 and the run was `Done`).
#[test]
fn q2f_a_dead_guard_on_the_carried_state_traps_on_its_trip() {
    runs(
        "q2f-loop",
        || dead_guard_on_the_next_state(true),
        &[(1, EOut::Trap)],
    );
    runs(
        "q2f-flat",
        || dead_guard_on_the_next_state(false),
        &[
            (1, EOut::Trap),
            (2, EOut::Done("2\n9\n".into())),
            (-1, EOut::Done("-1\n9\n".into())),
        ],
    );
}

#[test]
fn q2g_a_dead_line_on_the_carried_state_traps_on_its_trip() {
    let file = Two::new("q2g");
    let p = file.path();
    runs(
        "q2g-loop",
        || dead_line_on_the_next_state(true, &p),
        &[(1, EOut::Trap)],
    );
    runs(
        "q2g-flat",
        || dead_line_on_the_next_state(false, &p),
        &[(1, EOut::Trap), (2, EOut::Done("2\n9\n".into()))],
    );
}

#[test]
fn q4_an_arms_input_written_after_a_later_clock_runs() {
    let seven = EOut::Done("7\n".into());
    runs(
        "q4-flat",
        || gate_input_after_a_later_clock(false),
        &[(1, seven.clone()), (9, seven.clone()), (-1, seven)],
    );
    runs(
        "q4-loop",
        || gate_input_after_a_later_clock(true),
        &[(1, EOut::Done("0\n1\n2\n9\n".into()))],
    );
}
