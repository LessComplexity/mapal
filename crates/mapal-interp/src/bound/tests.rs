use super::*;

/// A `NaN` part of a value's signed changes leaves its total `NaN` (the
/// max of the positive and negative sums never drops it): the gates see
/// a defect, not a zero bound.
#[test]
fn a_nan_part_leaves_the_total_nan() {
    let mut tape = Tape::default();
    tape.nodes.push(Node {
        m: 1.0,
        flags: NOISY,
        ..BLANK
    });
    tape.nkeys = 2;
    for (key, d) in [(0, 1.0), (1, f64::NAN)] {
        tape.events.push(Event { node: 0, key, d });
    }
    let b = sweep(&tape, 0, &mut Buf::default());
    assert!(b.total.is_nan() && b.past.is_none(), "{b:?}");
    tape.events.pop();
    assert_eq!(sweep(&tape, 0, &mut Buf::default()).total, 1.0);
}

/// A tape node stays 56 bytes (its `ext` index fills the padding): the
/// values past the range and a regrouped fold's terms live in `Tape::exts`,
/// one per past node and one per fold execution, not per node.
#[test]
fn a_node_keeps_its_size() {
    assert!(
        std::mem::size_of::<Node>() <= 56,
        "{}",
        std::mem::size_of::<Node>()
    );
}
