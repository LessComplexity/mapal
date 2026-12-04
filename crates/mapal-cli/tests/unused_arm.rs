//! L1414 is a warning (ADR-0053; the user's decision of 2026-12-04): `mapal
//! run` reports an unused value in a guard arm and runs the program — the
//! line runs when its arm is taken, and only then (here it is not: no trap).

use std::process::Command;

#[test]
fn an_unused_arm_value_warns_and_runs() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("unused.mapal");
    std::fs::write(
        &file,
        "fn f(c: bool, d: i32) -> i32 {
    c -> {
        -true-> {
            100 / d -> q;
            q + 1 -> x;
            q * 2
        }
        -false-> 7;
    } -> ret;
}

fn main() {
    (false, 0) -> f -> println;
}
",
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_mapal"))
        .args(["run", file.to_str().unwrap(), "--interp"])
        .current_dir(dir.path())
        .output()
        .expect("spawn mapal");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "7\n");
    assert!(
        err.contains("warning[L1414]") && err.contains("`x`"),
        "{err}"
    );
}
