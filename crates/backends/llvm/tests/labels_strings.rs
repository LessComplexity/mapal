//! Labeled blocks and jumps (ADR-0012) and string-literal guard arms through
//! the CPU backend: each program's native stdout (raw IR and `rewrite`d, the
//! exact face, `-O2`) is the interpreter's. The user's snippets, a nest whose
//! inner loops jump to outer labels (outlined into their own functions, the
//! printing one threading the token — the bare token when it reads only
//! call-site constants; one overwriting a `mut` read after it lifted to a fold
//! whose every trip overwrites its accumulator), loops ending an exit arm (run
//! after their loop, the token through both), and generated programs
//! (`testgen::label_prog_strategy`, `testgen::str_guard_prog_strategy`). String
//! equality compiles to a `memcmp` over the literals' globals when nothing
//! folds it first (raw IR, `static` off).

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use mapal_backend_llvm::{EmitOpts, emit_detailed};
use mapal_interp::{Outcome, run};
use mapal_ir::CategoryIr;
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::TestRunner;

mod emu;
#[path = "../../../mapal-rewrite/tests/testgen/mod.rs"]
mod testgen;

fn lower(src: &str) -> CategoryIr {
    let po = mapal_syntax::parse(src);
    assert!(
        po.diagnostics.is_empty(),
        "parse: {:?}\n{src}",
        po.diagnostics
    );
    mapal_lower::lower(src, &po.program).unwrap_or_else(|d| panic!("lower: {d:?}\n{src}"))
}

fn interp(ir: &CategoryIr, src: &str) -> String {
    let r = run(ir, 2_000_000_000);
    assert!(
        matches!(r.outcome, Outcome::Done(_)),
        "{:?}\n{src}",
        r.outcome
    );
    r.output
}

fn host_text(ir: &CategoryIr) -> String {
    let opts = EmitOpts {
        host: "generic",
        target: "generic",
        ..EmitOpts::exact()
    };
    emit_detailed(ir, &opts).expect("emits").text
}

/// The host program compiled at `-O2` and run; its stdout.
fn native(clang: &str, ll: &str) -> String {
    let dir = tempfile::tempdir().unwrap();
    let (llp, exe) = (dir.path().join("p.ll"), dir.path().join("p"));
    std::fs::write(&llp, ll).unwrap();
    let ok = {
        let _slot = emu::slot();
        Command::new(clang)
            .args(["-O2", "-Wno-override-module"])
            .arg(&llp)
            .arg(emu::rt_lib())
            .args(["-lm", "-o"])
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    };
    assert!(ok, "clang failed");
    let _slot = emu::slot();
    let mut child = Command::new(&exe)
        .env("MAPAL_PAR", "2")
        .env("MAPAL_SPIN", "0")
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let start = Instant::now();
    while child.try_wait().unwrap().is_none() {
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "native run timed out"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{}", out.status);
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// `src` natively, raw and rewritten, against the interpreter (and `want`
/// when given). The raw host text.
fn parity(clang: &str, src: &str, want: Option<&str>) -> String {
    let raw = lower(src);
    let expect = interp(&raw, src);
    if let Some(w) = want {
        assert_eq!(expect, w, "oracle\n{src}");
    }
    let text = host_text(&raw);
    assert_eq!(native(clang, &text), expect, "raw\n{src}");
    let rewritten = mapal_rewrite::rewrite(lower(src)).ir;
    assert_eq!(interp(&rewritten, src), expect, "rewritten oracle\n{src}");
    assert_eq!(
        native(clang, &host_text(&rewritten)),
        expect,
        "rewritten\n{src}"
    );
    text
}

/// The user's string guard: `"a"` takes its arm.
const STRING_GUARD: &str = "fn main() {
    \"a\" -> s;
    s -> {
        -\"a\"-> 10;
        -_-> 20;
    } -> r;
    r -> println;
}
";

/// The user's labeled loop (`count()` written as Core's `() -> count`).
const LABELED: &str = "fn count() -> i32 {
    mut k: i32 <- 0;
    :outer {
        (k < 3) -> {
            -true-> {
                k + 1 -> k;
                -> :outer;
            }
            -false-> k -> ret;
        }
    }
}

fn main() {
    () -> count -> println;
}
";

/// Three levels; the innermost prints and both inner levels exit by jumping
/// to the label around them.
const NEST: &str = "fn grid(n: i32) -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut k: i32 <- 0;
    mut acc: i32 <- 0;
    :plane {
        (i < n) -> {
            -true-> {
                0 -> j;
                :row {
                    (j < n) -> {
                        -true-> {
                            0 -> k;
                            :cell {
                                (k < n) -> {
                                    -true-> {
                                        acc * 7 + i * 100 + j * 10 + k -> acc;
                                        acc % 1000003 -> acc;
                                        k -> println;
                                        k + 1 -> k;
                                        -> :cell;
                                    }
                                    -false-> {
                                        j + 1 -> j;
                                        -> :row;
                                    }
                                }
                            }
                        }
                        -false-> {
                            i + 1 -> i;
                            -> :plane;
                        }
                    }
                }
            }
            -false-> acc -> ret;
        }
    }
}

fn main() {
    2 -> grid -> println;
}
";

/// Swapped routing arms (exit on `-true->`, `j >= n` / `k == 2`), an exit arm
/// reading a body local, and a skip-level jump: `:cell` stands in `:row`'s
/// exit arm and leaves to `:plane`, past `:row`.
const SWAPPED: &str = "fn grid(xs: [i32; 4], n: i32) -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut k: i32 <- 0;
    mut acc: i32 <- 0;
    :plane {
        (i < n) -> {
            -true-> {
                0 -> j;
                :row {
                    j * 3 -> t;
                    (j >= n) -> {
                        -false-> {
                            (acc * 5 + xs[j] * (i + 1)) % 1000003 -> acc;
                            j + 1 -> j;
                            -> :row;
                        }
                        -true-> {
                            acc + t -> acc;
                            0 -> k;
                            :cell {
                                (k == 2) -> {
                                    -true-> {
                                        i + 1 -> i;
                                        -> :plane;
                                    }
                                    -_-> {
                                        acc + xs[k] -> acc;
                                        acc -> println;
                                        k + 1 -> k;
                                        -> :cell;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            -false-> acc -> ret;
        }
    }
}

fn main() {
    ([3, 1, 4, 1], 3) -> grid -> println;
}
";

/// An inner loop printing its counter, reading only call-site constants (its
/// counter's reset, the bound): the outlined call takes the bare token.
const BARE_TOKEN_NEST: &str = "fn f(n: i32) -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    :rows {
        (i < n) -> {
            -true-> {
                0 -> j;
                :cols {
                    j -> println;
                    (j < 2) -> {
                        -true-> {
                            j + 1 -> j;
                            -> :cols;
                        }
                        -false-> {
                            i + 1 -> i;
                            -> :rows;
                        }
                    }
                }
            }
            -false-> i -> ret;
        }
    }
}

fn main() {
    2 -> f -> println;
}
";

/// A keyword loop calling an effectful function of no argument (the bare
/// token, on the loop's back route).
const BARE_TOKEN_CALL: &str = "fn p() {
    7 -> println;
}

fn f(n: i32) -> i32 {
    mut i: i32 <- 0;
    loop {
        (i < n) -> {
            -true-> {
                () -> p;
                i + 1 -> i;
                -> loop;
            }
            -false-> i -> ret;
        }
    }
}

fn main() {
    2 -> f -> println;
}
";

/// An inner loop overwriting a `mut` the caller reads after it (`c3 * 2 ->
/// t`, never read in the loop) under a printing outer loop: lifted, a fold
/// whose every trip overwrites its accumulator.
const OVERWRITE_NEST: &str = "fn f(n: i32) -> i32 {
    mut c0: i32 <- 0;
    mut c3: i32 <- 0;
    mut t: i32 <- 0;
    :outer {
        (c0 < n) -> {
            -false-> t -> ret;
            -true-> {
                c0 -> println;
                0 -> c3;
                :cols {
                    (c3 < 2) -> {
                        -true-> {
                            c3 * 2 -> t;
                            c3 + 1 -> c3;
                            -> :cols;
                        }
                        -false-> {
                            c0 + 1 -> c0;
                            -> :outer;
                        }
                    }
                }
            }
        }
    }
}

fn main() {
    2 -> f -> println;
}
";

/// A printing loop whose exit arm prints and ends in a printing loop that
/// returns: the arm, its loop with it, runs after the outer loop.
const EXIT_ARM_LOOP: &str = "fn f(n: i32) -> i32 {
    mut i: i32 <- 0;
    mut j: i32 <- 0;
    mut s: i32 <- 0;
    :a {
        (i < n) -> {
            -true-> {
                i -> println;
                s + i -> s;
                i + 1 -> i;
                -> :a;
            }
            -false-> {
                100 -> println;
                0 -> j;
                :b {
                    (j < 2) -> {
                        -true-> {
                            j + 200 -> println;
                            s * 2 -> s;
                            j + 1 -> j;
                            -> :b;
                        }
                        -false-> s -> ret;
                    }
                }
            }
        }
    }
}

fn main() {
    3 -> f -> println;
}
";

/// A printing loop whose exit arm ends in a pure loop that returns: the token
/// passes the pure loop by and returns with its value.
const PRINT_THEN_PURE: &str = "fn nest() -> i32 {
    mut acc: i32 <- 1;
    mut c0: i32 <- 0;
    mut z: i32 <- 0;
    loop {
        (c0 < 2) -> {
            -false-> {
                0 -> z;
                :tail {
                    (z < 2) -> {
                        -true-> {
                            acc * 7 + z -> acc;
                            z + 1 -> z;
                            -> :tail;
                        }
                        -false-> acc -> ret;
                    }
                }
            }
            -true-> {
                acc + c0 -> acc;
                acc -> println;
                c0 + 1 -> c0;
                -> loop;
            }
        }
    }
}

fn main() {
    () -> nest -> println;
}
";

#[test]
fn snippets_run_natively_as_on_the_interpreter() {
    let Some(clang) = emu::clang() else {
        return;
    };
    let text = parity(&clang, STRING_GUARD, Some("10\n"));
    // Raw IR keeps the equality: a `memcmp` of the two literals.
    assert!(text.contains("call i32 @memcmp("), "{text}");
    parity(&clang, LABELED, Some("3\n"));
    parity(&clang, NEST, None);
    parity(&clang, SWAPPED, None);
    parity(&clang, BARE_TOKEN_NEST, Some("0\n1\n2\n0\n1\n2\n2\n"));
    parity(&clang, BARE_TOKEN_CALL, Some("7\n7\n2\n"));
    parity(&clang, OVERWRITE_NEST, Some("0\n1\n2\n"));
    parity(&clang, EXIT_ARM_LOOP, Some("0\n1\n2\n100\n200\n201\n12\n"));
    parity(&clang, PRINT_THEN_PURE, Some("1\n2\n99\n"));
}

fn programs<T>(strat: impl Strategy<Value = T>, default: usize) -> Vec<T> {
    let n: usize = std::env::var("MAPAL_TESTGEN_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default);
    let mut runner = TestRunner::deterministic();
    (0..n)
        .map(|_| strat.new_tree(&mut runner).unwrap().current())
        .collect()
}

#[test]
fn generated_labeled_nests_run_natively_as_modelled() {
    let Some(clang) = emu::clang() else {
        return;
    };
    let progs = programs(testgen::label_prog_strategy(), 24);
    let [total, nested] = testgen::par_count(&progs, |_, p| {
        let src = p.source();
        parity(&clang, &src, Some(&p.model()));
        [1, usize::from(p.depth() > 1)]
    });
    eprintln!("labels native: {total} programs, {nested} nested");
    assert!(nested > 0);
}

#[test]
fn generated_string_guards_run_natively_as_modelled() {
    let Some(clang) = emu::clang() else {
        return;
    };
    let progs = programs(testgen::str_guard_prog_strategy(), 24);
    let [total] = testgen::par_count(&progs, |_, p| {
        let src = p.source();
        parity(&clang, &src, Some(&p.model()));
        [1]
    });
    eprintln!("string guards native: {total} programs");
}
