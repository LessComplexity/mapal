//! mojo-gaps `stream-regs`: a streamed FFMA unit's loops are unrolled as
//! planned so the operands they keep in flight fit the cap its declared
//! residency leaves a thread (`Gpu::reg_cap`). Over generated attention
//! programs (`testgen::FlashProg`, widened to the model-scale head widths
//! `d`, `c` ∈ {64, 128}, where the cap binds, and 16), at several forced geometries
//! and the rule's: where `opt`, `llc` and `ptxas` are installed, every
//! streamed kernel assembles without a spill and within the planned count
//! (`sregs`); its OFF arm declares no unroll.

use super::*;

/// The tools the check runs, `None` where one is missing.
fn tools() -> Option<[String; 3]> {
    let find = |t: &str, also: &str| {
        [t.to_string(), format!("{also}/{t}")]
            .into_iter()
            .find(|c| {
                std::process::Command::new(c)
                    .arg("--version")
                    .output()
                    .is_ok_and(|o| o.status.success())
            })
    };
    Some([
        find("opt", "/usr/bin")?,
        find("llc", "/usr/bin")?,
        find("ptxas", "/opt/cuda/bin")?,
    ])
}

/// `ptxas -v` of a device module: per kernel `(registers, spilled bytes)`.
fn assemble(tools: &[String; 3], dev: &str, tag: &str) -> Vec<(String, u64, u64)> {
    let dir = std::env::temp_dir().join(format!("mapal-stream-regs-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ll = dir.join("m.ll");
    std::fs::write(&ll, dev).unwrap();
    let mattr = dev
        .lines()
        .find(|l| l.starts_with("; mapal.ptx "))
        .and_then(|l| l.split_whitespace().find_map(|f| f.strip_prefix("mattr=")))
        .map(|m| format!("-mattr={m}"));
    let run = |cmd: &str, args: &[&str]| {
        let o = std::process::Command::new(cmd).args(args).output().unwrap();
        assert!(
            o.status.success(),
            "{cmd}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        String::from_utf8_lossy(&o.stderr).to_string()
    };
    let (opt, ptx) = (dir.join("m.opt.ll"), dir.join("m.ptx"));
    run(
        &tools[0],
        &[
            "-O3",
            ll.to_str().unwrap(),
            "-S",
            "-o",
            opt.to_str().unwrap(),
        ],
    );
    let mut args = vec!["-O3", "-mcpu=sm_120", "-nvptx-fma-level=0"];
    if let Some(m) = &mattr {
        args.push(m);
    }
    args.extend([opt.to_str().unwrap(), "-o", ptx.to_str().unwrap()]);
    run(&tools[1], &args);
    let log = run(
        &tools[2],
        &[
            "-arch=sm_120",
            "-v",
            ptx.to_str().unwrap(),
            "-o",
            "/dev/null",
        ],
    );
    let _ = std::fs::remove_dir_all(&dir);
    let mut out = Vec::new();
    let mut cur: Option<(String, u64)> = None;
    for l in log.lines() {
        if let Some(k) = l.split("Function properties for ").nth(1) {
            cur = Some((k.trim().to_string(), 0));
        } else if let (Some((_, sp)), Some(x)) =
            (cur.as_mut(), l.split(" bytes spill stores").next())
            && l.contains("bytes spill stores")
        {
            *sp = x.rsplit(',').next().unwrap().trim().parse().unwrap();
        } else if let (Some((k, sp)), Some(r)) = (cur.clone(), l.split("Used ").nth(1)) {
            let regs = r.split_whitespace().next().unwrap().parse().unwrap();
            out.push((k, regs, sp));
            cur = None;
        }
    }
    out
}

#[test]
fn stream_regs_fit_their_residency() {
    let Some(tools) = tools() else {
        return;
    };
    // `MAPAL_STREAM_REGS_SEED` (one byte) draws another set of programs
    // (the slack was sized on the default deterministic one).
    let mut runner = match std::env::var("MAPAL_STREAM_REGS_SEED")
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
    {
        Some(b) => TestRunner::new_with_rng(
            proptest::test_runner::Config::default(),
            proptest::test_runner::TestRng::from_seed(
                proptest::test_runner::RngAlgorithm::ChaCha,
                &[b; 32],
            ),
        ),
        None => TestRunner::deterministic(),
    };
    let progs: Vec<testgen::FlashProg> = std::iter::repeat_with(|| {
        testgen::flash_strategy()
            .new_tree(&mut runner)
            .unwrap()
            .current()
    })
    .filter(|p| p.form == 0 && !p.half && p.n >= 4)
    .take(36)
    .enumerate()
    .map(|(i, mut p)| {
        // The model-scale widths, where the window in flight meets the cap,
        // and a narrow one, where it does not.
        p.d = [64, 128, 16][i % 3];
        p.c = [128, 64, 16][i / 3 % 3];
        p
    })
    .collect();
    let results = testgen::par_check(&progs, |i, p| {
        let src = testgen::flash_src(p);
        let ir = lower(&src);
        let mut out: Vec<(&'static str, u64)> = vec![("programs", 1)];
        let b = [8u64, 4, 2, 1]
            .into_iter()
            .find(|b| p.n.is_multiple_of(*b))
            .unwrap();
        // And the model-scale decode's pick (`b4xkb32:rt1g32t128`): its
        // shared memory leaves one or two blocks an SM, so the cap is a
        // thread's whole file and the consumer's window unrolls whole.
        let decode = p.n.is_multiple_of(4).then_some((4, 32, 1, 0, 128));
        let forced = [
            None,
            Some((b, 16, 0, 0, 0)),
            Some((b, 32, 0, 0, 0)),
            Some((b, 64, 1, 0, 0)),
            decode,
        ];
        for (j, force) in forced
            .into_iter()
            .enumerate()
            .filter(|(j, f)| *j == 0 || f.is_some())
        {
            let on = emission(&ir, force, &[]);
            let lines = stream_lines(&on);
            if lines.is_empty() {
                continue;
            }
            let dev = on.device.as_deref().unwrap();
            let got = assemble(&tools, dev, &format!("{i}-{j}"));
            for l in &lines {
                let k = field(l, "kernel");
                let sregs: u64 = field(l, "sregs").parse().unwrap();
                let unroll = field(l, "unroll");
                let Some((_, regs, spill)) = got.iter().find(|g| g.0 == k) else {
                    panic!("#{i}: {k} not assembled\n{src}");
                };
                assert_eq!(*spill, 0, "#{i} {l}: spilled\n{src}");
                assert!(
                    *regs <= sregs,
                    "#{i} {l}: {regs} registers over the planned {sregs}\n{src}"
                );
                out.push(("streamed", 1));
                let (up, uc) = unroll.split_once('x').unwrap();
                let (up, uc): (u64, u64) = (up.parse().unwrap(), uc.parse().unwrap());
                out.push(("planned", u64::from(uc > 0)));
                let kb: u64 = field(l, "stream")
                    .split(':')
                    .next()
                    .and_then(|x| x.split("xkb").nth(1))
                    .and_then(|x| x.parse().ok())
                    .unwrap_or(0);
                out.push(("window cut", u64::from(uc > 0 && uc < kb / 4)));
                out.push(("whole window", u64::from(uc > 0 && uc == kb / 4)));
                out.push(("producer cut", u64::from(up == 1 || up == 2)));
                out.push(("d=128", u64::from(p.d == 128)));
            }
            // OFF: LLVM's unroll, no planned count.
            let off = emission(&ir, force, &["stream-regs"]);
            for l in stream_lines(&off) {
                assert_eq!(field(&l, "unroll"), "0x0", "{l}");
                out.push(("off unplanned", 1));
            }
        }
        out
    });
    let mut c = std::collections::BTreeMap::<&str, u64>::new();
    for r in results.into_iter().flatten() {
        *c.entry(r.0).or_default() += r.1;
    }
    eprintln!("stream-regs generated: {c:?}");
    for key in [
        "programs",
        "streamed",
        "planned",
        "window cut",
        "whole window",
        "producer cut",
        "d=128",
        "off unplanned",
    ] {
        assert!(c.get(key).copied().unwrap_or(0) > 0, "{key}: {c:?}");
    }
}
