//! The runtime archive a test links against, under a name no build removes.
//!
//! Every `cargo build -p mapal-rt` — fresh ones too — puts `target/<profile>/libmapal_rt.a` in place again by
//! removing the name and linking it to the built artifact. A test harness runs that build before it links, and
//! under nextest every test is a process of its own, so one test's build makes the archive vanish for a moment
//! under another test's linker (`ld: library '…/libmapal_rt.a' not found`: two tests of 2,209 on a macOS CI run,
//! 2026-12-06; the cause of the earlier intermittent `mapal test` failure there).
//!
//! [`stable`] gives the same bytes under a second name of the same file, keyed by the artifact's length and build
//! time, in a directory beside it that cargo does not touch. Not reproduced on Linux (0 misses in 9 million looks
//! beside 40 builds: the link there is in place at once); the macOS log is the evidence. Included by path from the harnesses that link programs
//! (`#[path = "…/mapal-rt/tests/common/rt_archive.rs"] mod rt_archive;`).

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// A name for the archive at `uplifted` that stays: a hard link (a copy where links are not possible) made once per
/// build of the archive. Waits while `uplifted` is momentarily absent; panics if it never appears.
pub fn stable(uplifted: &Path) -> PathBuf {
    let dir = uplifted
        .parent()
        .expect("the archive has a directory")
        .join("mapal-rt-stable");
    std::fs::create_dir_all(&dir).expect("the stable directory can be made");
    for _ in 0..600 {
        if let Ok(md) = std::fs::metadata(uplifted) {
            let built = md
                .modified()
                .ok()
                .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            let dst = dir.join(format!("libmapal_rt-{}-{built}.a", md.len()));
            if dst.exists() {
                return dst;
            }
            // Where cargo puts the archive in place by copying, the name exists while its bytes are still being
            // written: take it only once two looks a moment apart agree.
            std::thread::sleep(Duration::from_millis(15));
            let settled = std::fs::metadata(uplifted).is_ok_and(|again| {
                again.len() == md.len() && again.modified().ok() == md.modified().ok()
            });
            if !settled {
                continue;
            }
            // Under a private name first, then renamed: the stable name appears whole or not at all.
            let tmp = dir.join(format!(".{}-{}-{built}.tmp", std::process::id(), md.len()));
            let made =
                std::fs::hard_link(uplifted, &tmp).is_ok() || std::fs::copy(uplifted, &tmp).is_ok();
            if made {
                let _ = std::fs::rename(&tmp, &dst);
                if dst.exists() {
                    prune(&dir, &dst);
                    return dst;
                }
            }
            let _ = std::fs::remove_file(&tmp);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("{} did not appear", uplifted.display());
}

/// Names of earlier builds, a day or more old: nothing running links against them.
fn prune(dir: &Path, keep: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        let old = e
            .metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > Duration::from_secs(24 * 3600));
        if p != keep && old {
            let _ = std::fs::remove_file(&p);
        }
    }
}
