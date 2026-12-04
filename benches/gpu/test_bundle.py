#!/usr/bin/env python3
"""bundle.sh's program selection on stub tools (no emitter, LLVM, CUDA or network). test_harness.py imports
these tests, so `python3 -m unittest benches/gpu/test_harness.py` (tests/targets.py) runs them."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
# A compiler step: its `-o` output, executable and printing one value (an oracle build runs it).
WRITES_O = "#!/bin/bash\nwhile [ \"$1\" != -o ]; do shift; done\nprintf '#!/bin/bash\\necho 42\\n' > \"$2\"\nchmod +x \"$2\"\n"


class BundleTests(unittest.TestCase):
    def test_bundle_builds_programs_never_the_sources_beside_them(self):
        """bundle.sh builds programs only (changed.py `programs`): a program's magnitude oracle (`<stem>_xabs`,
        gen_tiles.py) and the TF32 twin bundle.sh writes into tiles/ (`<stem>_tfsrc`) get no oracle and no build
        of their own, on the first bundle or a rebuild into the same directory."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        t = Path(tmp.name)
        root, out, bin_ = t / "root", t / "out", t / "bin"

        def put(path, body="", exe=False):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body)
            if exe:
                path.chmod(0o755)

        put(root / "benches/gpu/bundle.sh", (HERE / "bundle.sh").read_text())  # its ROOT: two levels up
        put(root / "benches/gpu/gen_tiles.py", "import pathlib, sys\nfor s in ('pt_a_64', 'pt_a_64_xabs', 'px_b_64'):\n"
            "    (pathlib.Path(sys.argv[1]) / f'{s}.mapal').write_text('x -> fold { 0 }\\n')\n")
        put(root / "benches/gpu/cudatool.sh", "#!/bin/bash\n", exe=True)  # the ptxas preflight passes
        put(root / "target/release/examples/run", "#!/bin/bash\necho 42\n", exe=True)  # the interpreter oracle
        for f in ("target/x86_64-unknown-linux-gnu/release/libmapal_rt.a", "crates/mapal-rt/gpu/mapal_gpu.c",
                  "crates/mapal-rt/gpu/mapal_choice.h", "crates/mapal-rt/gpu/mapal_gpu_x.inc",
                  "benches/gpu/tile_bench.cu", "benches/gpu/chain_bench.cu", "benches/gpu/box_run.sh",
                  "benches/gpu/box_profile.sh"):
            put(root / f)
        (out / "cutlass").mkdir(parents=True)  # no clone
        # The emitter: host IR on stdout, a device module where asked (`--device-out`).
        put(bin_ / "emit", "#!/bin/bash\nfor a in \"$@\"; do case $a in --device-out=*) echo '; dev' > "
            "\"${a#--device-out=}\" ;; esac; done\necho \"; host $1\"\n", exe=True)
        for tool in ("clang", "opt", "llc"):
            put(bin_ / tool, WRITES_O, exe=True)
        env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "EMIT": str(bin_ / "emit"), "LLVM": str(bin_),
               "HOST_RUNGS": " ", "KERNEL_RUNGS": " ", "TF32_RUNGS": " "}
        for run in ("first", "rebuild"):
            r = subprocess.run(["bash", str(root / "benches/gpu/bundle.sh"), str(out), "rtx-test:sm_89"], env=env,
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, f"{run}: {r.stdout}{r.stderr}")
        self.assertTrue((out / "tiles/px_b_64_tfsrc.mapal").exists())  # the rebuild saw the TF32 twin in tiles/
        built = sorted(p.name for p in (out / "rtx-test").glob("*.host.o"))
        for program in ("pt_a_64.host.o", "pt_a_64.null.host.o", "px_b_64.host.o", "px_b_64_c.host.o"):
            self.assertIn(program, built)
        self.assertEqual([b for b in built if "_xabs" in b or "_tfsrc" in b], [])
        self.assertEqual(sorted(p.name for p in (out / "tiles").glob("*_xabs*") if p.suffix != ".mapal"), [])
        self.assertFalse((out / "tiles/px_b_64_tfsrc_tfsrc.mapal").exists())


if __name__ == "__main__":
    unittest.main()
