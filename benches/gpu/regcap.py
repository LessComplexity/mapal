#!/usr/bin/env python3
"""stream-regs: the register cap ptxas sets a thread at a declared residency, probed.

For each `.maxntid T` x `.minnctapersm N` (T * N within the SM's threads) a kernel holding 240 live floats is
assembled by `ptxas -v`; its `Used R registers` is the cap (the kernel needs 245, so R is min(cap, 248)).
`Gpu::reg_cap` (crates/backends/llvm/src/profile/plan.rs) must print the same: the register file split over
the warp schedulers (`regs_per_sm / schedulers` each), the busiest one's warps (`ceil(N * warps(T) / schedulers)`),
whole allocation units (`reg_alloc_unit` registers a warp). The table is the unit test
`profile::tests::gpu_costs::reg_cap_is_ptxas_cap` (sm_120, ptxas 13.5).

usage: regcap.py [sm_120] [ptxas]  -> "T N regs" lines
"""
import os
import re
import subprocess
import sys
import tempfile

SM = sys.argv[1] if len(sys.argv) > 1 else 'sm_120'
PTXAS = sys.argv[2] if len(sys.argv) > 2 else 'ptxas'
LIVE = 240


def kernel(t, n):
    """A kernel whose `LIVE` loaded floats are all live at once (a reversed dot product)."""
    lines = ['.version 8.7', f'.target {SM}', '.address_size 64',
             f'.visible .entry k(.param .u64 p) .maxntid {t} .minnctapersm {n} {{',
             f'  .reg .f32 %f<{2 * LIVE + 4}>;', '  .reg .b64 %rd<4>;',
             '  ld.param.u64 %rd1, [p];', '  cvta.to.global.u64 %rd2, %rd1;']
    lines += [f'  ld.global.volatile.f32 %f{i}, [%rd2+{4 * i}];' for i in range(LIVE)]
    lines.append(f'  mov.f32 %f{LIVE}, 0f00000000;')
    lines += [f'  fma.rn.f32 %f{LIVE}, %f{i}, %f{LIVE - 1 - i}, %f{LIVE};' for i in range(LIVE)]
    lines += [f'  st.global.f32 [%rd2], %f{LIVE};', '  ret;', '}']
    return '\n'.join(lines) + '\n'


def main():
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, 'k.ptx')
        for t in (32, 64, 96, 128, 192, 256, 384, 512):
            for n in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12):
                if t * n > 1536:
                    continue
                open(src, 'w').write(kernel(t, n))
                out = subprocess.run([PTXAS, f'-arch={SM}', '-v', src, '-o', os.devnull],
                                     capture_output=True, text=True).stderr
                m = re.search(r'Used (\d+) registers', out)
                print(t, n, m.group(1) if m else '?')


if __name__ == '__main__':
    main()
