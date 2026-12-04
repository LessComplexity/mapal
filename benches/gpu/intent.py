"""S64 evidence pass — the intent registry: per rung, what the emitted IR must become.

Data only; `evidence.py check` evaluates it. A rung's `on` checks run on a kernel whose plan line lists
it (`; mapal.plan … rungs_on=`), its `off` checks where it is absent or the bundle arm forced it off;
`applies` (or `applies_on` / `applies_off`) gates by what the emitter decided (`plan.*`: kind, face,
geometry, stages, combine). A check is `(label, expression)` over the facts of one kernel:
  plan.*     the emitter's `; mapal.plan` line          ptx.*, ptx.hot.*   PTX counts, whole / hottest loop
  ptxas.*    regs spill_st spill_ld stack static_smem   sass.*, sass.hot.* cuobjdump -sass, whole / hot loop
  occ.*      blocks_per_sm warps_per_sm waves resident_warps_per_sm sms (occ.py, the part's limits)
  remarks.opt.* / remarks.llc.*  opt / llc optimization remarks for the kernel (full_unroll, insns, …)
  launch.*   the stem's `.launch` line (S, combine, reduce)   exec.*  the box's JIT image (regs local smem)
  table.rungs_on  the rung rules' rungs on the part at the kernel's fill and face (`rungs.tsv`), under the bundle arm
`rule=True`: the rung is a decision of the rules' plan — checked on candidate 0 and untabled kernels, not on a
site table's alternatives (per-site-choice D2: `choice-axes` checks what an alternative realized instead).
Host rungs (`host=True`) run once per stem over `host.*` (`; mapal.host`, `mapal_gpu_*` call counts,
`host.obj.*` mnemonics of the host object, `host.remarks.*`) and `dev.*` (kernel kinds).
A missing fact is `n/a`, never a pass. A rung with no static signature says so (`note`) and has no
checks: its evidence is the arm's diff (`evidence.py diff`), not a predicate here.
"""

TILE = "plan.kind == 'tile'"
SCALAR = "plan.kind in ('tile', 'naive')"
ANY = "plan.kind in ('tile', 'naive', 'mma', 'wgmma')"

INTENT = {
    # ---- what every scalar / tensor kernel must keep ------------------------------------------------
    'face-fma': dict(applies=SCALAR + " and plan.face == 'OrderedFma'", on=[
        ('PTX hot loop: fma.rn, no separate mul', 'ptx.hot.fma > 0 and ptx.hot.mul == 0'),
        ('SASS hot loop: FFMA, no FMUL', 'sass.hot.ffma > 0 and sass.hot.fmul == 0')]),
    'face-separate': dict(applies=SCALAR + " and plan.face == 'SeparateMulAdd'", on=[
        ('PTX hot loop: mul.rn + add.rn pairs, no fma', 'ptx.hot.fma == 0 and ptx.hot.mul > 0 and ptx.hot.mul == ptx.hot.add'),
        ('SASS hot loop: FMUL + FADD, never fused by ptxas', 'sass.hot.ffma == 0 and sass.hot.fmul > 0')]),
    # fold-algebra: a scalar tile kernel's step is a `step_algebra` FMA pair (`acc + a·b`, the product read
    # once); where the face contracts it fuses whatever B's lane stride or radix form (`face-fma` then checks the
    # PTX / SASS). The OFF arm (`--no-fma-pairs`) has no static signature here: its evidence is the arm's diff.
    'fma-pairs': dict(applies=SCALAR + " and contract", on=[
        ("a contracting face's scalar tile fuses its step (the step algebra's pair)", "plan.face == 'OrderedFma'")]),
    'face-registers': dict(applies=TILE, on=[
        ('every tm*tn accumulator live across the k loop (SROA kept them in registers)', 'sass.hot.acc >= plan.tm * plan.tn'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0'),
        ('the derived blocks/SM are resident at ptxas registers + smem', 'occ.blocks_per_sm >= plan.blocks_per_sm')]),
    'exec': dict(applies=ANY + " and exec.regs >= 0", on=[
        ('JIT image registers == ptxas -v', 'exec.regs == ptxas.regs'),
        ('JIT image local bytes == ptxas stack frame', 'exec.local == ptxas.stack')]),
    # per-site-choice B5: every kernel a site table names is emitted with its plan line (the evidence joins a
    # measured candidate to its plan by kernel name). Measured (evidence.py `choice_rows`, rows `choice:on`): each
    # stored pick is the argmin of its trial's minima beyond max(3 %, 1 us); AUTO runs launch the stored pick
    # (`op=site … src=wisdom`); AUTO <= RULES x (1 + null) per program and face.
    # per-site-choice D2: an alternative (candidate i >= 1) is a forced flip of the rules' plan, so the rungs that
    # describe the rules' own geometry decision (`rule=True`: arch-rungs, full-tile, grid-share, async-depth,
    # fill-wave, warp-fill, row-fit) are candidate 0's intent; the alternative's is that its launch realized each
    # flip of its `axes=` label (`mod.axes`: sign, rung, realized — async a cp.async panel, kmajor-a a k-major
    # panel, plan-cost a `pick`, else the rung on its plan line). Kernel-text intents (no spill, 128-bit LDS, unroll, …) hold for every
    # candidate.
    'choice-axes': dict(applies='mod.alt == 1', on=[
        ('the alternative realized every flip of its axes', "all(x[2] == (x[0] == '+') for x in mod.axes)")]),
    'choice': dict(applies='mod.cand == 1', on=[
        ('a table candidate has its plan line', 'len(plan) > 0'),
        ('a table candidate is in the module (PTX)', 'len(ptx) > 0')]),
    # half-precision (ADR-0043 D6/D8): a sum of products over a narrow (`bf16` / `f16`) operand — a
    # `tile_plan_narrow` site — loads that operand in its 2-byte format and widens it in registers (a shift for
    # bf16), its FFMA chain the f32 site's. OFF (`--gpu-off=narrow-tile`): no such site (a per-cell map): the arm's
    # diff.
    'narrow-tile': dict(applies="'narrow' in plan", on=[
        ('the narrow operand is loaded in its format in the hot loop: one element (LDG.U16: one thread a cell, a '
         'mixed-radix tile`s digit copies across the lanes) or 16 bytes (LDG.128: a mixed-radix tile`s digit copies '
         'adjacent along `k`, or a thread`s `vec-cells` cells, joined under the operand`s allocation alignment — '
         'an fp8 operand`s element is LDG.U8 — '
         'cross-arch 3a8e654f: the bf16 KV cache`s scores kernel), a 4-element vector (LDG.64, the register-staged '
         'tile; a mixed-radix tile`s k-major `b` copied along its rows, sweep-attention-2 `kmajor-b`), or copied by '
         'cp.async (LDGSTS: `narrow-async`) or a tensor box (UTMALDG: wgmma-16bit`s `wgmma16`)',
         "(sass.hot.ldg16 + sass.hot.get('ldg8', 0) > 0 or plan.get('cells', 1) > 1 and sass.hot.ldg128 > 0) "
         "if plan.kind == 'naive' else sass.get('utmaldg', 0) > 0 if plan.kind == 'wgmma' else "
         "sass.hot.ldg16 + sass.hot.ldg64 + sass.hot.ldg128 > 0 if 'radix' in plan "
         "else sass.ldgsts > 0 if plan.stages >= 2 else sass.hot.ldg64 > 0"),
        ('a narrow panel is register-staged (no cp.async, LDGSTS) unless the tile streams it (`stages` >= 2: '
         'tensor-cores `narrow-async`)', "plan.kind == 'naive' or plan.stages >= 2 or sass.hot.ldgsts == 0"),
        ('the products are f32 (FFMA, or FMUL + FADD on a separate-step face): the widened values exact — or, under '
         'a 16-bit member (`half-tile`), the tensor core`s exact products (HMMA; the warpgroup`s HGMMA, `wgmma16`)',
         "sass.hgmma > 0 if plan.kind == 'wgmma' else sass.hot.ffma + sass.hot.fmul > 0 if plan.kind != 'mma' "
         "else sass.hmma > 0"),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')]),
    'module': dict(applies="plan.kind != 'gen'", on=[
        ('every kernel in the device module is launched by the host', 'mod.launched > 0')]),
    # The site-priced rungs (`row-split`: `row_split_pays`; `wide-fma`: `wide_fma_pays`, open-rules) may be off at a
    # site where the part's rung is on: the table holds the part's side, the plan line the site's. An epilogue
    # group's kernel (`plan.epi`) is drawn under the group's order (`gpu.rs epi_order`): a `tile-post` group's atomic
    # split and stream-K off, any other group's atomic and workspace splits off (sweep-runtime-2 `streamk-epi`) —
    # those may be off where the part has them on (integration 3).
    'arch-rungs': dict(rule=True, applies=ANY, on=[
        ("the kernel's rungs are the rules' at its fill and face (a site-priced rung, or a split an epilogue "
         "group's order takes off, at most off)",
         "set(plan.rungs_on) - ({'row-split', 'wide-fma'} | ({'splitk', 'splitk-atomic', 'streamk'} if plan.get('epi', 0) else set())) == set(table.rungs_on) - ({'row-split', 'wide-fma'} | ({'splitk', 'splitk-atomic', 'streamk'} if plan.get('epi', 0) else set()))"
         " and set(plan.rungs_on) & ({'row-split', 'wide-fma'} | ({'splitk', 'splitk-atomic', 'streamk'} if plan.get('epi', 0) else set())) <= set(table.rungs_on)")],
        off=[('every rung on', 'set(plan.rungs_on) == set(table.rungs_on)')]),
    # ---- FMA tile rungs ------------------------------------------------------------------------------
    'unroll': dict(applies=TILE + ' and plan.bk > 1', on=[
        # tile-efficiency T2: a k-major (f32) trip takes 4 k steps
        ('LLVM fully unrolled the bk-step loop (loop-unroll FullyUnrolled = bk, bk/4 k-major)',
         '(plan.bk // 4 if plan.kmajor == 1 else plan.bk) in remarks.opt.full_unrolls'),
        ('one hot-loop trip holds >= bk k-steps', 'sass.hot.ksteps >= plan.bk')],
        off=[('LLVM did not fully unroll it', 'plan.bk not in remarks.opt.full_unrolls'),
             ('fewer than bk k-steps per trip', 'sass.hot.ksteps < plan.bk')]),
    'prefetch': dict(applies=TILE + ' and plan.stages == 1 and sass.hot.ldg > 0', on=[
        ("the next panel's LDGs are covered by this panel's math", 'sass.hot.ldg_cover_min > 0')],
        off=[('panel LDGs consumed before the math', 'sass.hot.ldg_cover_min <= 0')]),
    'async': dict(applies_on=TILE + ' and plan.stages >= 2', on=[
        ('cp.async + wait_group in PTX', 'ptx.cp_async > 0 and ptx.cp_async_wait > 0'),
        # tile-efficiency T3: one barrier a panel; the stage a rotating i32 counter
        ('one BAR per panel trip', 'sass.hot.bar <= 1'),
        ('no 64-bit stage arithmetic in the loop head (IMAD.WIDE only for global addresses)',
         'sass.hot.imad_wide <= sass.hot.ldg + sass.hot.ldgsts'),
        ('LDGSTS in the hot loop, no register-staged STS', 'sass.hot.ldgsts > 0 and sass.hot.sts == 0')],
        # asyncstage streams through cp.async whatever `async` says (stages > 2 implies it).
        applies_off=TILE + ' and plan.stages < 2', off=[('register staging: no cp.async', 'ptx.cp_async == 0 and sass.ldgsts == 0')]),
    # tile-efficiency T3: tm*tn*bk >= 1024 FFMA per barrier and wait. A cp.async panel below that stays only where
    # register staging is no deeper (then the async-depth OFF arm emits the same kernel); such a row is a finding
    # explained by that arm, never a pass.
    'async-depth': dict(rule=True, applies_on=TILE + ' and plan.stages >= 2 and plan.held == 0', on=[
        ('tm*tn*bk >= 1024 FFMA per barrier', 'plan.tm * plan.tn * plan.bk >= 1024')]),
    'asyncstage': dict(applies_on=TILE + ' and plan.stages > 2', on=[
        ('stages-2 groups left in flight at the wait', 'ptx.wait_n_max == plan.stages - 2'),
        ('LDGSTS', 'sass.ldgsts > 0')]),
    # tile-efficiency T2: `a` k-major (f32), staged by 16-byte copies, its fragments 128-bit along k.
    # per-site-choice A5 / D1: under bank-plan, rows `trow + i*ty` and the bank model's pad make every A access
    # conflict-free where the register rule takes the k-major panel.
    'bank-plan': dict(applies_on=TILE + ' and plan.kmajor == 1', on=[
        ('A fragment LDS and copy writes bank-conflict-free (emitter bank model: degree = ideal)', 'plan.adeg == 1')]),
    'kmajor-a': dict(applies_on=TILE + ' and plan.kmajor == 1', on=[
        ('async: every A copy a 128-bit LDGSTS', 'plan.stages < 2 or sass.hot.ldgsts128 >= plan.ty * plan.tm * plan.bk // 4 '
         '// (plan.tx * plan.ty)'),
        ('register staging: 128-bit STS only', 'plan.stages >= 2 or sass.hot.sts == sass.hot.sts128'),
        ('A fragments: 128-bit LDS only', 'sass.hot.lds == sass.hot.lds128')]),
    # tile-efficiency T4: the plan's LSU count is what ptxas issued (FFMA per LSU within 15 %).
    # per-site-choice D4: SASS shows instructions, not bank replays: the plan's unweighted `lsu_issue`, every kernel.
    'lsu': dict(applies=TILE + ' and plan.lsu_issue > 0 and sass.hot.lsu > 0', on=[
        ('SASS FFMA/LSU = plan tm*tn*bk/lsu_issue (+-15 %)',
         'abs(sass.hot.ffma_per_lsu / (plan.tm * plan.tn * plan.bk / plan.lsu_issue) - 1) <= 0.15')]),
    # tile-efficiency T1: a free-order split kernel keeps the full register tile at >= 4 warps.
    'full-tile': dict(rule=True, applies_on=TILE + " and plan.combine in ('atomic', 'splitk') and 'pick' in plan", on=[
        ('>= 64 accumulators live in the hot loop', 'plan.tm * plan.tn >= 64 and sass.hot.acc >= plan.tm * plan.tn'),
        ('>= 128 threads', 'plan.block >= 128'),
        ('FFMA per LDS >= 16', 'sass.hot.ffma_per_lds >= 16'),
        ('no spill', 'ptxas.spill_st == 0')]),
    'interleave': dict(applies_on=TILE + ' and plan.tm * plan.tn > 1', on=[
        ('128-bit shared fragment loads', 'sass.hot.lds128 > 0')]),
    # The warp-specialized `wgmma` kernel (`ws=1`: `wgmma-ws`, `wgmma16`) declares its one block an SM whatever the
    # rung — its `setmaxnreg` shares are the SM's registers over that block (its geometry, not this rung's).
    'min-blocks': dict(applies="plan.kind in ('tile', 'mma') or plan.kind == 'wgmma' and plan.get('ws') != 1", on=[
        ('.minnctapersm = the derived blocks/SM', 'ptx.minnctapersm == plan.blocks_per_sm'),
        ('ptxas met it without spilling', 'ptxas.spill_st == 0')],
        off=[('no .minnctapersm', 'ptx.minnctapersm == 0')]),
    'warp': dict(applies=TILE, note='lane-to-thread map only: no static SASS signature (diff the arm)'),
    # `fill` (profile.rs gpu_tile_with): shrink the tile until the grid gives every scheduler two warps,
    # down to the floor (tn = one vector, tm = one vector or, under fill-rows, one row).
    'warp-fill': dict(rule=True, applies_on=TILE, on=[
        ('every warp scheduler holds two warps, or the tile is at the fill floor',
         'occ.resident_warps_per_sm >= 8 or (plan.tn <= 4 and plan.tm <= 4)')]),
    'fill-rows': dict(applies=TILE, note='the fill floor one row lower; fires only where the vector floor fails (diff the arm)'),
    # PTX keeps shared addresses 64-bit (ptxas narrows them): the realized index width is SASS's.
    'idx32': dict(applies_on=SCALAR + " and plan.idx == 'i32'", on=[
        ('hot loop: at most one 64-bit address IMAD.WIDE per global access',
         'sass.hot.imad_wide <= sass.hot.ldg + sass.hot.ldgsts')]),
    # NVPTX re-bases a long run of immediate offsets (`[%rd84]`, then `[%rd86+…]`), so a PTX base count
    # does not separate the rung (S64 c/: 3 bases with it ON, 2 with it OFF on the same kernels).
    'affine': dict(applies=TILE, note='one base register per operand: PTX base counts do not separate it (diff the arm)'),
    'pad': dict(applies=TILE, note='bank geometry: no static SASS signature (diff the arm)'),
    'wide-fma': dict(applies_on=TILE + ' and plan.held > 0', on=[
        ('the whole-file tile: its accumulators live in the hot loop', 'sass.hot.acc >= plan.tm * plan.tn'),
        ('ptxas gave the thread what the tile holds', 'ptxas.regs >= plan.held'),
        ('no spill', 'ptxas.spill_st == 0')]),
    'raster': dict(applies=TILE, note='block-id remap: no static SASS signature (diff the arm)'),
    'l2-gate': dict(applies=TILE, note='decides raster: no static SASS signature'),
    'row-fit': dict(rule=True, applies_on=TILE, on=[('the block rows fit the site', 'plan.ty * plan.tm <= plan.rows')]),
    'wave-gate': dict(applies=TILE, note='chooses the kernel kind: no static SASS signature (diff the arm)'),
    'grid-share': dict(rule=True, applies_on=TILE, on=[
        ('residency sized to the grid share', 'plan.blocks_per_sm <= max(1, ceil((plan.ctas if plan.combine == "streamk" '
         'else plan.gx * plan.gy) / occ.sms))')]),
    'panel-regs': dict(applies_on=TILE + ' and plan.stages == 1 and plan.held == 0', on=[
        ('the prefetch panel fits the register file: no spill', 'ptxas.spill_st == 0')]),
    'cell-fill': dict(applies_on=TILE + ' and plan.tm * plan.tn == 1', on=[
        ('one output per thread, staged through shared memory', 'sass.hot.lds > 0')]),
    # ---- fold realizations (ADR-0040 D4) --------------------------------------------------------------
    # plan-cost (design §5): on a part with plan rates the site's fold is the cost model's argmin; the plan line
    # carries the pick, its predicted ns, the runner-up and the scale where it takes over (D3).
    'plan-cost': dict(applies="'pick' in plan", on=[
        ('the plan line carries pick, ns, the runner-up and the crossover', "len(str(plan.ns)) > 0 and len(str(plan.alt)) > 0 and len(str(plan.cross)) > 0"),
        ('the pick is the argmin of the predicted ns', "plan.alt == 'none' or float(plan.ns) <= float(str(plan.alt).split(':')[1])")]),
    # plan-cost `linear` (§4a concat): a sum of folds over one k range as one site table launch.
    'linear': dict(applies="'terms' in plan", on=[
        ('every partial adds into the zeroed sum: one red.global.add per accumulator', "plan.combine == 'atomic' and ptx.atom_add + ptx.red_add >= (plan.tm * plan.tn if plan.kind == 'tile' else 1)"),
        ('depth k/S + S*T - 1 (partial, then adds into the zeroed sum) within the source k + T - 1 (D6)',
         'plan.k // plan.S + plan.S * plan.terms - 1 <= plan.k + plan.terms - 1'),
        ('one launch for the T terms: grid y = gy * S * T', "launch.gy == plan.gy * plan.S * plan.terms")]),
    'splitk': dict(applies_on="plan.combine == 'splitk'", on=[
        ('S partial folds, then one reduce launch', "launch.S == plan.S and launch.combine == 'splitk'"),
        ('no atomics', 'ptx.atom_add + ptx.red_add == 0')]),
    'splitk-atomic': dict(applies_on="plan.combine == 'atomic'", on=[
        ('one red.global.add per accumulator', 'ptx.atom_add + ptx.red_add >= (plan.tm * plan.tn if plan.kind == "tile" else 1)'),
        ('no workspace, no reduce launch', "launch.combine == 'atomic'")]),
    'streamk': dict(applies_on="plan.combine == 'streamk'", on=[
        ('one wave of blocks', 'plan.ctas <= occ.blocks_per_sm * occ.sms'),
        ('pieces combine by atomic add', 'ptx.atom_add + ptx.red_add > 0'),
        ('the launch is stream-K', "launch.combine == 'streamk'")]),
    # sweep-runtime-2 `streamk-epi`: an epilogue group keeps its site's stream-K walk — the pieces add into a zeroed
    # workspace (`ws` without a reduce kernel), the CTA drawing a tile's last ticket evaluates the members on the whole
    # sums. `.off-streamk-epi`: the group's ordered kernel (`combine=none epi=1`), no ticket.
    'streamk-epi': dict(applies_on="plan.kind == 'tile' and plan.combine == 'streamk' and plan.epi == 1", on=[
        ('pieces add into the workspace sums', 'ptx.atom_add + ptx.red_add > 0'),
        ('one ticket a piece: an acq_rel atom.add.u32', 'ptx.ticket > 0'),
        ('one wave of blocks', 'plan.ctas <= occ.blocks_per_sm * occ.sms'),
        ('no local-memory traffic in the hot loop', 'sass.hot.stl + sass.hot.ldl == 0')]),
    # bf16 tensor-tile `mma-walk`: a 16-bit tensor tile walked by stream-K over every resident slot at its whole warp
    # tile — the same pipelined k loop (HMMA / LDSM / LDGSTS a panel), the shared tiles' partials added (`red`, or the
    # group's workspace and ticket), one wave of blocks. `.off-mma-walk`: the ordered tile (or its cut).
    'mma-walk': dict(applies_on="plan.kind == 'mma' and plan.combine == 'streamk'", on=[
        ('the walk is the tensor tile\'s', "plan.walk == 'mma'"),
        ('pieces add their partials', 'ptx.atom_add + ptx.red_add > 0'),
        ('one wave of blocks', 'plan.ctas <= occ.blocks_per_sm * occ.sms'),
        ('no local-memory traffic in the hot loop', 'sass.hot.stl + sass.hot.ldl == 0')]),
    # large-gemm `streamk-fill`: stream-K walks a launched tile grid that gives the part its fill target at its own
    # geometry (`resident` warps a scheduler: 8 an SM); a grid short of it takes the `fill-wave` split (16 x 2048 x
    # 7168: 16 one-warp tiles). The stream-K of `k-fill` (an under-filled site's full tile, `wps < 2`) is its own.
    'streamk-fill': dict(rule=True, applies_on="plan.kind == 'tile' and plan.combine == 'streamk' and plan.wps >= 2", on=[
        ('the tile grid fills the part at its own geometry (8 warps an SM)',
         'plan.gx * plan.gy * ((plan.block + 31) // 32) >= 8 * occ.sms')]),
    # large-gemm `k-fill`: an under-filled site (`wps < 2`, where `warp-fill` shrinks the tile) keeps the full S52
    # tile (8 x 8 accumulators, 256 threads) and fills the part along k by stream-K over every slot the tile holds
    # at its own registers and threads (not grid-share's one block an SM), each CTA folding >= 32 panels.
    # `.off-k-fill`: the shrunk tile (`4 x 4` / `8 x 4`) and the fill-wave split or none.
    'k-fill': dict(rule=True, applies_on="plan.kind == 'tile' and plan.combine == 'streamk' and plan.wps < 2 "
                                         "and plan.get('walk', 'fill') == 'fill'", on=[
        ('the full register tile: >= 64 accumulators, >= 256 threads', 'plan.tm * plan.tn >= 64 and plan.block >= 256'),
        ('stream-K CTAs fill the resident slots at ptxas registers + smem (one wave, >= 90 %)',
         'plan.ctas <= occ.blocks_per_sm * occ.sms and 10 * plan.ctas >= 9 * occ.blocks_per_sm * occ.sms'),
        ('each CTA folds >= 32 panels (K_FILL_PANELS)', 'plan.iters >= 32'),
        ('the derived 2 blocks an SM are resident', 'occ.blocks_per_sm >= plan.blocks_per_sm'),
        # At two 256-thread blocks an SM a thread has 128 registers; ptxas may spill a few words of the stream-K
        # piece setup (24 B on 128 x 4096 x 4096), never in the panel loop.
        ('no local-memory traffic in the hot loop', 'sass.hot.stl + sass.hot.ldl == 0')]),
    # sweep-gemm-2 `streamk-price`: an under-filled site (`wps < 2`, its class ships `streamk` off) walks its
    # launched tile grid by stream-K where the part's rates (FMA tile, `red`, zero pass) price the pieces'
    # partials and the zero below the panels the walk saves (`plan.walk == 'price'`): one wave of CTAs over the
    # launched tiles, the pieces added by `red`. OFF (`.off-streamk-price`): the class's rule, no walk.
    'streamk-price': dict(rule=True, applies_on="plan.kind == 'tile' and plan.combine == 'streamk' "
                                                "and plan.get('walk', '') == 'price'", on=[
        ('stream-K CTAs at most the resident slots (one wave)', 'plan.ctas <= occ.blocks_per_sm * occ.sms'),
        ('every unit of the launched tile grid walked once',
         'plan.ctas * plan.iters >= plan.gx * plan.gy * (plan.k // plan.bk) '
         'and (plan.ctas - 1) * plan.iters < plan.gx * plan.gy * (plan.k // plan.bk)'),
        ('pieces combine by atomic add', 'ptx.atom_add + ptx.red_add > 0'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')]),
    # ---- tensor-core kernels ---------------------------------------------------------------------------
    'mma': dict(applies="plan.kind == 'mma'", on=[
        ('mma.sync in PTX', 'ptx.mma > 0'), ('HMMA in SASS', 'sass.hmma > 0')]),
    'wide': dict(applies="plan.kind == 'mma'", note='warp-tile size: no static SASS predicate (diff the arm)'),
    'ldmatrix': dict(applies="plan.kind == 'mma'", on=[
        ('ldmatrix in PTX', 'ptx.ldmatrix > 0'), ('LDSM in SASS', 'sass.ldsm > 0')],
        off=[('no ldmatrix / LDSM', 'ptx.ldmatrix == 0 and sass.ldsm == 0')]),
    'wgmma-hopper': dict(applies="plan.kind == 'wgmma'", on=[
        ('wgmma.mma_async in PTX', 'ptx.wgmma > 0'), ('HGMMA in SASS', 'sass.hgmma > 0')]),
    # cross-arch `pdl`: the part's rule (`pdl_pays`) and the module's chain — its launches repeat (a device site in a
    # canonical loop) — make a module programmatic: the runtime's `PDL` init flag (4), every kernel waiting on its
    # producer (`griddepcontrol.wait`) and triggering its dependent at its exit (no `launch_dependents` but under
    # `pdl-early`). A straight-line module launches plainly: no griddepcontrol, its PTX the OFF arm's.
    'pdl': dict(applies=ANY + " and sm in ('sm_90a', 'sm_120')", on=[
        ('a programmatic module (its launches repeat): griddepcontrol.wait; a plain one: none',
         '(ptx.griddep > 0) == (host.init_flags % 8 >= 4)')],
        off=[('no griddepcontrol', 'ptx.griddep == 0')]),
    # ---- host rungs (per stem) ---------------------------------------------------------------------------
    'resident': dict(host=True, applies='host.device_sites > 0', on=[
        ('no S52 round trip (mapal_gpu_tile)', 'host.calls.tile == 0')],
        off=[('every site a round trip', 'host.calls.tile > 0')]),
    'devgen': dict(host=True, applies='dev.gen > 0', on=[
        ('the host launches every closed-form producer on the device', 'host.calls.gen >= dev.gen')]),
    # Loop-carried objects keep their own allocations (`arena` lays out straight-line objects only).
    'arena': dict(host=True, applies='host.loop == 0 and host.calls.alloc + host.calls.arena > 0', on=[
        ('straight-line objects in one per-function arena', 'host.calls.arena > 0')],
        off=[('per-object allocations', 'host.calls.arena == 0')]),
    # cpu-gpu-boundary (runtime): kernel loading, allocation and upload waits leave the timed path.
    'preload': dict(host=True, applies='host.calls.init > 0', on=[
        ('every kernel resolved at module load (init flag 8)', 'host.init_flags & 8 > 0')],
        off=[('each kernel resolved at its first launch', 'host.init_flags & 8 == 0')]),
    'entry-arena': dict(host=True, applies='host.calls.arena > 0', applies_off='host.calls.alloc + host.calls.arena > 0', on=[
        ('the arena made in the entry block, nowhere else', 'host.arena_entry == host.calls.arena > 0')],
        off=[('every member asks the arena (no base loaded from the entry arena)', 'host.arena_load == 0')]),
    'async-h2d': dict(host=True, applies='host.calls.h2d + host.calls.h2d_async > 0', on=[
        ('no upload waits for the device', 'host.calls.h2d == 0')],
        off=[('every upload synchronous', 'host.calls.h2d_async == 0')]),
    'stage': dict(host=True, applies='host.calls.h2d_async > 0', on=[
        ('the page-locked staging ring (init flag 16)', 'host.init_flags & 16 > 0')],
        applies_off='host.calls.init > 0', off=[('no staging ring', 'host.init_flags & 16 == 0')],
        note='staged uploads: `staged=` in mapal_gpu_trace_total'),
    # ON fires only where streams are open and one chain reads an upload (tests/boundary.rs
    # chain_h2d_on_unseen_programs checks each `h2d_on(k)` has a launch on stream k).
    'chain-h2d': dict(host=True, applies_off='host.calls.launchv > 0', off=[
        ('every upload on the legacy stream', 'host.calls.h2d_on == 0')],
        note='ON: `h2d_on` calls where one chain reads an upload: diff the arm'),
    'eager-init': dict(host=True, applies='host.device_sites > 0', on=[
        ("one init, main's first call", 'host.calls.init == 1')]),
    # An epilogue group launched through its site's candidate table (`mapal_gpu_site`: per-site-choice, and the
    # sweep-runtime-2 ticket's workspace) takes its n pointers there (integration 3).
    'epilogue': dict(host=True, applies='dev.epi > 0', on=[
        ('epilogue kernels launched over n pointers (launchv, or a site table)', 'host.calls.launchv + host.calls.site > 0')]),
    'devmap': dict(host=True, applies='dev.cell > 0', on=[
        ('cell kernels launched over n pointers', 'host.calls.launchv > 0')]),
    'streams': dict(host=True, note='stream ids in launchv: diff the arm (`.fs`)'),
    'splitk-atomic-zero': dict(host=True, applies="launch.combine in ('atomic', 'streamk')", on=[
        ('the output is zeroed before its partials add', 'host.calls.zero >= 1')]),
    # Only where LLVM vectorized host code at all (a program whose every site is on the device has none).
    'hostopt': dict(host=True, applies='host.remarks.vectorized + host.remarks.slp > 0', on=[
        ('the host object uses 256-bit AVX2 vectors (the x86-64-v3 profile)', 'host.obj.ymm_ops > 0')],
        off=[('generic x86-64: no 256-bit vectors', 'host.obj.ymm_ops == 0')]),
    'place': dict(host=True, note='site placement: diff the `.off-place` arm (device_sites, launches)'),
    # S65 `by-ref` (rule R): each program loop's `; mapal.move` line is the facts' derivation of what crosses
    # per trip; `host.move` is what the host IR does from the loop header to its latch (evidence.py
    # move_facts). Any copy the facts do not require is a mismatch. CPU builds included (no bus: only copies).
    'by-ref': dict(host=True, applies='host.move.loops > 0 and host.move.carried > 0', on=[
        ('every carried array travels by reference', 'host.move.by_value == 0'),
        ('no host copy per trip beyond the facts', 'host.move.copy_b == host.move.intent_host_copy'),
        ("per-trip uploads are the facts' (a host producer, a device reader)",
         'host.move.h2d_b == host.move.intent_h2d'),
        ("per-trip copy-outs are the facts' (a device producer, a host observer)",
         'host.move.d2h_b == host.move.intent_d2h')],
        off=[('the by-value products copy the state every trip', 'host.move.copy_b > 0')]),
    # S65 rule R for folds: a row fold over any device output is a device site (no whole copy-out to fold it).
    'rowfold': dict(host=True, applies='dev.rowfold > 0', on=[
        ('each placed row fold is launched', 'host.calls.launch >= dev.rowfold')]),
    # `flow` (func/flow.rs): a unit kernel holds placed folds and cells whose footprints stay in
    # one row of its unit; `; mapal.flow` says what it keeps (no store, no pointer), stores and reads.
    'flow': dict(applies="plan.kind == 'flow'", on=[
        ('kept members are not kernel parameters: the pointers are the stored members and the operands '
         '(and a zero tail\'s: its threads, a pointer and bytes a job; a phase launch\'s phase number; '
         'host-issue `unit-numbers`: each host number by value)',
         'ptx.params == flow.n_store + flow.n_gmem + flow.zero_params + flow.launches + flow.n_args '
         'and flow.ll_params == flow.n_store + flow.n_gmem + flow.zero and flow.ll_args == flow.n_args'),
        ('a stored member is stored, a kept one is not: st.global iff something is stored',
         '(ptx.st_global > 0) == (flow.n_store > 0)'),
        ('shared memory is the launch\'s (tree partials, on-chip rows): none static', 'ptxas.static_smem == 0'),
        ('a row of more than one cell or fold step is a block of its lanes', 'flow.lanes == 1 or plan.block == flow.lanes'),
        ('a tree fold or an on-chip row synchronizes the block: BAR iff shared memory', '(sass.bar > 0) == (flow.smem > 0)'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0'),
        ('every member body inlined: no call left in PTX', 'ptx.call == 0')]),
    'flow-host': dict(host=True, applies='host.flow.units > 0', on=[
        ('one launch per unit (its members launch nothing of their own)', 'host.flow.unit_calls == host.flow.units'),
        ('every unit kernel in the device module', 'dev.flow == host.flow.units'),
        ("per-trip copy-outs are the facts' (a kept member never crosses)", 'host.move.d2h_b == host.move.intent_d2h')],
        applies_off='dev.cell + dev.rowfold > 0', off=[('no unit kernel', 'dev.flow == 0')]),
    # compile-time-graph A (`unit_plan`, func/flow.rs): a row-block unit holds tile sites with the folds and cells
    # reading their rows; `b` rows a block, every intermediate a color of shared memory (none stored), the tiles a
    # register tile per thread (b x c/T accumulators) whose step is the face's (FFMA where it contracts).
    'row-block': dict(applies="plan.kind == 'flow' and flow.rows_per_unit > 0", on=[
        ('the tiles fold in registers: FFMA in SASS where the face contracts', 'not contract or sass.ffma > 0'),
        ('only stored members leave the kernel: st.global iff a stored member', '(ptx.st_global > 0) == (flow.n_store > 0)'),
        ('every intermediate on chip: the launch smem is the plan\'s, none static', 'ptxas.static_smem == 0 and flow.smem > 0'),
        ('rows and tiles synchronize the block', 'sass.bar > 0'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')]),
    # flash-attention `stream` (`stream_plan`, func/stream.rs): a row-block group whose tile folds over an in-group
    # row runs as one pass over windows of that axis — the producer's window and the consumer's into registers, the
    # rows' extremes a warp butterfly (SHFL), each fold's state rescaled through `exp` when the extreme moves, every
    # operand window by `cp.async` (LDGSTS) once a block; nothing axis-wide is stored. OFF (`--gpu-off=stream`):
    # the split realization (its tiles and the softmax flow unit, the scores and probabilities in memory).
    'stream': dict(applies="plan.kind == 'flow' and flow.stream == 1", on=[
        ('the products fold in registers: FFMA where the face contracts (HMMA: stream-mma)',
         'not contract or sass.ffma > 0 or sass.hmma > 0'),
        ('only stored members leave the kernel: st.global iff a stored member', '(ptx.st_global > 0) == (flow.n_store > 0)'),
        ('an axis-wide member dissolved (the scores never stored)', 'flow.n_dissolved > 0'),
        ('the windows land by cp.async (sm_80+: LDGSTS)', 'sass.ldgsts > 0'),
        ('the rescale through exp: an exp in the kernel', 'mod.exp32 > 0'),
        ('the rows synchronize the block', 'sass.bar > 0'),
        ('every member body inlined: no call left in PTX', 'ptx.call == 0'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="plan.kind == 'flow'", off=[('no streamed unit', 'flow.stream == 0')]),
    # mojo-gaps `stream-regs` (func/stream.rs `plan_regs`): a streamed FFMA unit's loops are unrolled as planned
    # (`unroll=<p>x<c>` on its flow line, `llvm.loop.unroll.count`) so the operands they keep in flight fit the cap
    # its declared residency leaves a thread (`Gpu::reg_cap`: the register file per scheduler): the planned count
    # (`sregs`) bounds what ptxas uses, nothing spills, and the declared blocks an SM are resident. OFF
    # (`.off-stream-regs`): LLVM's unroll, the old count (the b32 decode stream: 212 needed, 168 left, 108 B spilled).
    'stream-regs': dict(rule=True, applies_on="plan.kind == 'flow' and flow.stream == 1 and flow.unroll_c > 0", on=[
        ('the planned count bounds the realized registers', 'ptxas.regs <= flow.sregs'),
        ('no spill at the declared residency', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0'),
        ('the declared blocks an SM are resident', 'occ.blocks_per_sm >= ptx.minnctapersm')],
        applies_off="plan.kind == 'flow' and flow.stream == 1", off=[
        ('no planned unroll', 'flow.unroll_c == 0')]),
    # mojo-gaps `lane-stream` (func/stream/lanes.rs, choice.rs `lane_form`): a stream unit of few rows a block whose
    # threads outnumber its row groups (`:ln<l>`: a decode step's one query row a block, its windows split over
    # blocks) — the producer's products along its own `k` (`l` lanes a key: a shuffle butterfly of their partials),
    # the scores through shared memory, the cells and folds a lane a key in copies, each copy's consumer over its
    # share of the window's keys, summed after the last window; the windows still land by cp.async once a block,
    # nothing axis-wide stored. OFF (`.off-lane-stream`): no such geometry (the row groups' stream or the split).
    'lane-stream': dict(rule=True, applies_on="plan.kind == 'flow' and flow.stream_lanes > 0", on=[
        ("the key's lanes combine by shuffles (SHFL)", 'ptx.shfl > 0'),
        ('the windows land by cp.async (LDGSTS)', 'sass.ldgsts > 0'),
        ('the block synchronizes its scores and copies', 'sass.bar > 0'),
        ('the planned count bounds the realized registers', 'ptxas.regs <= flow.sregs'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="plan.kind == 'flow' and flow.stream == 1", off=[
        ('no lane geometry', 'flow.stream_lanes == 0')]),
    # mojo-gaps `split-skip` (func/stream/body.rs, guard.rs): a masked stream (`skip=on`: a decode row's keys past
    # its position) split over blocks (`:s<n>`) — each block its slice of the rotated windows from the row block's
    # band, its visible windows walked, the rest voted on by its own states, the slices' partials combined by the
    # ticket (the workspace and counter in PTX). OFF (`.off-split-skip`): a masked stream is one block a row block.
    'split-skip': dict(rule=True, applies_on="plan.kind == 'flow' and flow.stream == 1 and flow.skip == 1", on=[
        ('the slices combine through the ticket (atom.acq_rel add)', 'ptx.ticket > 0'),
        ('the blocks vote on their skipped windows (the block synchronizes)', 'sass.bar > 0'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="plan.kind == 'flow' and flow.stream == 1 and flow.skip == 1", off=[
        ('one block a row block: no ticket', 'ptx.ticket == 0')]),
    # endcheck-regressions `sm-share` (func/stream/choice.rs `stream_ns`, rules.rs `sm_share_ns`): a price rung — a
    # DRAM-bound stream grid whose blocks do not divide over the SMs is priced to its busiest SMs' tail (`smtail=` on
    # the flow line; `sm-share` in its rungs where the pick carries one). The kernel realizes the geometry the price
    # chose (the `stream` / `split-skip` / `stream-regs` intents check it); here a priced tail must be the launched
    # grid's — more blocks than SMs, not a multiple of them: the price modelled the grid that runs. Where the tail
    # moved a pick (the b32 decode rows: the windows split in 8, no tail) the arm's diff is the evidence
    # (`suite_diff.py --off sm-share`). OFF (`.off-sm-share`): no tail priced.
    'sm-share': dict(rule=True, applies_on="plan.kind == 'flow' and flow.stream == 1", on=[
        ("a priced tail is the launched grid's: more blocks than SMs, not a multiple of them",
         'plan.gx > occ.sms and plan.gx % occ.sms != 0')],
        applies_off="plan.kind == 'flow' and flow.stream == 1", off=[
        ('no tail priced', 'flow.smtail == 0')]),
    # sweep-attention-2 `stream-mma` (func/stream.rs): a stream unit whose products each admit a 16-bit member folds
    # them on the warp matrix product (`:mma` in the stream label) — the threads in its accumulator layout, the row
    # operand's `a` fragments in registers (no panel), the producer's cells passed on as the consumer's `a`
    # fragments, every operand pair rounded once into a register (F2FP). `.off-stream-mma`: the FFMA stream.
    'stream-mma': dict(applies="plan.kind == 'flow' and flow.stream_mma == 1", on=[
        ('mma.sync.m16n8k16 in PTX', 'ptx.mma > 0'),
        ('HMMA in SASS', 'sass.hmma > 0'),
        ('the operand pairs rounded once into registers: F2FP in SASS', 'sass.f2fp > 0'),
        ('the windows land by cp.async (LDGSTS)', 'sass.ldgsts > 0'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="plan.kind == 'flow' and flow.stream == 1", off=[('the FFMA stream: no HMMA', 'sass.hmma == 0')]),
    # sweep-attention-2 `kmajor-b` (func/gpu.rs `kvec_b`): a register-staged tile whose `b` is unit-stride along `k`
    # and not along its lanes (a decode step's keys) copies its panel along those rows — a vector of `k` a copy, each
    # key's row coalesced, scattered into the `[k][n]` panel (`kvb=1`). `.off-kmajor-b`: one element a copy.
    'kmajor-b': dict(applies="plan.kind == 'tile' and 'kvb' in plan", on=[
        ('the k-major b copied in vectors along k: a vector global load in PTX', 'ptx.ld_global_vec > 0'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="plan.kind == 'tile'", off=[('no vector copies of a k-major b', "'kvb' not in plan")]),
    # gapfix `stream-ld` (func/gpu.rs `Kernel::streams`, gaps-disasm C2): an FMA tile / GEMV operand the grid reads
    # once whose bytes exceed `Gpu::l2_keep_bytes` loads `ld.global.cs` (SASS LDG.E.EF) — `evict=a|b|ab` on the plan
    # line; every other operand (and the OFF arm) the default policy.
    'stream-ld': dict(applies=SCALAR + " and 'evict' in plan", on=[
        ('the read-once operand streams: LDG.E.EF in the hot loop', 'sass.hot.ldg_ef > 0'),
        ('only its loads: no more EF loads than global loads', 'sass.ldg_ef <= sass.ldg')],
        applies_off=SCALAR, off=[('the default L2 policy: no LDG.E.EF', 'sass.ldg_ef == 0')]),
    # gapfix `kvec-swizzle` (func/gpu.rs `kvec_swizzle`, C12): the kmajor-b copy's scattered STS spread over the banks
    # (`swz=GxS`). A bank replay has no static SASS signature: the bank model (`panel_excess`, unit test
    # kvec_swizzle_spreads_the_scattered_stores) is the evidence; here the copy keeps its scalar-store shape.
    'kvec-swizzle': dict(applies="plan.kind == 'tile' and 'swz' in plan", on=[
        ('the scattered copy: scalar STS (one per element) and vector LDS fragments', 'sass.sts > 0 and sass.lds > 0'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')]),
    # gapfix `shfl-tree` (func/flow.rs `tree_total`, C7) and `iota-law` (mapal-ir `elem_plan` through captures, C8):
    # unit / cell-body realizations with no plan line of their own — the arm's diff is the evidence (BAR / SHFL counts
    # of the unit kernel; the norm cell's loads), per gapfix-rows-operands.md.
    'shfl-tree': dict(applies="plan.kind == 'flow'", note='unit lane trees: BAR / SHFL counts of the arm diff'),
    'iota-law': dict(applies=ANY, note='a captured iota read by its law: the cell body\'s loads, the arm diff'),
    # host-issue `host-issue` (mojo-gaps root cause 3, gaps-disasm C1): the launch decisions that priced a launch's
    # device boundary alone price the host's issue of it too (`DeviceCost::host_launch_ns`): a sliced unit's phases
    # as launches against one launch, a retained row's split against the zero pass and launch it adds. A price, no
    # kernel of its own: the arm diff is the decision (no suite program's text moves on the rtx-5080).
    'host-issue': dict(applies=ANY, note='a launch price: the arm diff is the decision (slice launches, row-split)'),
    # host-issue `unit-numbers` (mojo-gaps root cause 3): a cell reading numbers joins a flow unit — a host number
    # (the loop counter) by value (`args=` on the unit's line, `i64 %a<j>` parameters), a device number as a member
    # whole fold's value or its one-element buffer (`gmem=`) — and a whole fold reading a member grows the unit: the
    # causal step's max -> exp -> sum, three launches before, one block. Realized: the arguments are the kernel's
    # (one by-value parameter a number), the unit holds the cell beside its folds, bodies inlined, no spill; one
    # launch a unit is `flow-host`'s. OFF (`.off-unit-numbers`): no unit takes a number (the cell launches alone,
    # a whole fold reading it is its own unit).
    'unit-numbers': dict(applies="plan.kind == 'flow' and flow.n_args > 0", on=[
        ('each host number is a by-value kernel argument (i64 %a<j>), one a number', 'flow.ll_args == flow.n_args'),
        ('the unit holds a cell beside its folds (the number-reading cell joined)',
         "':cell:' in flow.members and ':rowfold:' in flow.members"),
        ('every member body inlined: no call left in PTX', 'ptx.call == 0'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="plan.kind == 'flow'", off=[('no unit takes a host number', 'flow.n_args == 0')]),
    # sweep-attention `unit-uniform` (a fact arm): a stream unit whose tile reads an operand a captured number moves
    # (a head-group loop's counter) takes it as a pointer the launch moves (`moved=`); the kernel is the unmoved
    # group's stream. `.off-unit-uniform`: no unit holds such a tile (the split realization, each site alone).
    'unit-uniform': dict(applies="plan.kind == 'flow' and flow.n_moved > 0", on=[
        ('a moved operand is a streamed unit\'s', 'flow.stream == 1'),
        ('its windows land by cp.async (the moved pointer keeps 16-byte chunks)', 'sass.ldgsts > 0'),
        ('the axis-wide members dissolved', 'flow.n_dissolved > 0')],
        applies_off="plan.kind == 'flow'", off=[('no moved operand in a unit', 'flow.n_moved == 0')]),
    # long-rows `row-slices` (func/flow.rs): a flow unit's few long rows over several blocks — `slices=` blocks a
    # row, each fold's slice partials combined by `fold_combine`'s law from a workspace, the phases the laws leave
    # (`phases=`) separated by grid barriers of one cooperative launch. OFF (`--gpu-off=row-slices`): one block a row.
    'row-slices': dict(applies="plan.kind == 'flow' and flow.slices > 1", on=[
        ('one grid-barrier arrival a phase boundary (release arrival, PTX); none where the phases are launches',
         'ptx.gsync_arrive == (flow.phases - 1) * (1 - flow.launches)'),
        ('the sliced unit launches cooperatively (every block of its rows co-resident), or once a phase',
         'host.calls.launch_coop >= 1 or (flow.launches == 1 and host.calls.launchv >= flow.phases)'),
        ('a block walks its slice and stores its partials: st.global', 'ptx.st_global > 0'),
        ('every member body inlined: no call left in PTX', 'ptx.call == 0'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="plan.kind == 'flow'", off=[
        ('one block a row: no unit sliced, no grid barrier', 'flow.slices == 1 and ptx.gsync_arrive == 0')]),
    # long-prefill `slice-launches`: a sliced unit's phases meet at kernel boundaries — one launch a phase, the
    # kernel's `%phase` argument selecting its phase — where the part's launches (`launch_at` x phases) undercut one
    # cooperative launch and its grid barriers (outside a loop, the process's first one, `coop_first_ns`).
    # `.off-slice-launches`: the cooperative launch.
    'slice-launches': dict(applies="plan.kind == 'flow' and flow.slices > 1 and flow.phases > 1", on=[
        ('no grid barrier: the phases are launches', 'flow.launches == 1 and ptx.gsync_arrive == 0'),
        ('one launch a phase', 'host.calls.launchv >= flow.phases')],
        off=[('one cooperative launch', 'flow.launches == 0 and host.calls.launch_coop >= 1')]),
    # exp (ADR-0042 D7) `exp-rescale` (a `fold_combine` fact arm): a sum whose term is `exp` of a difference with a
    # running max (min) of the same row folds beside it — each slice's partial against its slice's own max, rescaled
    # by `exp(m_r − m)` when combined. OFF (`--gpu-off=exp-rescale`): no rescale law, the sum a phase after its max.
    'exp-rescale': dict(applies_on="plan.kind == 'flow' and flow.slices > 1 and flow.n_rescale > 0", on=[
        ('the combine rescales the partials through exp: an exp in the kernel', 'mod.exp32 > 0')],
        applies_off="plan.kind == 'flow' and flow.slices > 1", off=[
        ('no rescale law: the sum a phase after its shift', 'flow.n_rescale == 0')],
        note='phases: diff the `.off-exp-rescale` arm (a softmax unit 2 phases ON, 3 OFF)'),
    # exp (ADR-0042) `exp-hw`: on an order-free face an `f32` `exp` on the device is the hardware form — the
    # reduction as two FMAs, `2^(r·log2e)` by `ex2.approx.ftz.f32` (MUFU.EX2), the oracle's scaling and special
    # values — where the part's measured `ex2` error meets the bound (`Caps::ex2`). The exact / contract / fixed faces
    # and `--gpu-off=exp-hw`: the oracle's steps (no `ex2`).
    'exp-hw': dict(applies_on='mod.exp32 > 0', on=[
        ("the module defines the hardware form (the part's ex2 error meets the bound)", 'mod.hw_exp == 1'),
        ('ex2.approx in the kernel\'s PTX', 'ptx.ex2 > 0'),
        ('MUFU.EX2 in SASS', 'sass.mufu_ex2 > 0')],
        applies_off='mod.exp32 > 0', off=[
        ("the oracle's steps: no ex2.approx, no MUFU.EX2", 'ptx.ex2 == 0 and sass.mufu_ex2 == 0')]),
    # math (ADR-0046) `math-hw`: on an order-free face an f32 `sqrt` / `sin` / `cos` on the device takes the cheapest
    # realization its contract admits from the part's declared units — `sqrt.approx.f32` (MUFU.SQRT) where its
    # measured error is within 2^-22, `cos.approx.f32` as the `cos r` part of a trig form within 2^-21 — never a unit
    # outside the bound (`sin.approx`: absolute error). The exact faces and `--gpu-off=math-hw`: the references or an
    # `Exact` unit (`sqrt.rn`).
    'math-hw': dict(applies_on='mod.math32 > 0 and mod.hw_math == 1', on=[
        ('an admitted approximate unit in the PTX', 'ptx.math_approx > 0'),
        ('MUFU.SQRT / MUFU.COS in SASS', 'sass.mufu_math > 0')],
        applies_off='mod.math32 > 0', off=[
        ('no approximate unit: the references or sqrt.rn', 'mod.hw_math == 0 and ptx.math_approx == 0')]),
    # kernel-merging `zero-fold` (func/zero.rs): an atomic site's zero pass is the grid-stride tail of an earlier kernel
    # the dependency fact orders after the output's last earlier access; the site launches flagged ZEROED.
    'zero-fold': dict(host=True, applies='host.zero.folded > 0', on=[
        ('every folded or hoisted site flagged (a table) or launched without its zero (direct)',
         'host.zero.flagged + host.zero.direct == host.zero.folded + host.zero.hoisted'),
        ('one tail call a folding kernel', 'host.zero.tails == host.zero.kernels'),
        ('folded + kept = the atomic sites', 'host.zero.folded + host.zero.gated + host.zero.stopped + host.zero.none <= host.zero.sites')],
        applies_off='host.calls.launchv > 0', off=[('no tail', 'host.zero.tails == 0')]),
    # gaps-disasm C1 `zero-hoist` (func/zero.rs): an atomic site's zero that no kernel folds is issued right after the
    # last step touching its bytes (`; mapal.zero.host hoisted=`), each by one `mapal_gpu_zero_for` call (skipped at
    # run time where the site's decided pick adds nothing); OFF: no such call.
    'zero-hoist': dict(host=True, applies='host.zero.hoisted > 0', on=[
        ('one zero_for call a hoisted zero', 'host.zero.zero_for == host.zero.hoisted')],
        applies_off='host.zero.sites > 0', off=[('no hoisted zero', 'host.zero.zero_for == 0')]),
    # kernel-merging `horizontal` (func/horizontal.rs): independent launches the dependency fact leaves unordered run
    # as one grid; each merged kernel dispatches on its block index to its members' bodies (device functions).
    'horizontal': dict(host=True, applies='host.hz.groups > 0', on=[
        ('a merged launch a group (its table or its one kernel)', 'host.hz.calls >= host.hz.groups'),
        ('every merged kernel the host names is in the device module', 'dev.hz == host.hz.specs')],
        applies_off='host.calls.launchv > 0', off=[('no merged kernel', 'dev.hz == 0')]),
    # kernel-merging `calls` (func/calls.rs): a chain of dependent launches runs as one persistent kernel launched
    # cooperatively; its levels are separated by grid barriers (one release arrival each), its bodies inlined, and
    # no load takes the non-coherent path (a later level reads what an earlier one wrote).
    'calls': dict(host=True, applies='host.chain.formed > 0', on=[
        ('a cooperative launch a chain (its COOP table or its one kernel)', 'host.chain.coop >= host.chain.formed'),
        ('every persistent kernel the host names is in the device module', 'dev.calls == host.chain.specs')],
        applies_off='host.calls.launchv > 0', off=[('no persistent kernel', 'dev.calls == 0')]),
    # The barrier count is the emitted IR's (`mod.gsync`: `@mapal_gsync` calls in the kernel): opt may specialize an
    # inlined arrival on a disjoint path (jump threading on block 0's select: the exact-face chains' 8th PTX
    # arrival, `i32 1`), so the PTX holds every barrier, possibly one copy more, never fewer.
    'calls-kernel': dict(applies="plan.kind == 'calls'", on=[
        ('one grid barrier per level boundary (emitted IR)', 'mod.gsync == plan.levels - 1'),
        ('every barrier arrives in PTX (a specialized copy on a disjoint path at most)', 'ptx.gsync_arrive >= plan.levels - 1'),
        ('no non-coherent load (ld.global.nc)', 'ptx.ld_nc == 0'),
        ('every body inlined: no call left in PTX', 'ptx.call == 0'),
        ('shared memory is the launch\'s (the largest member\'s), none static', 'ptxas.static_smem == 0')]),
    'horizontal-kernel': dict(applies="plan.kind == 'hz'", on=[
        ("every member body inlined: no call left in PTX", 'ptx.call == 0'),
        ('shared memory is the launch\'s (the largest member\'s), none static', 'ptxas.static_smem == 0')]),
    # generic-fusion `window` (design §4/§7): a site whose reads are affine in the fold's derived axes (k÷div, k%div:
    # a 2-D convolution's taps) is a device site; the naive kernel walks k in order with constant divisors. Only a
    # window site's plan line carries `taps=` (the kernel exists only with the rung on: `.off-window` keeps it host).
    # window-tiles: the taps share their loads — FFMA per global load at least 2 (mojo-gaps: the one-cell kernel's
    # 0.5 passed every check here; `window-tile` blocks it, so its OFF arm is the MISMATCH this check reports). The
    # window kernel (`kind=window`) is straight-line by construction: no loop for LLVM to unroll.
    'window': dict(applies="plan.kind in ('naive', 'window') and plan.taps != ''", on=[
        ('no integer divide or remainder left: k÷div, k%div fold to induction variables', 'ptx.div_rem == 0'),
        ('LLVM fully unrolled the constant-trip tap walk (loop-unroll FullyUnrolled), or no loop was emitted',
         "plan.kind == 'window' or remarks.opt.full_unroll >= 1"),
        ('straight-line taps in SASS: one FFMA (or FMUL) per tap', 'sass.ffma + sass.fmul >= plan.k'),
        ('the taps share their loads: FFMA (or FMUL) per global load at least 2 (one cell a thread: 0.5)',
         '(sass.ffma + sass.fmul) >= 2 * sass.ldg')]),
    # recurrence-precision `radix-tile`: a map/fold whose reads are affine per digit of the cell and tap indices
    # (constant div/mod splits: a convolution's implicit GEMM, `mapal_ir::RadixTile`) is the staged FMA tile; its plan
    # line names the digit-affine addresses (`radix=b,out`). `.off-radix-tile`: the nest cell (no smem, one thread per
    # output walking the taps).
    'radix-tile': dict(applies="plan.kind == 'tile' and plan.radix != ''", on=[
        ('operands staged through shared memory: ld.shared in the hot loop', 'ptx.hot.ld_shared + ptx.hot.ld_shared_v4 > 0'),
        ('every digit a constant divisor: no div/rem instruction left', 'ptx.div_rem == 0'),
        ('a register tile per thread: >= tm*tn*bk FP ops per panel trip', 'ptx.hot.fma + ptx.hot.mul >= plan.tm * plan.tn * plan.bk'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')]),
    # recurrence-precision `tf32-tile` (ADR-0041 D6): a site whose products admit TF32 (`; mapal.plan … set=tf32|f32`,
    # `precision_plan.set`) takes the tensor-core kernel where its shape fits. `.off-tf32-tile`: the f32 FFMA tile.
    'tf32-tile': dict(applies_on="plan.set == 'tf32|f32' and plan.kind in ('mma', 'wgmma')", on=[
        ('tensor-core instructions in PTX: mma.sync or wgmma', 'ptx.mma + ptx.wgmma > 0'),
        ('HMMA / HGMMA in SASS', 'sass.hmma + sass.hgmma > 0')],
        applies_off="plan.set == 'tf32|f32'", off=[
        ('the f32 FFMA tile: no mma.sync / wgmma', "ptx.mma == 0 and ptx.wgmma == 0 and plan.kind == 'tile'")]),
    # tensor-cores `half-tile` (ADR-0043 D4 / D6): a site whose products admit a 16-bit member (`set=bf16|f32`)
    # or whose operands are both one narrow format takes the part's `mma.sync.m16n8k16` (`op=m16n8k16.<fmt>`):
    # 16-byte cp.async panels in each operand's storage (LDGSTS.128), the narrow panels' fragments by ldmatrix
    # (LDSM), an f32 panel rounded once per fragment pair (F2FP), f32 accumulators in registers (HMMA). OFF
    # (`.off-half-tile`): the FMA tile the set also admits.
    'half-tile': dict(applies_on="'op' in plan and plan.op.startswith('m16n8k16')", on=[
        ('mma.sync.m16n8k16 in PTX', 'ptx.mma > 0'),
        ('HMMA in SASS', 'sass.hmma > 0'),
        ('16-byte cp.async panels: LDGSTS in the hot loop, no LDG', 'sass.hot.ldgsts > 0 and sass.hot.ldg == 0'),
        ('a narrow panel read by ldmatrix (LDSM)', 'plan.ea == 4 and plan.eb == 4 or sass.hot.ldsm > 0'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="'bf16|f32' in plan.get('set', '') or 'f16|f32' in plan.get('set', '')", off=[
        ('no 16-bit mma: the FMA tile', "ptx.mma == 0 and plan.kind != 'mma'")]),
    # f32-tensor-cores `split-tile` (R-F): a `{f32}` product (no member set) on a matrix instruction by a split
    # form (`split=tf32x3`: hi / lo TF32 parts, three HMMA.1688 a tile and k8; `split=narrow1`: two operands of one
    # narrow format, one HMMA.16816 a tile and k16), each k-step's products summed from a zeroed accumulator (`float
    # 0.0` c operands) and added to the f32 accumulator by FADD (no FFMA in the loop but tf32x3's cold path);
    # tf32x3's guard: one vote a warp (VOTE) after the k loop. OFF (`.off-split-tile`): the FFMA tile.
    # tensor-cores-2: `split=bf16x3n` / `bf16x2n` (an f32 operand cut into three / two bf16 parts against a bf16 one,
    # three / two HMMA.16816 a tile and k16, F2FP the cut's conversions, the guard's vote); `split-issue`: the plan's
    # `flush` (k-steps a zeroed chain carries) and `issue_pm` (the tile's issue against its matrix pipe) — the hot
    # loop's instructions a matrix instruction within the priced issue (SASS: the k-step's slots over P·mt·nt).
    'split-tile': dict(applies_on="'split' in plan", on=[
        ('mma.sync in PTX', 'ptx.mma > 0'),
        ('HMMA in SASS and FADD (the round-to-nearest flush) beside it', 'sass.hmma > 0 and sass.fadd > 0'),
        ('a cut form: the guard`s warp vote', "plan.split == 'narrow1' or sass.vote > 0"),
        ('bf16 cuts: F2FP conversions in the hot loop', "plan.split not in ('bf16x3n', 'bf16x2n') or sass.hot.f2fp > 0"),
        ('16-byte cp.async panels: LDGSTS in the hot loop, no LDG', 'sass.hot.ldgsts > 0 and sass.hot.ldg == 0'),
        ('the hot loop issues within 1.25x the priced slots a matrix instruction (`slots_pm`)',
         "plan.get('slots_pm') is None or sass.hot.insns * 1000 <= 1.25 * plan.slots_pm * sass.hot.hmma"),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="plan.get('set', '') in ('', 'f32')", off=[
        ('no split form', "'split' not in plan")]),
    # f32-tensor-cores `mma-combine` (R-T1): a tensor tile cut along k (`combine=atomic`, `S` pieces, 2..8, each
    # >= 16 panels) where the cut lifts the grid's wave fill: grid = tiles x S, the partials added by RED.E.ADD.F32
    # (4 a thread an m16n8 tile), the output zeroed before (memset). OFF (`.off-mma-combine`): never cut.
    'mma-combine': dict(rule=True, applies_on="plan.kind == 'mma' and plan.combine == 'atomic'", on=[
        ('2 <= S <= 8 pieces of >= 8 panels', '2 <= plan.S <= 8'),
        ('the partials add into the output: RED / REDG in SASS', 'sass.red + sass.redg > 0'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="plan.kind == 'mma'", off=[
        ('no tensor tile is cut', "plan.combine == 'none'")]),
    # f32-tensor-cores `mma-depth` (R-T2): the tensor tile's panel depth keeping the most bytes in flight at its
    # residency (bk 16 x 5 stages against bk 32 x 2): off on every part (measured losing); ON arm measures it.
    'mma-depth': dict(applies="plan.kind == 'mma'", note='panel depth and stages: diff the `.on-mma-depth` arm'),
    # sweep-gemm `round-store`: an f32 array read only by `bf16`-admitting products is stored rounded once by its
    # producer, so a 16-bit tile over it copies two 2-byte panels (`ea` 2, `eb` 2): 16-byte LDGSTS of the stored
    # format, LDSM fragments, no conversion a fragment. The plan line cannot tell a stored operand from one the
    # program declares narrow: the check reads every 16-bit tile over two narrow operands. OFF
    # (`.off-round-store`): each reader rounds its f32 copy (`ea` 4: LDS + F2FP a fragment pair).
    'round-store': dict(
        applies_on="plan.kind == 'mma' and plan.get('set', '') == 'bf16|f32' and plan.ea == 2 and plan.eb == 2",
        on=[
            ('fragments of both panels by ldmatrix: LDSM in the hot loop', 'sass.hot.ldsm > 0'),
            ('16-byte cp.async panels: LDGSTS in the hot loop, no LDG', 'sass.hot.ldgsts > 0 and sass.hot.ldg == 0'),
            ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')]),
    # tensor-cores `narrow-async`: a streamed (`stages` >= 2) FMA tile over a narrow `b` copies its panel in the
    # format (8-byte LDGSTS, 4 elements) and widens each fragment as read. OFF: the register-staged tile.
    'narrow-async': dict(applies_on="plan.kind == 'tile' and 'narrow' in plan and plan.stages >= 2", on=[
        ('the narrow panel streams: LDGSTS in the kernel (issued in the panel loop, outside the k steps), no LDG in '
         'the k steps', 'sass.ldgsts > 0 and sass.hot.ldg == 0'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')]),
    # tensor-cores `staged-regs`: no register-staged FMA tile whose panel and tile exceed the thread's registers —
    # every shipped and candidate tile stays in registers.
    'staged-regs': dict(applies_on="plan.kind == 'tile' and plan.stages < 2", on=[
        ('a register-staged tile does not spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')]),
    # generic-fusion natural forms `range-map`: a map whose cells off a row / range / column / cell are a capture's
    # own runs in place over that set (`in_place_source`); its movement is the by-ref rows' (`host.move`).
    'range-map': dict(host=True, note='work per trip, not bytes: diff the `.off-range-map` arm (host insns, loops)'),
    # cpu-gpu-boundary 1b `uniform`: a per-cell map with number captures (a loop counter, a fold's result) is a
    # cell, each uniform a by-value i64 kernel argument; a closed form of (cell, uniforms) is built where its
    # readers run. `.off-uniform` builds it on the host and uploads it per trip (decode q, rt_mlp2 a/f).
    'uniform': dict(host=True, applies='dev.cell_u > 0', on=[
        ('every uniform cell is launched, its uniforms by-value `i64` parameters', 'host.calls.launchv >= dev.cell_u'),
        ("per-trip uploads are the facts' (a uniform cell's output never crosses)",
         'host.move.h2d_b == host.move.intent_h2d')],
        applies_off='dev.cell > 0', off=[('no cell kernel takes a uniform', 'dev.cell_u == 0')]),
    # cpu-gpu-boundary 1a `nest-cell`: a map whose body folds over captured arrays (a guarded dot product: causal /
    # prefill `s`, `o`) is a one-thread-per-cell kernel running the host's body text once its operands are on the
    # device; the K/V rows a host score loop read no longer cross. `.off-nest-cell`: the map on the host.
    'nest-cell': dict(host=True, applies='dev.cell_nest > 0', on=[
        ('each nest cell walks its fold in the kernel (a PTX loop, or >= work-1 FP ops unrolled)',
         'dev.cell_nest_walk == dev.cell_nest'),
        ("per-trip copy-outs are the facts' (a device producer, a host observer)",
         'host.move.d2h_b == host.move.intent_d2h')],
        applies_off='dev.cell > 0', off=[('no nest cell', 'dev.cell_nest == 0')]),
    # item 5 `tree-gate` (under `flow`): a lone fold over a column-major operand keeps its rowfold kernel.
    'tree-gate': dict(host=True, note='unit count: diff the `.off-tree-gate` arm (rtx-4090 contract rowsum: 0 vs 1 unit)'),
    # 1a `retained-fold`: standalone row folds stay device sites in a function with retained sites (prefill pmx/pden);
    # `.off-retained-fold` restores S65's veto (fewer `dev.rowfold`). Decided by the H100 retain-resident decode ABBA.
    'retained-fold': dict(host=True, applies='dev.rowfold > 0', on=[
        ('each placed row fold is launched', 'host.calls.launch >= dev.rowfold')],
        note='rowfold count: diff the `.off-retained-fold` arm'),
    # recurrence-precision 1b `range-cell`: a piecewise map written in place over a device-carried state (a row, a
    # range, a column) is a cell over its interval in the carry's buffer: the written row never crosses per trip.
    'range-cell': dict(host=True, applies='dev.cell_range > 0', on=[
        ('each range cell is launched (its interval start and count by value)', 'host.calls.launchv >= dev.cell_range'),
        ("per-trip uploads are the facts' (no written row crosses)", 'host.move.h2d_b == host.move.intent_h2d')],
        applies_off='dev.cell > 0', off=[('no range cell', 'dev.cell_range == 0')]),
    # 1b `scalar-fold`: a whole fold of a device array is a one-row row fold into a one-element device buffer; a
    # cell reading it loads it there (a pointer, not a by-value uniform): no host observes inside the trip.
    'scalar-fold': dict(host=True, applies='dev.cell_dev > 0', on=[
        ('each placed row fold (whole folds included) is launched', 'host.calls.launch >= dev.rowfold'),
        ("per-trip copy-outs are the facts' (a device number never crosses)", 'host.move.d2h_b == host.move.intent_d2h')],
        applies_off='dev.cell > 0', off=[('no cell reads a device number', 'dev.cell_dev == 0')]),
    # 1a `trip-batch`: a loop whose first trip interval skips (`trip_split`) enters at that interval's last trip,
    # its batched row writes made first by one launch of the range cell's batch variant (each cell its own trip).
    'trip-batch': dict(host=True, applies='dev.cell_batch > 0', on=[
        ('each batch variant is launched (once per loop entry)', 'host.calls.launchv >= dev.cell_batch'),
        ("the loop enters at the interval's last trip (`; mapal.batch enter=`)", 'host.batch > 0')],
        applies_off='dev.cell_range > 0', off=[
        ('no batch variant, every trip runs', 'dev.cell_batch == 0 and host.batch == 0')],
        note='trips run: diff the `.off-trip-batch` arm (loop entry counter, launches per run)'),
    # item 2 `cell-lanes`: on the default face a nest cell whose cells leave resident threads idle folds over a warp's
    # lanes (lane l takes every 32nd step) and combines by a butterfly of shuffles, lane 0 storing.
    'cell-lanes': dict(host=True, applies='dev.cell_lanes > 0', on=[
        ('PTX: each lane cell combines by >= 5 butterfly shuffles (log2 32)', 'dev.cell_lanes_shfl == dev.cell_lanes')],
        applies_off='dev.cell_nest > 0', off=[('every nest cell one thread a cell', 'dev.cell_lanes == 0')]),
    # item 2 `fold-lanes`: on the default face a device row fold (a whole fold: one row) is a warp a row, lane l taking
    # every 32nd k, combined by a butterfly of shuffles; off: one thread a row walking k in order.
    'fold-lanes': dict(host=True, applies='dev.rowfold_lanes > 0', on=[
        ('PTX: each lane row fold combines by >= 5 butterfly shuffles (log2 32)',
         'dev.rowfold_lanes_shfl == dev.rowfold_lanes')],
        applies_off='dev.rowfold > 0', off=[('every row fold one thread a row', 'dev.rowfold_lanes == 0')]),
    # device-geometry `tile-post`: a sum of products whose map body goes on past its fold (a residual, a scale, a
    # mask, a per-row divisor, a number capture) is a tile site (`post=1`) whose store evaluates the body after the
    # fold; a workspace split's reduce launch does (`kind=reduce … epi=1`). `.off-tile-post`: a per-cell kernel.
    'tile-post': dict(host=True, applies='dev.post > 0', on=[
        ('each post kernel stores through its epilogue group, or is a workspace split partial (its reduce does)',
         'dev.post_epi + dev.post_split == dev.post'),
        ('a workspace split of a post site has a reduce that evaluates the epilogue', 'dev.post_split == 0 or dev.post_red > 0')],
        applies_off='dev.cell > 0', off=[('no post site', 'dev.post == 0 and dev.post_red == 0')]),
    # device-geometry `head-group`: a mixed-radix site's batch digits (a KV head's query heads, a sequence) are row
    # digits of `a` and block-uniform row digits of `b` (`group=`): a block's rows lie in one group, so its `b`
    # panel (one KV head's rows) is staged once for the group's query heads. `.off-head-group`: a per-cell kernel,
    # each query head re-reading its KV head's rows.
    # long-prefill `uniform-base` (a fact arm): a tile read whose address takes a number the map captures (a loop
    # counter slicing a head group or a weight panel) is a staged tile site whose launch moves the operand's pointer
    # (`ubase=`); the kernel is the unmoved site's. `.off-uniform-base`: such a map is a per-cell kernel.
    'uniform-base': dict(host=True, applies='dev.ubase > 0', on=[
        ('every moved site is a staged tile (shared panels, not one thread a cell)', 'dev.ubase_staged == dev.ubase')],
        applies_off='dev.cell > 0', off=[('no moved operand', 'dev.ubase == 0')]),
    # long-prefill `carry-take`: a loop carry whose host-built init's device copy dies at the loop's entry starts in
    # that buffer (`; mapal.take`): no second upload. `.off-carry-take`: the init uploaded again.
    'carry-take': dict(host=True, applies='host.take > 0', on=[
        ("the carry's first state is the init's device bytes", 'host.take_bytes > 0')],
        applies_off='host.move.loops > 0', off=[('no carry takes an init buffer', 'host.take == 0')]),
    'head-group': dict(host=True, applies='dev.group > 0', on=[
        ("each grouped tile's block rows divide its group (one b panel a group)", 'dev.group_whole == dev.group')],
        applies_off='dev.cell > 0', off=[('no grouped tile', 'dev.group == 0')]),
    # device-geometry `piece-delta`: a per-sequence row append to a carried `[B][S][W]` state (`((t / W) % S == p)`)
    # is a range cell over its B pieces of W cells in the state's buffer (`piece=W`): bytes written per step B·W·e,
    # not the whole state. `.off-piece-delta`: the update map rewrites the whole state each trip.
    'piece-delta': dict(host=True, applies='dev.cell_piece > 0', on=[
        ('each piece cell is launched (its first piece and count by value)', 'host.calls.launchv >= dev.cell_piece'),
        ("per-trip uploads are the facts' (no written row crosses)", 'host.move.h2d_b == host.move.intent_h2d')],
        applies_off='dev.cell > 0', off=[('no piece cell', 'dev.cell_piece == 0')]),
    # caching-memory `retain-cell` (with the `unchanged` fact arm): a loop's device cell whose output differs from its
    # previous trip's only in a row delta (`unchanged_plan`: a row fold, a per-row scale, a rotation over rows of a
    # row-written state) has a delta kernel (`retain=<step>x<w>`, cells past the extent clipped) launched over the
    # delta after the loop's first trip, into its own buffer; the first trip launches the whole map (one per loop
    # entry). `.off-retain-cell` / `.off-unchanged`: the whole map every trip.
    'retain-cell': dict(host=True, applies='dev.cell_retain > 0', on=[
        ('each cell with a delta kernel launches whole (first trip) and over its delta (by value)',
         'host.calls.launchv >= 2 * dev.cell_retain')],
        applies_off='dev.cell > 0', off=[('no delta kernel', 'dev.cell_retain == 0')]),
    # caching-memory `retain-pieces`: a retained tile site whose operand changes in one row of every sequence
    # (`Delta::Pieces`) computes the gathered rows as one site (`rows=` the sequences, `a` rows a sequence apart) into
    # a compact buffer, then places them at their stride (`mapal_gpu_copy2d`, one per gathered site a trip).
    # `.off-retain-pieces`: the whole site every trip.
    'retain-pieces': dict(host=True, applies='host.calls.copy2d > 0', on=[
        ('the gathered rows are placed after their launch', 'host.calls.copy2d >= 1')],
        applies_off='host.move.loops > 0', off=[('no gathered rows placed', 'host.calls.copy2d == 0')]),
    # caching-memory `retain-same`: a loop value the same on every trip (`unchanged_plan`'s `same`: a transform of a
    # carried array the loop never writes) is launched (a device cell) or uploaded (a host map a device site reads) in
    # the loop's first pass only (`; mapal.move … same=N`): its per-trip moves are the rest's (the move check's
    # realized h2d per trip equals the intent's, which leaves it out). `.off-retain-same`: every trip.
    'retain-same': dict(host=True, applies='host.move.intent_same > 0', on=[
        ('per-trip uploads as the intent (a same value crosses once per loop entry)',
         'host.move.h2d_b <= host.move.intent_h2d')],
        applies_off='host.move.loops > 0', off=[('no first-pass-only value', 'host.move.intent_same == 0')]),
    # device-geometry `row-tree`: a row fold beside local folds that load nothing (RMSNorm's sum of squares, then
    # its Heron root) takes a warp's lanes (`cell-lanes`): lane l every 32nd element, a butterfly of shuffles.
    # `.off-row-tree`: such a row is one thread's serial fold.
    'row-tree': dict(host=True, applies='dev.cell_lanes_multi > 0', on=[
        ('PTX: each such lane cell combines by >= 5 butterfly shuffles', 'dev.cell_lanes_multi_shfl == dev.cell_lanes_multi')],
        applies_off='dev.cell_nest > 0', off=[('no lane cell with local folds beside its row', 'dev.cell_lanes_multi == 0')]),
    # site-geometry `fill-wave` (C9, C10, C6c): a tile site whose grid holds fewer warps than the fill rule's target
    # (`Geom::resident` = 2 a scheduler) cuts its free fold into the fewest partitions that reach it, inside the blocks
    # the part holds at the tile's own registers and threads; the split kernel's panels are sized for the split grid.
    # `.off-fill-wave`: the largest split inside the unsplit grid's wave (grid-share's residency: GEMV, attn P·V).
    'fill-wave': dict(rule=True, applies="plan.kind == 'tile' and plan.combine in ('atomic', 'splitk')", on=[
        ('the split grid reaches the fill target (plan fill_warps: `resident` a scheduler), or holds the whole wave',
         'plan.gx * plan.gy * plan.S * ((plan.block + 31) // 32) >= plan.fill_warps'
         ' or 2 * plan.gx * plan.gy * plan.S > occ.blocks_per_sm * occ.sms'),
        ('one wave: the split grid is resident at ptxas registers + smem',
         'plan.gx * plan.gy * plan.S <= occ.blocks_per_sm * occ.sms'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')]),
    # window-tiles `window-tile` (mojo-gaps root cause 2): a site the tile does not take whose operand's axes overlap
    # (`overlap=` on its plan: a FIR's signal, a convolution's image) folds `R x V` cells a thread (`win=RxV`),
    # straight-line, each operand's distinct elements over the thread's block loaded once (16-byte vectors where the
    # layout proves them), sized from the register file (`win_regs`, `.minnctapersm` = `blocks_per_sm`): FFMA per
    # load at the schedule's planned ratio (`win_ffma_ldg`), no more loads than planned, no integer divide or
    # remainder, no spill, ptxas within the planned registers. OFF (`.off-window-tile`): one cell a thread, both
    # operands loaded every tap (0.5 FFMA a load).
    'window-tile': dict(rule=True, applies_on="plan.kind == 'window'", on=[
        ('FFMA (or FMUL) per global load at least 85 % of the schedule`s (`win_ffma_ldg`; one cell a thread: 0.5)',
         '100 * (sass.hot.ffma + sass.hot.fmul) * plan.win_loads >= 85 * plan.win_r * plan.win_v * plan.k * sass.hot.ldg'),
        ('loads per cell as planned: at most `win_loads` a thread (LLVM may only merge them)',
         'sass.hot.ldg <= plan.win_loads'),
        ('the window by 16-byte loads (LDG.128)', 'sass.hot.ldg128 > 0'),
        ('every product unrolled: R*V*K FFMA (or FMUL) a thread', 'sass.ffma + sass.fmul >= plan.win_r * plan.win_v * plan.k'),
        ('no integer divide or remainder: every tap a constant offset of the block`s base', 'ptx.div_rem == 0'),
        ('ptxas within the register file the geometry was sized for: its blocks an SM resident, no spill',
         'occ.blocks_per_sm >= plan.blocks_per_sm and ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="plan.kind == 'naive' and plan.get('overlap', '') != ''", off=[
        ('one cell a thread: a load of each operand a tap (FFMA per load at most 1)',
         '(sass.ffma + sass.fmul) <= sass.ldg')]),
    # fill-along-k `k-groups` (mojo-gaps root cause 1): an under-filled one-cell kernel on the free face (`kg=` on its
    # plan: the decode step's retained K / V row, one 256-thread block a matrix before) cuts each cell's fold inside the
    # block — `kg` groups of `block / kg` cells, group q folding the q-th `k / kg` run in order — and a shared-memory
    # tree of log2(kg) barriers combines the partials before one plain store: no atomic, no zero pass, one unsplit
    # launch over `kg` times the blocks (it merges: `horizontal`). OFF (`.off-k-groups`): one chain a cell, no barrier.
    'k-groups': dict(rule=True, applies_on="plan.kind == 'naive' and plan.get('kg', 1) > 1", on=[
        ('the tree: a barrier a level (log2 kg BAR.SYNC)', 'sass.bar >= plan.kg.bit_length() - 1'),
        ('the partials meet in shared memory: STS and LDS', 'sass.sts >= 1 and sass.lds >= 1'),
        ('no atomic: the cell is stored once, plainly', 'sass.red + sass.redg + sass.atom + sass.atomg == 0'),
        ('every cell once: blocks x cells a block = the site`s cells', 'plan.gx * plan.block == plan.rows * plan.c * plan.kg'),
        ('a group folds k / kg steps: at least that many FFMA (or FMUL) a thread', 'sass.ffma + sass.fmul >= plan.k // plan.kg'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="plan.kind == 'naive' and plan.get('kg', 1) == 1 and plan.get('combine', '') == 'none'", off=[
        ('one chain a cell: no tree barrier', 'sass.bar == 0')]),
    # gemv-stream `vec-cells`: a streaming one-thread-per-cell kernel (`cells=` on its plan) whose layout proves the
    # 16-byte load of `b` folds `cells` adjacent lanes a thread — one LDG.128 of `b` and one load of `a` a `k` step,
    # `cells` FFMA each, the trip's loads issued before its FMAs. OFF (`.off-vec-cells`): one cell a thread, a
    # 4- / 2-byte load of `b` and one of `a` per FFMA.
    'vec-cells': dict(rule=True, applies_on="plan.kind == 'naive' and plan.get('cells', 1) > 1", on=[
        ('b is read 16 bytes a load: LDG.128 in the hot loop, no more scalar loads (a) than vectors (b)',
         'sass.hot.ldg128 > 0 and sass.hot.ldg - sass.hot.ldg128 <= sass.hot.ldg128'),
        ('`cells` products per vector of b (FFMA, or FMUL + FADD on a separate-step face)',
         'sass.hot.ffma + sass.hot.fmul >= plan.cells * sass.hot.ldg128'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="plan.kind == 'naive' and plan.get('cells', 0) == 1", off=[
        ('one cell a thread: no 16-byte load of b', 'sass.hot.ldg128 == 0')]),
    # gemv-stream `stream-fly`: a streaming one-thread-per-cell site's split grid puts a block on every SM and keeps
    # the part's in-flight knee (`knee=`, calib.cu bw `fly`) in flight on each (`fly_sm=`: `NAIVE_UNROLL` loads of
    # `cells · e_b` bytes a thread). OFF: the warp fill (`fill-wave`) alone. A `tile-post` site (`post=1`) on a free
    # face is checked unsplit too: its split is a workspace whose reduce runs the epilogue, launched through its table
    # (cross-arch 3a8e654f: the B1 decode's O projection planned S 64 ran its ordered 16-block kernel on the H100).
    'stream-fly': dict(rule=True, applies_on="plan.kind == 'naive' and 'knee' in plan and (plan.combine in ('atomic', 'splitk')"
                       " or (free and plan.get('post', 0) == 1))", on=[
        ('a block on every SM', 'plan.gx * plan.gy * plan.S >= occ.sms'),
        ('the knee in flight on every SM the grid uses (or the wave holds no more)',
         'plan.fly_sm >= plan.knee or plan.gx * plan.gy * plan.S >= occ.blocks_per_sm * occ.sms'),
        ('the trip`s loads in flight together: at least as many loads as k steps unrolled before the first FFMA',
         'sass.hot.ldg >= 8 or plan.k // plan.S < 8')]),
    # TMA `bulk-stage`: on a part with the bulk-copy engine (`Caps::bulk`), the warp TF32 mma tile's panels
    # (`stage=bulk`) are copied by one warp's `cp.async.bulk` row copies (UBLKCP), each stage's bytes counted on a
    # transaction barrier every thread waits on (SYNCS.ARRIVE.TRANS64 / SYNCS.PHASECHK.TRANS64). OFF
    # (`.off-bulk-stage`): every thread's 16-byte cp.async (LDGSTS).
    'bulk-stage': dict(rule=True, applies_on="plan.kind == 'mma' and plan.get('stage') == 'bulk'", on=[
        ('the panels by the bulk-copy engine: UBLKCP and transaction barriers (SYNCS), no LDGSTS',
         "sass.get('ublkcp', 0) > 0 and sass.get('syncs', 0) > 0 and sass.ldgsts == 0"),
        ('mma.sync in the hot loop (HMMA)', 'sass.hot.hmma > 0'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="plan.kind == 'mma' and plan.get('set') == 'tf32|f32' and 'stage' not in plan", off=[
        ('cp.async panels: LDGSTS, no UBLKCP', "sass.ldgsts > 0 and sass.get('ublkcp', 0) == 0")]),
    # hopper-wgmma-tma `wgmma-ws` (R2 / K2): the Hopper TF32 site as a warp-specialized `wgmma` kernel
    # (`ws=1 stage=tma boxes=<n>`): one producer warpgroup copies each stage as whole tensor boxes (UTMALDG, one per
    # box, onto a full barrier: SYNCS) and rounds the `aT` box once; consumers issue bk/8 HGMMA a trip with no block
    # barrier in the loop. OFF (`.off-wgmma-ws`): the S53 kernel (every warp's cp.async: LDGSTS).
    'wgmma-ws': dict(rule=True, applies_on="plan.kind == 'wgmma' and plan.get('ws') == 1", on=[
        ('the stage as tensor boxes: one UTMALDG a box on each issue path (the producer`s issue block may be '
         'duplicated by LLVM), transaction barriers, no LDGSTS',
         "sass.get('utmaldg', 0) > 0 and sass.get('utmaldg', 0) % plan.boxes == 0 and sass.get('syncs', 0) > 0 "
         "and sass.ldgsts == 0"),
        ('bk/k HGMMA a trip of the hot loop (k 8 TF32, 16 the 16-bit `op`), no block barrier in it',
         "sass.hot.hgmma == plan.bk // (16 if 'op' in plan else 8) and sass.hot.bar == 0"),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="plan.kind == 'wgmma' and plan.get('ws') != 1", off=[
        ('cp.async panels: LDGSTS, no UTMALDG', "sass.ldgsts > 0 and sass.get('utmaldg', 0) == 0")]),
    # hopper-launch `ws-persist`: the warp-specialized kernel on a persistent grid (`persist=<ctas> tiles=<n>`): the
    # launch is `ctas` CTAs (sms x residency), each walking its tiles on one stage ring — the hot loop still the
    # k-step's (bk/8 HGMMA, no block barrier), no spill. OFF (`.off-ws-persist`): a CTA a tile (grid = tiles).
    'ws-persist': dict(applies_on="plan.kind == 'wgmma' and plan.get('ws') == 1 and 'persist' in plan", on=[
        ('the grid is the persistent CTAs', 'launch.gx * launch.gy == plan.persist and plan.persist < plan.tiles'),
        ('one CTA an SM at most (residency)', 'plan.persist <= occ.blocks_per_sm * occ.sms'),
        ('bk/k HGMMA a trip of the hot loop, no block barrier in it',
         "sass.hot.hgmma == plan.bk // (16 if 'op' in plan else 8) and sass.hot.bar == 0"),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="plan.kind == 'wgmma' and plan.get('ws') == 1 and 'persist' not in plan", off=[
        ('a CTA a tile', "launch.gx * launch.gy == ((plan.rows // plan.n) * (plan.c // (64 * plan.groups)) if 'op' not in "
                         "plan else (plan.rows // (64 * plan.groups)) * (plan.c // plan.n))")]),
    # wgmma-16bit `wgmma16`: a bf16 / f16 site on the warpgroup product (`op=m64n<N>k16.<fmt>`, the `wgmma-ws` tile
    # family): `c = a·b` as stored — `a` from a K-major descriptor (`a_home=smem`: no shared load of `a` in the hot
    # loop) or from registers (`a_home=regs`: its f32 fragments loaded and rounded, F2FP), `b` from a descriptor
    # (`bt=1` K-major, else MN-major) — bk/16 HGMMA a trip, the stage as tensor boxes, no warp mma (HMMA). OFF
    # (`.off-wgmma16`): the warp `mma.sync.m16n8k16` tile (HMMA, no HGMMA).
    'wgmma16': dict(rule=True, applies_on="plan.kind == 'wgmma' and 'op' in plan", on=[
        ('16-bit wgmma in PTX, HGMMA in SASS, no HMMA', 'ptx.wgmma > 0 and sass.hgmma > 0 and sass.hmma == 0'),
        ('bk/16 HGMMA a trip of the hot loop, no block barrier in it',
         'sass.hot.hgmma == plan.bk // 16 and sass.hot.bar == 0'),
        ('the stage as tensor boxes: UTMALDG, transaction barriers, no LDGSTS',
         "sass.get('utmaldg', 0) > 0 and sass.get('syncs', 0) > 0 and sass.ldgsts == 0"),
        ("`a`'s home: a descriptor reads it (no LDS in the hot loop) or its f32 fragments are loaded and rounded",
         "(plan.a_home == 'smem' and sass.hot.lds == 0) or (plan.a_home == 'regs' and sass.hot.lds > 0)"),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        applies_off="'bf16|f32' in plan.get('set', '') or 'f16|f32' in plan.get('set', '')", off=[
        ('no 16-bit wgmma: the warp tile', "'op' not in plan or not plan.op.startswith('m64n')")]),
    # hopper-wgmma-tma `ws-regs` (R3): the producer warpgroup gives registers to the consumers (`regs=<p>/<c>`:
    # USETMAXREG DEALLOC + TRY_ALLOC). OFF: no USETMAXREG, the even share (a smaller `n`).
    'ws-regs': dict(applies_on="plan.kind == 'wgmma' and plan.get('ws') == 1 and 'regs' in plan", on=[
        ('register reallocation: USETMAXREG (producer down, consumers up)', "sass.get('usetmaxreg', 0) == 2")],
        applies_off="plan.kind == 'wgmma' and plan.get('ws') == 1 and 'regs' not in plan", off=[
        ('no reallocation', "sass.get('usetmaxreg', 0) == 0")]),
    # site-geometry `row-split` (D1): a retained site's one-row pass takes the fold chooser — the row zeroed and one
    # launch whose partials add into it (a part without the atomic split: the workspace split and its reduce) —
    # instead of one block over the row (decode: grid 1x1x256 per trip).
    'row-split': dict(applies="plan.kind == 'tile' and plan.rows == 1 and plan.combine != 'none'", on=[
        ('the row runs on more than one CTA (S partitions or stream-K CTAs)', 'plan.S > 1 or plan.ctas > 1'),
        ('its partials add into a zeroed row (atomic, stream-K) or a reduced workspace (splitk)',
         'host.calls.zero >= 1 if plan.combine != "splitk" else host.calls.alloc + host.calls.arena >= 1')],
        note='a whole one-row site (GEMV) takes the same split; the retained row: diff the `.off-row-split` arm'),
    # site-geometry `fit-first` (R1): an FMA tile whose thread grid outgrows its rows reshapes (`ty` halved, `tx`
    # doubled, threads kept) when that alone gives every SM a block, before the fill step halves its threads (convmc on
    # the 4090: 784 blocks of 2 warps -> 196 of 8). `.off-fit-first`: the shrink first.
    # Applies where the derived 256-thread block (16 x 16 on every profiled part) is taller than the rows and its
    # reshaped grid alone fills the SMs.
    'fit-first': dict(applies=TILE + " and plan.rows < 16 * plan.tm and plan.rows * plan.c >= 256 * plan.tm * plan.tn"
                      " * occ.sms", on=[
        ('the block keeps its threads, fits the rows, and every SM has a block',
         'plan.block >= 256 and plan.ty * plan.tm <= plan.rows and plan.gx * plan.gy >= occ.sms'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        off=[('the shrink first: the block loses threads', 'plan.block < 256')]),
    # site-geometry `tf32-radix` (R2): a mixed-radix site whose products admit TF32 takes the `mma.sync` tile, its
    # digit-affine operands copied by 4-byte `cp.async`, its digit-affine output stored cell by cell (never `wgmma`).
    # `.off-tf32-radix`: the FFMA radix tile (convmc_tf32 today: `sass.hot.ffma=512`, no HMMA).
    'tf32-radix': dict(applies_on="plan.kind == 'mma' and plan.radix != ''", on=[
        ('tensor-core instructions in PTX: mma.sync', 'ptx.mma > 0'),
        ('HMMA in SASS', 'sass.hmma > 0'),
        ('the digit-affine panels stream with cp.async', 'ptx.cp_async > 0')],
        applies_off="plan.radix != '' and plan.set == 'tf32|f32'", off=[
        ('the FFMA radix tile: no mma.sync', "ptx.mma == 0 and plan.kind == 'tile'")]),
    # site-geometry B4 / ADR-0034 D1: a `--geom=` candidate (knobs.json: tm, tn, warps, bk, stages; wgmma wg_n,
    # wg_groups) replaces the derived tile where the site takes it; every candidate is checked as its plan line says.
    'geom': dict(applies="plan.kind in ('tile', 'wgmma')", on=[
        ('stages >= 2 stream with cp.async, register staging has none',
         "plan.kind != 'tile' or (plan.stages >= 2) == (ptx.cp_async > 0)"),
        ('the derived blocks/SM are resident at ptxas registers + smem', 'occ.blocks_per_sm >= plan.blocks_per_sm'),
        ('no spill', 'ptxas.spill_st == 0 and ptxas.spill_ld == 0')],
        note='candidate vs table row: diff the arm (`--geom=<knob>=<value>`, emission hash)'),
    'cpu-tiling': dict(host=True, applies='host.cpu == 1 and host.obj.insns > 0', on=[
        ('the CPU build vectorizes on ymm', 'host.obj.ymm_ops > 0'),
        ('the CPU build has the parallel entry', 'host.par > 0')]),
}
