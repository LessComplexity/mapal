/* Explicit CUDA Graph capture, parameter update and replay for GPU loops.
 * Included by `mapal_gpu.c` before `mapal_gpu_fills.inc`; not compiled on its own.
 *
 * Lifecycle per loop id:
 *   Trip 0 (G_WARMUP): runs directly so `mapal_gpu_site` candidate trials and
 *     first-trip workspace allocations finish cleanly.
 *   Trip 1 (G_RECORD): records every stream-0 kernel / zero-kernel into an
 *     explicit `CUgraph` via `cuGraphAddKernelNode`, instantiates + uploads +
 *     launches at the first `d2h`/`sync`/`graph_end`.
 *   Trip 2+ (G_REPLAY): compares each op against the recorded sequence:
 *     - identical args/grid -> 0 CUDA calls (~5 ns memcmp);
 *     - same kernel/block/smem/nptr with changed grid or scalar args (e.g.
 *       decode `position`) -> `cuGraphExecKernelNodeSetParams`;
 *     - topology mismatch (e.g. guard branch took a different path) ->
 *       executes ops[0..cursor) directly, executes the mismatched op, and
 *       disables the graph for this loop (100% sound on arbitrary CFG).
 *     At `d2h`/`sync`/`graph_end`: ONE `cuGraphLaunch(exec, streams[0])`.
 *
 * Env: MAPAL_GPU_GRAPH=0 disables CUDA Graphs completely. */

enum {
  G_WARMUP = 0,
  G_RECORD = 1,
  G_REPLAY = 2,
  G_DISABLED = 3
};

struct graph_op {
  CUfunction fn;
  uint32_t gx, gy, block, smem, nptr;
  uint64_t vals[32];
  CUgraphNode node;
};

struct graph_slot {
  uint64_t id;
  int state;
  int closed_segment;
  int saw_trial;
  CUgraph graph;
  CUgraphExec exec;
  CUgraphNode prev;
  struct graph_op *ops;
  uint32_t n_ops, cap_ops, cursor;
  uint32_t n_upd;
  double upd_ms;
};

#define MAPAL_GPU_MAX_GRAPHS 64
static struct graph_slot graph_slots[MAPAL_GPU_MAX_GRAPHS];
static uint32_t n_graph_slots;
static struct graph_slot *active_graph;
static int graph_enabled_cache = -1;

static int graph_enabled(void) {
  if (graph_enabled_cache < 0) {
    const char *e = getenv("MAPAL_GPU_GRAPH");
    if (e && !strcmp(e, "0"))
      graph_enabled_cache = 0;
    else if (e && !strcmp(e, "1"))
      graph_enabled_cache = 1;
    else
      /* On non-PDL parts (sm_80/sm_86/sm_89), CUDA Graphs eliminate host
       * launch overhead (+9.5 us/tok on fast host, larger on slow hosts). On
       * PDL parts (sm_90+/sm_120), ungraphed cuLaunchKernelEx PDL overlaps
       * kernel tails with host launch hiding; override via MAPAL_GPU_GRAPH=1. */
      graph_enabled_cache = (flags & PDL) ? 0 : 1;
  }
  return graph_enabled_cache && trace != 1;
}

static struct graph_slot *graph_slot_of(uint64_t id) {
  for (uint32_t i = 0; i < n_graph_slots; i++)
    if (graph_slots[i].id == id)
      return &graph_slots[i];
  if (n_graph_slots >= MAPAL_GPU_MAX_GRAPHS)
    return 0;
  struct graph_slot *g = &graph_slots[n_graph_slots++];
  memset(g, 0, sizeof *g);
  g->id = id;
  g->state = G_WARMUP;
  return g;
}

static void graph_launch_op_direct(const struct graph_op *op) {
  void *args[32];
  for (uint32_t i = 0; i < op->nptr; i++)
    args[i] = (void *)&op->vals[i];
  CK(cuLaunchKernel(op->fn, op->gx, op->gy, 1, op->block, 1, 1, op->smem,
                    streams[0], args, 0));
  last_kernel[0] = 1;
  legacy_ops++;
  tot.n_launch++;
}

static void graph_destroy(struct graph_slot *g) {
  if (g->exec) {
    cuGraphExecDestroy(g->exec);
    g->exec = 0;
  }
  if (g->graph) {
    cuGraphDestroy(g->graph);
    g->graph = 0;
  }
  g->prev = 0;
  g->n_ops = 0;
  g->cursor = 0;
}

/* Abort an active recording/replay without losing any work already accepted
 * by the graph in this trip: replays ops[0..limit) directly, destroys the
 * graph, and marks it disabled (or warmup if triggered by a candidate trial). */
static void graph_abort(int to_warmup) {
  struct graph_slot *g = active_graph;
  if (!g || g->closed_segment)
    return;
  if (g->state == G_RECORD) {
    for (uint32_t i = 0; i < g->n_ops; i++)
      graph_launch_op_direct(&g->ops[i]);
    graph_destroy(g);
    g->state = to_warmup ? G_WARMUP : G_DISABLED;
    g->closed_segment = 1;
  } else if (g->state == G_REPLAY) {
    for (uint32_t i = 0; i < g->cursor; i++)
      graph_launch_op_direct(&g->ops[i]);
    graph_destroy(g);
    g->state = to_warmup ? G_WARMUP : G_DISABLED;
    g->closed_segment = 1;
  }
}

static void graph_mark_trial(void) {
  if (!active_graph)
    return;
  active_graph->saw_trial = 1;
  if (active_graph->state == G_RECORD || active_graph->state == G_REPLAY)
    graph_abort(1);
}

static void graph_disable_and_flush(void) {
  if (!active_graph || active_graph->closed_segment)
    return;
  if (active_graph->state == G_RECORD || active_graph->state == G_REPLAY)
    graph_abort(0);
}

static void graph_flush(void) {
  struct graph_slot *g = active_graph;
  if (!g || g->closed_segment)
    return;
  if (g->state == G_RECORD) {
    if (g->n_ops == 0)
      return;
    if (g->n_ops == 1) {
      graph_launch_op_direct(&g->ops[0]);
      graph_destroy(g);
      g->state = G_DISABLED;
      g->closed_segment = 1;
      return;
    }
#if CUDA_VERSION >= 12000
    CK(cuGraphInstantiate(&g->exec, g->graph, 0));
#else
    CK(cuGraphInstantiate(&g->exec, g->graph, 0, 0, 0));
#endif
    CK(cuGraphUpload(g->exec, streams[0]));
    CK(cuGraphLaunch(g->exec, streams[0]));
    last_kernel[0] = 1;
    legacy_ops++;
    tot.n_launch += g->n_ops;
    g->state = G_REPLAY;
    g->closed_segment = 1;
    if (trace)
      fprintf(stderr, "mapal_gpu_trace op=graph_inst id=%llu ops=%u\n",
              (unsigned long long)g->id, g->n_ops);
  } else if (g->state == G_REPLAY) {
    if (g->cursor == 0)
      return;
    if (g->cursor == g->n_ops) {
      CK(cuGraphLaunch(g->exec, streams[0]));
      last_kernel[0] = 1;
      legacy_ops++;
      tot.n_launch += g->n_ops;
      g->closed_segment = 1;
      if (trace)
        fprintf(stderr, "mapal_gpu_trace op=graph_launch id=%llu ops=%u upd=%u upd_ms=%.3f\n",
                (unsigned long long)g->id, g->n_ops, g->n_upd, g->upd_ms);
    } else {
      graph_abort(0);
    }
  }
}

/* Intercept a stream-0 kernel launch with `nptr` 8-byte arguments.
 * Returns 1 if absorbed into the active graph (record or replay), 0 to run
 * directly via `cuLaunchKernel`. */
static int graph_kernel(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t block,
                        uint32_t smem, uint32_t nptr, const uint64_t *vals) {
  struct graph_slot *g = active_graph;
  if (!g || g->closed_segment || nptr > 32)
    return 0;
  if (g->state == G_RECORD) {
    if (g->n_ops == g->cap_ops) {
      uint32_t nc = g->cap_ops ? g->cap_ops * 2 : 64;
      struct graph_op *no = realloc(g->ops, nc * sizeof *no);
      if (!no) {
        graph_abort(0);
        return 0;
      }
      g->ops = no;
      g->cap_ops = nc;
    }
    struct graph_op *op = &g->ops[g->n_ops++];
    op->fn = fn;
    op->gx = gx;
    op->gy = gy;
    op->block = block;
    op->smem = smem;
    op->nptr = nptr;
    memcpy(op->vals, vals, nptr * sizeof(uint64_t));
    void *kargs[32];
    for (uint32_t i = 0; i < nptr; i++)
      kargs[i] = &op->vals[i];
    CUDA_KERNEL_NODE_PARAMS kp;
    memset(&kp, 0, sizeof kp);
    kp.func = fn;
    kp.gridDimX = gx;
    kp.gridDimY = gy;
    kp.gridDimZ = 1;
    kp.blockDimX = block;
    kp.blockDimY = 1;
    kp.blockDimZ = 1;
    kp.sharedMemBytes = smem;
    kp.kernelParams = kargs;
#if CUDA_VERSION >= 12030
    if ((flags & PDL) && g->prev) {
      CK(cuGraphAddKernelNode(&op->node, g->graph, 0, 0, &kp));
      CUgraphEdgeData ed;
      memset(&ed, 0, sizeof ed);
      ed.type = CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC;
      ed.from_port = CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC;
      CK(cuGraphAddDependencies(g->graph, &g->prev, &op->node, &ed, 1));
    } else {
      CK(cuGraphAddKernelNode(&op->node, g->graph, g->prev ? &g->prev : 0,
                              g->prev ? 1 : 0, &kp));
    }
#else
    CK(cuGraphAddKernelNode(&op->node, g->graph, g->prev ? &g->prev : 0,
                            g->prev ? 1 : 0, &kp));
#endif
    g->prev = op->node;
    return 1;
  }
  if (g->state == G_REPLAY) {
    if (g->cursor >= g->n_ops) {
      graph_abort(0);
      return 0;
    }
    struct graph_op *op = &g->ops[g->cursor];
    if (op->fn != fn || op->nptr != nptr || op->block != block ||
        op->smem != smem) {
      graph_abort(0);
      return 0;
    }
    if (op->gx != gx || op->gy != gy ||
        memcmp(op->vals, vals, nptr * sizeof(uint64_t)) != 0) {
      double tu = trace ? now_ms() : 0.0;
      op->gx = gx;
      op->gy = gy;
      memcpy(op->vals, vals, nptr * sizeof(uint64_t));
      void *kargs[32];
      for (uint32_t i = 0; i < nptr; i++)
        kargs[i] = &op->vals[i];
      CUDA_KERNEL_NODE_PARAMS kp;
      memset(&kp, 0, sizeof kp);
      kp.func = fn;
      kp.gridDimX = gx;
      kp.gridDimY = gy;
      kp.gridDimZ = 1;
      kp.blockDimX = block;
      kp.blockDimY = 1;
      kp.blockDimZ = 1;
      kp.sharedMemBytes = smem;
      kp.kernelParams = kargs;
      CK(cuGraphExecKernelNodeSetParams(g->exec, op->node, &kp));
      g->n_upd++;
      if (trace)
        g->upd_ms += now_ms() - tu;
    }
    g->cursor++;
    return 1;
  }
  return 0;
}

void mapal_gpu_graph_begin(uint64_t id) {
  if (!graph_enabled() || active_graph)
    return;
  struct graph_slot *g = graph_slot_of(id);
  if (!g || g->state == G_DISABLED)
    return;
  active_graph = g;
  g->closed_segment = 0;
  g->saw_trial = 0;
  g->cursor = 0;
  g->n_upd = 0;
  g->upd_ms = 0.0;
  if (g->state == G_RECORD) {
    if (init_state != 2) {
      active_graph = 0;
      return;
    }
    if (g->graph) {
      cuGraphDestroy(g->graph);
      g->graph = 0;
    }
    g->prev = 0;
    g->n_ops = 0;
    CK(cuGraphCreate(&g->graph, 0));
  }
}

void mapal_gpu_graph_end(uint64_t id) {
  if (!active_graph || active_graph->id != id)
    return;
  struct graph_slot *g = active_graph;
  if (!g->closed_segment)
    graph_flush();
  if (g->state == G_WARMUP)
    g->state = G_RECORD;
  active_graph = 0;
}
