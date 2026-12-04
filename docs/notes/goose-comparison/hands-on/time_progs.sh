#!/bin/sh
# One wall-clock per step for each of the four programs (smoke, busy machine, not a result).
G=.claude/sprints/goose-compare/goose-release/goose-v2026.5-linux-x64/goose
ms() { echo $(( ($(date +%s%N) - $1) / 1000000 )); }
for p in p1_mapsum p2_matmul p3_tree p4_strings; do
  t=$(date +%s%N); $G -O2 -o $p.c $p.goose 2>/dev/null; c=$(ms $t)
  t=$(date +%s%N); $G build -O2 -o $p $p.goose 2>/dev/null; b=$(ms $t)
  t=$(date +%s%N); ./$p > $p.native.out; r=$(ms $t)
  t=$(date +%s%N); $G -O2 $p.goose > $p.jit.out 2>/dev/null; j=$(ms $t)
  same=$(cmp -s $p.native.out $p.jit.out && echo same || echo DIFFER)
  echo "$p goose->C=${c}ms build(goose+cc -O2)=${b}ms native-run=${r}ms jit(compile+run)=${j}ms native/jit-output=$same C-lines=$(wc -l < $p.c)"
done
