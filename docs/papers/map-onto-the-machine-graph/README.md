# Compilation as a map of the category IR onto a machine graph

`paper.tex` — the concept on its own, with no reference to the project's decision records or code: flows (the category IR with products dissolved),
machine graphs (executors, places, reach edges, move edges), maps and their five laws, and four results with
proofs: faithfulness, composition, naturality, tightening.

`paper.pdf` — a **reading copy**, 10 pages: `paper.tex` converted to HTML (math typeset by MathJax 3 CHTML) and
printed to PDF with headless Chromium, because no TeX engine is installed on this machine. The text, numbering,
cross-references and formulas are the updated `paper.tex`'s (7 December 2026); the typography is not LaTeX's.

For the typeset version build the source: `tectonic paper.tex`, or `pdflatex paper.tex` twice. It uses only
`amsmath`, `amssymb`, `amsthm`, `geometry`, `hyperref`. **The LaTeX itself has not been compiled yet**;
its structure was checked mechanically (environments and braces balance, every `\ref` and `\cite` resolves), so
expect at most small fixes on the first build.

The proofs are mechanized in Lean 4 (4.36.0 core, no Mathlib, zero `sorry`, standard axioms only) in
`formal/mapal-place/` (`lake build && lake env lean Check.lean` verifies all core theorems plus zero-byte tokens,
CSE merging, `fuse` clock preservation, and pipelined periodic loops). Both `paper.tex` and the `paper.pdf` reading
copy reflect every theorem and correction from the mechanization (rebuild with `tectonic` or `pdflatex` when a TeX
engine is available for native LaTeX typesetting). The code they describe is `crates/mapal-place` (`graph.rs`, `map/`);
the operational model is `docs/components/place/ARCHITECTURE.md`; the short form is `docs/spec/category-ir.md` §8.6.
