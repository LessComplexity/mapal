# Compilation as a map of the category IR onto a machine graph

`paper.tex` — the concept on its own, with no reference to the project's decision records or code: flows (the category IR with products dissolved),
machine graphs (executors, places, reach edges, move edges), maps and their five laws, and four results with
proofs: faithfulness, composition, naturality, tightening.

`paper.pdf` — a **reading copy**, 11 pages: `paper.tex` converted to HTML (math typeset by MathJax) and printed to
PDF with the browser, because no TeX engine could be run on the machine it was written on. The text, numbering
and formulas are the source's; the typography is not LaTeX's.

For the typeset version build the source: `tectonic paper.tex`, or `pdflatex paper.tex` twice. It uses only
`amsmath`, `amssymb`, `amsthm`, `geometry`, `hyperref`. **The LaTeX itself has not been compiled yet**;
its structure was checked mechanically (environments and braces balance, every `\ref` and `\cite` resolves), so
expect at most small fixes on the first build.

The proofs are on paper, not mechanized. The code they describe is `crates/mapal-place` (`graph.rs`, `map/`); the
operational model is `docs/components/place/ARCHITECTURE.md`; the short form is `docs/spec/category-ir.md` §8.6.
