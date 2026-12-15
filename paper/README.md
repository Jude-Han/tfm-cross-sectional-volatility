# Paper (ICAIF / ACM sigconf style)

- `main.tex` — the paper (English). Build: `latexmk -pdf main.tex` (or pdflatex → bibtex → pdflatex ×2). Overleaf works as is (acmart is built in).
- `references.bib` — all DOIs checked against Crossref; arXiv IDs checked against arXiv.
- `figures/*.pdf` — made by `python scripts/make_paper_figures.py` from `results/` (run from the repo root).
- `tables/*.tex` — table bodies generated from `results/` with the same loss-ratio / DM code; they are pasted into `main.tex` (marked `% --- generated`).
- Author: Joonhyung Han (Computer Science and Engineering, Seoul National University). For a double-blind submission add the `anonymous` class option.
- Repository: https://github.com/Jude-Han/tfm-cross-sectional-volatility (linked from the Introduction).
