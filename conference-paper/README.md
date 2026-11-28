# OpenSourceLens — IEEE Conference Paper Package

This directory contains the camera-ready **IEEEtran** 2-column conference manuscript, verified BibTeX bibliography, reproducible vector figures, and compiled PDF publication.

## Publication Details

- **Title:** *Beyond Vanity Metrics: An Empirical Study of Statistical Integrity, Cross-Repository NLP Generalization, and Resolution Predictability in Open-Source Software Ecosystems*
- **Authors:** Arnav Gupta, Shaurya Rastogi
- **Affiliation:** Bennett University, Greater Noida, India
- **Contact:** `arnav.guptaa2020@gmail.com`
- **Format:** IEEE Conference 2-column format (`IEEEtran.cls`), 10 pages compiled.

## File Inventory

- `OpenSourceLens_Conference_Paper.pdf` / `main.pdf` — Complete compiled publication PDF (10 pages, vector figures, zero orphan pages).
- `main.tex` — Complete IEEE conference manuscript source (`\documentclass[conference]{IEEEtran}`).
- `references.bib` — 15 verified, peer-reviewed BibTeX citations (`IEEEtran.bst`).
- `generate_figures.py` — Reproducible `matplotlib` script generating all four publication figures directly from verified evaluation artifacts in `data/processed/evaluation/` and `models/`.
- `figures/` — Vector PDF (`.pdf`) and 300-DPI PNG (`.png`) publication figures:
  - `fig1_framework.pdf` — Guarded OSS analytical framework architecture (`v2026.2`).
  - `fig2_classification_loro.pdf` — DistilBERT truncation decay by length quartile & strict LORO abstention transfer.
  - `fig3_retrieval_calibration.pdf` — Dense (`all-MiniLM-L6-v2`) vs.\ lexical TF-IDF retrieval & cosine threshold calibration.
  - `fig4_resolution_feasibility.pdf` — ANOVA Type-III variance attribution (`71.11%` Repository Governance) & pooled vs.\ within-repo $R^2$ collapse.

## Compiling Locally via Tectonic (Recommended)

```powershell
cd conference-paper
& "$env:LOCALAPPDATA\Programs\tectonic\tectonic.exe" -X compile main.tex
Copy-Item main.pdf OpenSourceLens_Conference_Paper.pdf
```

## Compiling on Overleaf

1. Zip the entire `conference-paper/` directory (`main.tex`, `references.bib`, and `figures/*.pdf`).
2. In Overleaf, click **New Project → Upload Project** and upload the `.zip` archive.
3. Ensure the compiler is set to **pdfLaTeX** (default) with `main.tex` as the main document.

## Compiling Locally (TeX Live / MiKTeX)

```bash
cd conference-paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Regenerating Figures

```powershell
.\.venv\Scripts\python.exe conference-paper\generate_figures.py
```
