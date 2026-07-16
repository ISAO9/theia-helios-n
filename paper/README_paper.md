# HELIOS-N — Seismica submission package

Compiles with **pdflatex** (Seismica submission template).

## Files
- `seismica_manuscript.tex` — the manuscript (edit this).
- `mybibfile.bib` — bibliography (web-verified; a few fields flagged `% [verify]`).
- `seismica.cls`, `abbrvnat_seismica_upcasetitle.bst`, `banner.png`, `empty.png` — template assets (do not edit `seismica.cls`).
- `figures/` — all seven figures are the **real** results/schematics (no placeholders remain).
- `seismica_manuscript_preview.pdf` — a compiled preview with all figures embedded.

## Compile
**Overleaf (recommended):** open the Seismica template
(https://www.overleaf.com/latex/templates/seismica/bvnbjbkycdjb), replace its
`.tex` with `seismica_manuscript.tex` and its `.bib` with `mybibfile.bib`, upload
the `figures/` files, and compile with pdfLaTeX.

**Local:**
```
pdflatex seismica_manuscript
bibtex   seismica_manuscript
pdflatex seismica_manuscript
pdflatex seismica_manuscript
```

## Replace the placeholder figures
Copy your real Colab/Drive PDFs into `figures/` with these exact names (the
`.tex` references them without extension, so pdfLaTeX will prefer the `.pdf`):
- `03_helios_n_snr_gain_n2n.pdf`  (Fig. 2)
- `03_helios_n_example_3c_n2n.pdf` (Fig. 3)
- `03_helios_n_spectrograms_n2n.pdf` (Fig. 4)
- `05_helios_n_detection_gain.pdf` (Fig. 5)
Figures 1 (`04_helios_n_ablation_summary.pdf`), the concept diagram (`06_helios_n_n2n_concept.pdf`) and the architecture diagram (`07_helios_n_architecture.pdf`) are already real. Only the four result figures above are placeholders.

## Before submitting — checklist status
Done: abstract (English, <200 words, no refs), non-technical summary, CRediT
author-contributions, Data & Code Availability, Competing Interests, references
with DOIs (APA via the Seismica .bst), figures in-text, main text ~4,600 words
(well under 10,000); 7 figures + 1 table (within the 10 display-item limit).

To finish:
- **ORCID** — insert the corresponding author's ORCID in the `\orcid{}` field
  (required; currently a placeholder).
- **Zenodo DOI** — archive the code snapshot and add its DOI to the Data & Code
  Availability statement (GitHub is not a persistent repository).
- **Verify references** — confirm the `% [verify]` entries in `mybibfile.bib`
  (Saad 2020/2022 author lists, Birnie/Wang pages/DOI, van den Ende arXiv id,
  Withers pages) against the publishers.
- **Report type** — submit as a research Article. (For a shorter Report, add the
  `report` class option and a `\reporttype{}`.)
- **Comments to editor** — include the main-text word count (~4,600) and suggest
  reviewers.
- Replace the four placeholder figures (above).
