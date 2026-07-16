# Publishing to GitHub and minting a Zenodo DOI

Two short workflows. Do **A** (GitHub) once, then **B** (Zenodo) once.

Repository name suggestion: `theia-helios-n`. Replace `<user>` with your GitHub
account (e.g. `ISAO9`) everywhere.

---

## A. Push the repository to GitHub

Large files (model weights `.pt`, STEAD `.hdf5/.csv`) are **not** committed
(`.gitignore` excludes them); attach them to the Release / Zenodo instead.

```bash
cd THEIA

git init -b main
git add .
git commit -m "HELIOS-N v1.0.0: code, Colab notebook, manuscript and figures"

# create an EMPTY repo named theia-helios-n on github.com first, then:
git remote add origin https://github.com/<user>/theia-helios-n.git
git push -u origin main

# tag a release
git tag v1.0.0
git push origin v1.0.0
```

Then, on GitHub, **Create a new release** from tag `v1.0.0`. Optionally attach the
trained weights (`helios_n_selfsup_n2n_best.pt`, `helios_n_selfsup_polar_best.pt`,
`helios_n_selfsup_tf_best.pt`, `helios_n_supervised_best.pt`) so results are
reproducible without retraining.

Replace every `zenodo.XXXXXXX` placeholder (in `README.md`, `CITATION.cff`,
`.zenodo.json`, and `paper/seismica_manuscript.tex`) with the real DOI once you
have it (step B).

---

## B. Mint the Zenodo DOI

Recommended: **GitHub ↔ Zenodo integration** (gives a permanent "concept" DOI
that always points to the latest version — cite the concept DOI in the paper).

1. Sign in at https://zenodo.org (log in with GitHub or ORCID).
2. Go to https://zenodo.org/account/settings/github/ and toggle the switch
   **ON** for `<user>/theia-helios-n`.
3. Back on GitHub, publish the release `v1.0.0` (step A). Zenodo automatically
   archives it and issues a DOI.
4. On the Zenodo record, confirm the metadata (imported from `.zenodo.json`):
   title, author (Isao Kurosawa, IVXA, Japan), license **MIT**, keywords.
5. Copy the **concept DOI** (`10.5281/zenodo.XXXXXXX`) into `README.md`,
   `CITATION.cff`, `.zenodo.json`, and the manuscript's Data & Code Availability
   section; commit and (optionally) cut a `v1.0.1` if you want the DOI inside the
   archived tree.

### Alternative — reserve the DOI first
If you want the DOI in the paper before releasing: on Zenodo click
**New upload → Reserve DOI**, fill metadata, upload a zip of this repo (and the
weights), paste the reserved DOI into the files above, then **Publish**.

---

## What goes where

| Item | git repo | GitHub Release / Zenodo |
|------|:--------:|:-----------------------:|
| `src/`, `paper/`, notebook, metadata | ✅ | (in the archived zip) |
| trained weights `models/*.pt` | ❌ (gitignored) | ✅ attach |
| STEAD `data/*.hdf5,*.csv` | ❌ (not redistributed) | ❌ (download from source) |
