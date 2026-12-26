# Geometry–Semantics Co-Driven Single-View 3D Restoration and Understanding

Companion repository for the PhD dissertation *Geometry–Semantics Co-Driven Single-View 3D Restoration and Understanding* (author: Huang Wenquan; supervisor: Li Teng).

Contents: core code for each chapter, sample inputs (6 damage levels × 6 cultural-heritage categories), per-case evaluation records, summary tables, and selected figures.

Archived on Mendeley Data: DOI [10.17632/dz6dmtmvks.1](https://doi.org/10.17632/dz6dmtmvks.1).

```
code/ch3_geometry_priors/   Ch.3 multi-prior geometric constraints (depth / normal / boundary) + Gaussian refinement
code/ch3_rendering/         Ch.3 dataset rendering and camera utilities
code/ch4_gacnet/            Ch.4 PCN-8 adaptation and asset scripts for GACA / GAC-Net
code/tools/                 Figure generation scripts
data/sample_inputs/         Sample .npz inputs (see DATA.md for the field schema)
results/ch5_ablation/       Ch.5 per-case ablation records (JSON)
figures/                    Selected figures (≤1600 px wide, no real heritage photographs)
```

Quick start:

```bash
pip install -r requirements.txt
python scripts/verify_manifest.py
```

Notes and limitations:

- This is a **curated** release, not a one-click reproduction package: training weights, third-party models (SAM ViT-B, SnowflakeNet extensions) and the full datasets are not included and must be obtained under their own licences.
- Code is trimmed per chapter; it was not re-run end-to-end before release. Where numbers differ from the dissertation, the dissertation prevails.
- Figures containing real heritage photographs are excluded due to image-rights restrictions.

The dissertation PDF is not included, in line with institutional policy.

Licence: MIT for code, CC BY 4.0 for data and results. See `LICENSE` and `LICENSE-DATA.md`. Citation: `CITATION.cff`.
