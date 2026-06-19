# Provably Transformers Harness Multi-Concept Word Semantics for Efficient In-Context Learning

Official Implementation of **Provably Transformers Harness Multi-Concept Word Semantics for Efficient In-Context Learning**.

This repository contains a reader-friendly reproduction entry point plus the original long-running scripts from the private `DL` working directory.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 reproduce_figures.py
```

The command writes:

- `Figures/multiconcept_icl_demo.png`
- `Figures/multiconcept_icl_demo.json`

The quick script trains a compact residual attention retriever on synthetic multi-concept word semantics and plots training loss, ID/OOD 0-1 error, correct-token attention, and learned projection dynamics.

## Reproduced Figure

![Reproduced multi-concept ICL figure](Figures/multiconcept_icl_demo.png)

## Repository Layout

- `reproduce_figures.py`: self-contained, deterministic CPU reproduction for a smoke-test figure.
- `src/legacy/`: paper-scale scripts copied from the original `DL` codebase. These scripts preserve the original hard-coded experiment settings and can be used for longer runs.
- `CITATION.bib`: BibTeX entry for the paper.

## Citation

If this code is useful, please cite:

```bibtex
@inproceedings{NEURIPS2024_73efab19,
  author = {Bu, Dake and Huang, Wei and Han, Andi and Nitanda, Atsushi and Suzuki, Taiji and Zhang, Qingfu and Wong, Hau-San},
  booktitle = {Advances in Neural Information Processing Systems},
  doi = {10.52202/079017-2024},
  editor = {A. Globerson and L. Mackey and D. Belgrave and A. Fan and U. Paquet and J. Tomczak and C. Zhang},
  pages = {63342--63405},
  publisher = {Curran Associates, Inc.},
  title = {Provably Transformers Harness Multi-Concept Word Semantics for Efficient In-Context Learning},
  url = {https://proceedings.neurips.cc/paper_files/paper/2024/file/73efab19ebde03ff0958f4f155483f57-Paper-Conference.pdf},
  volume = {37},
  year = {2024}
}
```
