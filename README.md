# Provably Transformers Harness Multi-Concept Word Semantics for Efficient In-Context Learning

Official Implementation of **Provably Transformers Harness Multi-Concept Word Semantics for Efficient In-Context Learning**.

This repository contains code for reproducing the simulation figures in the paper.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 reproduce_figures.py
```

The command writes:

- `Figures/Figure_2_learning_dynamics.png`

The default command uses the paper-scale simulation hyperparameters (`d=1000`, `n_test=5000`, `batch_size=16`, `training_epoch=100`, `weight_decay=0.002`, `gamma=10000`, `OOD2`) and reproduces the learning-dynamics figure from the paper: training/test loss, correct attention weight, attention projection dynamics, and MLP projection dynamics.

## Reproduced Figure

![Reproduced multi-concept ICL Figure 2](Figures/Figure_2_learning_dynamics.png)

## Repository Layout

- `reproduce_figures.py`: self-contained reproduction entry point.
- `src/legacy/`: reference scripts for paper-scale experiments.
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
