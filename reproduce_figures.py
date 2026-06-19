#!/usr/bin/env python3
"""Compact reproduction for the multi-concept ICL transformer simulations.

The full scripts in src/legacy keep the large settings used for the paper.
This entry point uses a small concept dictionary and a one-layer residual
attention model so that readers can verify the figure-generation path on CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

plt.rcParams.update(
    {
        "font.size": 18,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.titlesize": 23,
        "axes.labelsize": 19,
        "legend.fontsize": 17,
    }
)


@dataclass
class Config:
    seed: int = 2411
    d: int = 48
    concepts: int = 4
    irrelevant: int = 16
    context_repeats: int = 2
    distractors: int = 6
    train_batch: int = 112
    test_batch: int = 192
    epochs: int = 55
    lr: float = 0.025
    noise_scale: float = 0.025
    ood_noise_scale: float = 0.075
    logit_temperature: float = 0.12


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_bases(cfg: Config) -> dict[str, torch.Tensor]:
    if cfg.d < 2 * cfg.concepts + cfg.irrelevant:
        raise ValueError("d must be at least 2 * concepts + irrelevant")
    eye = torch.eye(cfg.d)
    task = eye[: cfg.concepts]
    label = eye[cfg.concepts : 2 * cfg.concepts]
    irrelevant = eye[2 * cfg.concepts : 2 * cfg.concepts + cfg.irrelevant]
    classes = []
    for k in range(cfg.concepts):
        for sign in (-1.0, 1.0):
            classes.append(task[k] + sign * label[k])
    return {
        "task": task,
        "label": label,
        "irrelevant": irrelevant,
        "classes": F.normalize(torch.stack(classes), dim=1),
    }


class ResidualConceptAttention(nn.Module):
    """One-head residual attention over concept-coded tokens."""

    def __init__(self, d: int) -> None:
        super().__init__()
        eye = torch.eye(d)
        self.W_K = nn.Parameter(eye + 0.01 * torch.randn(d, d))
        self.W_Q = nn.Parameter(eye + 0.01 * torch.randn(d, d))
        self.W_O = nn.Parameter(torch.zeros(d, d))

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        context = tokens[:, :-1, :]
        query = tokens[:, -1, :]
        keys = context @ self.W_K.T
        q = query @ self.W_Q.T
        scores = torch.einsum("bsd,bd->bs", keys, q) / math.sqrt(tokens.shape[-1])
        attention = torch.softmax(scores, dim=1)
        value = torch.einsum("bs,bsd->bd", attention, context)
        update = value @ self.W_O.T
        return query + update, attention


def class_logits(output: torch.Tensor, classes: torch.Tensor, temperature: float) -> torch.Tensor:
    output = F.normalize(output, dim=1)
    return output @ classes.T / temperature


def make_batch(
    cfg: Config,
    bases: dict[str, torch.Tensor],
    n: int,
    distractors: int | None = None,
    noise_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    distractors = cfg.distractors if distractors is None else distractors
    noise_scale = cfg.noise_scale if noise_scale is None else noise_scale
    task, label, irrelevant = bases["task"], bases["label"], bases["irrelevant"]
    seq_len = cfg.context_repeats * cfg.concepts + distractors + 1
    tokens = torch.zeros(n, seq_len, cfg.d)
    targets = torch.zeros(n, dtype=torch.long)
    correct_positions = torch.zeros(n, dtype=torch.long)

    for i in range(n):
        target_k = torch.randint(cfg.concepts, ()).item()
        target_sign = -1.0 if torch.randint(2, ()).item() == 0 else 1.0
        context: list[torch.Tensor] = []
        correct_index = 0

        for repeat in range(cfg.context_repeats):
            for k in range(cfg.concepts):
                sign = target_sign if (repeat == 0 and k == target_k) else (-1.0 if torch.randint(2, ()).item() == 0 else 1.0)
                if repeat == 0 and k == target_k:
                    correct_index = len(context)
                context.append(task[k] + sign * label[k])

        for _ in range(distractors):
            idx = torch.randint(cfg.irrelevant, ()).item()
            context.append(irrelevant[idx])

        context_tensor = torch.stack(context)
        permutation = torch.randperm(len(context))
        context_tensor = context_tensor[permutation]
        correct_positions[i] = torch.where(permutation == correct_index)[0].item()
        context_tensor = context_tensor + noise_scale * torch.randn_like(context_tensor)

        query = task[target_k] + noise_scale * torch.randn(cfg.d)
        tokens[i, :-1, :] = context_tensor
        tokens[i, -1, :] = query
        targets[i] = 2 * target_k + (1 if target_sign > 0 else 0)

    return tokens, targets, correct_positions


@torch.no_grad()
def evaluate(
    model: ResidualConceptAttention,
    cfg: Config,
    bases: dict[str, torch.Tensor],
    distractors: int | None = None,
    noise_scale: float | None = None,
) -> tuple[float, float]:
    model.eval()
    tokens, targets, positions = make_batch(cfg, bases, cfg.test_batch, distractors=distractors, noise_scale=noise_scale)
    output, attention = model(tokens)
    logits = class_logits(output, bases["classes"], cfg.logit_temperature)
    accuracy = (logits.argmax(dim=1) == targets).float().mean().item()
    correct_attention = attention[torch.arange(len(positions)), positions].mean().item()
    return 1.0 - accuracy, correct_attention


@torch.no_grad()
def projections(model: ResidualConceptAttention, bases: dict[str, torch.Tensor]) -> dict[str, float]:
    task, label = bases["task"], bases["label"]
    kk_values = []
    bk_values = []
    out_values = []
    for k in range(task.shape[0]):
        wk_task = model.W_K @ task[k]
        wq_task = model.W_Q @ task[k]
        wk_label = model.W_K @ label[k]
        kk_values.append(torch.dot(wk_task, wq_task).item())
        bk_values.append(torch.dot(wk_label, wq_task).item())
        out_values.append(torch.dot(model.W_O @ (task[k] + label[k]), label[k]).item())
    return {
        "task_key_query": float(np.mean(kk_values)),
        "label_key_query": float(np.mean(bk_values)),
        "output_label_projection": float(np.mean(out_values)),
    }


def train(cfg: Config, bases: dict[str, torch.Tensor]) -> dict[str, list[float]]:
    model = ResidualConceptAttention(cfg.d)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    history: dict[str, list[float]] = {
        "train_loss": [],
        "id_error": [],
        "ood_error": [],
        "correct_attention": [],
        "task_key_query": [],
        "label_key_query": [],
        "output_label_projection": [],
    }

    for _ in range(cfg.epochs):
        model.train()
        tokens, targets, _ = make_batch(cfg, bases, cfg.train_batch)
        output, _ = model(tokens)
        logits = class_logits(output, bases["classes"], cfg.logit_temperature)
        loss = F.cross_entropy(logits, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        id_error, attention = evaluate(model, cfg, bases)
        ood_error, _ = evaluate(
            model,
            cfg,
            bases,
            distractors=cfg.distractors * 2,
            noise_scale=cfg.ood_noise_scale,
        )
        proj = projections(model, bases)
        history["train_loss"].append(float(loss.item()))
        history["id_error"].append(id_error)
        history["ood_error"].append(ood_error)
        history["correct_attention"].append(attention)
        for key, value in proj.items():
            history[key].append(value)

    return history


def plot(history: dict[str, list[float]], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))

    axes[0].plot(epochs, history["train_loss"], color="#2ca02c", linewidth=2.0)
    axes[0].set_title("Train loss", fontweight="bold")
    axes[0].set_xlabel("Epoch", fontweight="bold")
    axes[0].set_ylabel("Cross entropy", fontweight="bold")
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, history["id_error"], label="ID", color="#1f77b4", linewidth=2.0)
    axes[1].plot(epochs, history["ood_error"], label="OOD", color="#d62728", linewidth=2.0)
    axes[1].set_title("0-1 error", fontweight="bold")
    axes[1].set_xlabel("Epoch", fontweight="bold")
    axes[1].set_ylabel("Error", fontweight="bold")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].legend(frameon=False, prop={"size": 17, "weight": "bold"})
    axes[1].grid(alpha=0.25)

    axes[2].plot(epochs, history["correct_attention"], color="#9467bd", linewidth=2.0)
    axes[2].set_title("Correct-token attention", fontweight="bold")
    axes[2].set_xlabel("Epoch", fontweight="bold")
    axes[2].set_ylabel("Attention mass", fontweight="bold")
    axes[2].set_ylim(-0.02, 1.02)
    axes[2].grid(alpha=0.25)

    axes[3].plot(epochs, history["task_key_query"], label="task KQ", color="#1f77b4", linewidth=2.0)
    axes[3].plot(epochs, history["label_key_query"], label="label KQ", color="#ff7f0e", linewidth=2.0)
    axes[3].plot(epochs, history["output_label_projection"], label="output label", color="#2ca02c", linewidth=2.0)
    axes[3].set_title("Learned projections", fontweight="bold")
    axes[3].set_xlabel("Epoch", fontweight="bold")
    axes[3].legend(frameon=False, prop={"size": 16, "weight": "bold"})
    axes[3].grid(alpha=0.25)

    for ax in axes:
        ax.tick_params(axis="both", which="major", labelsize=15, width=1.5)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight("bold")

    fig.tight_layout()
    path = output_dir / "multiconcept_icl_demo.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("Figures"))
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--seed", type=int, default=Config.seed)
    args = parser.parse_args()

    cfg = Config(seed=args.seed, epochs=args.epochs)
    set_seed(cfg.seed)
    bases = make_bases(cfg)
    history = train(cfg, bases)
    figure = plot(history, args.output_dir)
    summary = {"config": asdict(cfg), "history": history, "figure": str(figure)}
    summary_path = args.output_dir / "multiconcept_icl_demo.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {figure}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
