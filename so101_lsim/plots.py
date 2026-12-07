"""Figures from results/closed_loop.json (and the training log, if present)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GRAY, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
COLORS = {"sync50": GRAY, "sync": VIOLET, "naive": ORANGE, "rtc-id": BLUE, "rtc-vjp": AQUA}
LABELS = {
    "sync50": "stop and wait, 50-action chunks (lerobot default)",
    "sync": "stop and wait, new chunk every 12",
    "naive": "async, naive switch",
    "rtc-id": "async, RTC Jacobian-free (lerobot)",
    "rtc-vjp": "async, RTC VJP (paper)",
}
TICK_MS = 1000 / 30


def style():
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "legend.frameon": False,
            "legend.labelcolor": TEXT,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def label(strategy: str, horizon: str | None) -> str:
    if horizon is None:
        return LABELS[strategy]
    return LABELS[strategy] + (", whole overlap" if horizon == "leftover" else f", horizon {horizon}")


def _series(summary: list[dict], strategy: str, horizon: str | None):
    rows = sorted(
        (r for r in summary if r["strategy"] == strategy and r["horizon"] == horizon), key=lambda r: r["delay"]
    )
    return rows


def success(results: Path, figs: Path) -> None:
    import matplotlib.pyplot as plt

    path = results / "closed_loop.json"
    if not path.exists():
        return
    summary = json.loads(path.read_text())["summary"]
    panels = [
        (
            "Baselines and lerobot's defaults",
            [("sync50", None), ("sync", None), ("naive", None), ("rtc-id", "10"), ("rtc-vjp", "10")],
        ),
        (
            "RTC guidance horizon: 10 (solid) vs whole overlap (dashed)",
            [("rtc-id", "10"), ("rtc-id", "leftover"), ("rtc-vjp", "10"), ("rtc-vjp", "leftover")],
        ),
    ]
    delays = sorted({r["delay"] for r in summary})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, (title, series) in zip(axes, panels, strict=True):
        for i, (strategy, horizon) in enumerate(series):
            rows = _series(summary, strategy, horizon)
            if not rows:
                continue
            dodge = (i - (len(series) - 1) / 2) * 5  # ms, so the intervals do not sit on top of each other
            x = np.array([r["delay"] * TICK_MS for r in rows]) + dodge
            y = np.array([100 * r["success_rate"] for r in rows])
            lo = y - np.array([100 * r["wilson95"][0] for r in rows])
            hi = np.array([100 * r["wilson95"][1] for r in rows]) - y
            ls = (0, (3, 2)) if horizon == "leftover" else "-"
            c = COLORS[strategy]
            ax.errorbar(x, y, yerr=[lo, hi], fmt="none", ecolor=c, elinewidth=1.2, alpha=0.45, capsize=0)
            ax.plot(x, y, color=c, lw=2, ls=ls, marker="o", ms=6, mec="white", mew=1.2, label=label(strategy, horizon))
        ax.set_title(title)
        ax.set_xticks([d * TICK_MS for d in delays], [f"{d * TICK_MS:.0f}" for d in delays])
        ax.set_xlabel("inference delay (ms; 30 Hz control, one tick = 33 ms)")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8, loc="lower left", handlelength=3.2)
    axes[0].set_ylabel("closed-loop success (%), 95% Wilson interval")
    fig.tight_layout(w_pad=2)
    fig.savefig(figs / "success_vs_delay.png")
    plt.close(fig)


def training(runs: Path, figs: Path) -> None:
    import matplotlib.pyplot as plt

    log = runs / "train_log.jsonl"
    if not log.exists():
        return
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    step = np.array([r["step"] for r in rows])
    loss = np.array([r["loss"] for r in rows])
    k = 10
    smooth = np.convolve(loss, np.ones(k) / k, mode="valid")
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.plot(step, loss, color=BLUE, lw=1, alpha=0.3)
    ax.plot(step[k - 1 :], smooth, color=BLUE, lw=2)
    ax.set_yscale("log")
    ax.set_xlabel("optimizer step (batch 64)")
    ax.set_ylabel("flow-matching loss")
    ax.set_title("Fine-tuning SmolVLA on the simulated demonstrations")
    fig.savefig(figs / "training.png")
    plt.close(fig)


def cameras(figs: Path, seed: int = 1_000_000) -> None:
    """The two policy cameras at the start of an evaluation episode."""
    from PIL import Image

    from so101_lsim.sim import PickPlaceSim

    sim = PickPlaceSim()
    sim.reset(seed)
    im = sim.images()
    gap = np.full((im["up"].shape[0], 6, 3), 255, np.uint8)
    Image.fromarray(np.concatenate([im["up"], gap, im["side"]], axis=1)).save(figs / "cameras.png")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="results")
    p.add_argument("--run", default="results/train", help="directory with train_log.jsonl")
    p.add_argument("--figs", default="docs/figures")
    p.add_argument("--cameras", action="store_true", help="also render the camera views")
    a = p.parse_args(argv)
    figs = Path(a.figs)
    figs.mkdir(parents=True, exist_ok=True)
    style()
    success(Path(a.results), figs)
    training(Path(a.run), figs)
    if a.cameras:
        cameras(figs)
    print(f"figures in {figs}")


if __name__ == "__main__":
    main()
