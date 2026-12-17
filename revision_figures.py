"""Figure added for the IEEE Access revision: decision errors against distance
from the WHO limit, from ``tables/revision_analyses.json`` (analysis A3).

    python revision_figures.py      # -> figures/fig_limit_distance.pdf/.png
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_figures import ARCH_COLORS, style

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ["<0.5", "0.5–0.8", "0.8–1", "1–1.25", "1.25–2", "≥2"]


def main():
    res = json.load(open(os.path.join(HERE, "tables", "revision_analyses.json")))
    style()
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3), sharey=True)
    x = np.arange(len(LABELS))
    for ax, h in zip(axes, (1, 12, 24)):
        for design, ls, mk in (("single-blocked", "-", "o"), ("multi", "--", "s")):
            a3 = res[f"h{h}_{design}"]["a3"]
            for arch, err in a3["error"].items():
                ax.plot(x, err, ls=ls, marker=mk, ms=3, color=ARCH_COLORS[arch], lw=1.0)
        ax.axvspan(2.5, 5.5, color="#000000", alpha=0.05, lw=0)
        ax.axvline(2.5, color="#555555", lw=0.6, ls=":")
        ax.set_xticks(x, LABELS, rotation=30)
        ax.set_title(f"$h$ = {h} h")
        ax.set_xlabel("Reference max($C_{2.5}$/15, $C_{10}$/45)")
        ax.grid(axis="y", alpha=0.4)
        ax.set_ylim(0, 1)
        ax.text(1.0, 0.95, "false alarms", ha="center", va="top", fontsize=7, color="#555555")
        ax.text(4.0, 0.95, "missed exceedances", ha="center", va="top", fontsize=7,
                color="#555555")
    axes[0].set_ylabel("Error rate at tuned threshold")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, lw=1.2, label=a) for a, c in ARCH_COLORS.items()]
    handles += [Line2D([], [], color="#444444", ls="-", marker="o", ms=3, label="Within city"),
                Line2D([], [], color="#444444", ls="--", marker="s", ms=3,
                       label="Leave one city out")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "figures", f"fig_limit_distance.{ext}"), dpi=600,
                    bbox_inches="tight")


if __name__ == "__main__":
    main()
