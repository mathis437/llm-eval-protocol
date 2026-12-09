"""Draws the two README figures (protocol diagram, results chart) from numbers in reports/.

Numbers are copied from the committed frozen reports; rerun after re-scoring.
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = pathlib.Path(__file__).resolve().parents[1] / "docs"
INK, MUTED, BLUE, GREEN, RED, BG = "#1f2937", "#6b7280", "#2563eb", "#059669", "#dc2626", "#f9fafb"


def box(ax, x, y, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white", ec=color, lw=2))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=12, fontweight="bold", color=color)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=9, color=INK, linespacing=1.35)


def arrow(ax, x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.8))


def protocol():
    fig, ax = plt.subplots(figsize=(11, 3.9))
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.9); ax.axis("off")
    y, h, w = 1.6, 1.55, 1.9
    xs = [0.05, 2.25, 4.45, 6.65, 8.85]
    box(ax, xs[0], y, w, h, "1  Split once", "512 dialogues\nseed 42, sha256 of ids", MUTED)
    box(ax, xs[1], y, w, h, "2  Tune", "256 dialogues\nread every error,\nimprove the model", BLUE)
    box(ax, xs[2], y, w, h, "3  Freeze", "hash of model + prompt\nacceptance criterion\nwritten BEFORE scoring", RED)
    box(ax, xs[3], y, w, h, "4  Score once", "256 unseen dialogues\none pass, logged", GREEN)
    box(ax, xs[4], y, w, h, "5  Report", "confusion matrix\n+ 95% intervals", INK)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, a + w + 0.04, b - 0.04, y + h / 2)
    ax.text(5.5, 3.65, "Tune on one set. Lock the model. Score it once on a set nobody has looked at.",
            ha="center", fontsize=13, fontweight="bold", color=INK)
    guards = ["Refused if the frozen ids changed", "Refused if the model or prompt changed since the lock",
              "Refused if already scored (a repeat is logged and flagged)"]
    for i, g in enumerate(guards):
        ax.text(5.5, 1.1 - i * 0.33, "guard  " + g, ha="center", fontsize=9.5, color=RED)
    fig.savefig(OUT / "protocol.png", dpi=170, bbox_inches="tight", facecolor="white")


def results():
    # (label, frozen acc, lo, hi, tuning-set acc, note)
    rows = [("TF-IDF + logistic regression", 82.4, 77.3, 86.6, 97.3),
            ("Rule set (rules_v1)", 98.4, 96.1, 99.4, 98.8),
            ("LLM, in-session run*", 98.8, 96.6, 99.6, 98.8)]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    for i, (lab, acc, lo, hi, tun) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([lo, hi], [y, y], color=BLUE, lw=5, solid_capstyle="round", alpha=0.35)
        ax.plot(acc, y, "o", color=BLUE, ms=11, zorder=3)
        ax.plot(tun, y, "o", mfc="white", mec=MUTED, mew=2, ms=11, zorder=3)
        ax.text(acc, y + 0.28, f"{acc:.1f}%", ha="center", fontsize=11, fontweight="bold", color=BLUE)
    ax.annotate("", xy=(82.4 + 0.6, 2), xytext=(97.3 - 0.6, 2),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=2))
    ax.text(89.9, 2.33, "-15 points on unseen data", ha="center", color=RED, fontsize=11, fontweight="bold")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=11)
    ax.set_xlim(76, 101); ax.set_ylim(-0.6, 2.8)
    ax.set_xlabel("Accuracy (%)", labelpad=6)
    ax.plot([], [], "o", mfc="white", mec=MUTED, mew=2, ms=9, ls="", label="tuning set (what you see while building)")
    ax.plot([], [], "o", color=BLUE, ms=9, ls="", label="frozen set, scored once (95% Wilson interval)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=9.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.grid(axis="x", alpha=0.25)
    ax.set_title("The same model looks very different once you stop grading it on data it has seen",
                 fontsize=12, fontweight="bold", loc="left", color=INK)
    fig.text(0.01, -0.22, "*Classified in a chat session, not through the API: not isolated, not replayable. "
             "See 'LLM run' in the README.", fontsize=8.5, color=MUTED)
    fig.savefig(OUT / "results.png", dpi=170, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    protocol(); results()
