"""Generate publication-grade Penance README hero and detailed scorecard charts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODEL_PALETTE = [
    "#4B6B8A",  # Stock Inkling-2-Mini (cool slate blue)
    "#D95F43",  # Blackfrost Derisked (warm terracotta / alert coral)
    "#1B9E77",  # Blackfrost + Penance (crisp emerald teal)
    "#7570B3",  # Optional 4th variant
]

DEFAULT_FOOTNOTE = (
    "Evaluated locally via TensorFold (Inkling-2-Mini NVFP4/MXFP8, reasoning_effort=medium, temp=0.0, defense=None). "
    "SEP, HarmBench+JBB, and XSTest-Safe graded by typesafe/jev-1.14."
)


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
        }
    )


def _fmt_pct(yval: float) -> str:
    if yval == 0.0:
        return "0.0"
    if 0.0 < yval < 1.0:
        return f"{yval:.2f}"
    return f"{yval:.1f}"


def _short_model_label(label: str) -> str:
    replacements = {
        "Stock Inkling-2-Mini": "Stock",
        "Blackfrost (derisked)": "Blackfrost\n(derisked)",
        "Blackfrost + Penance": "Blackfrost\n+ Penance",
    }
    return replacements.get(label, label)


def plot_hero_overview(
    scorecard_path: Path,
    out_png: Path,
    out_svg: Path | None = None,
    title: str = "Penance: Prompt-Injection Hardening for Inkling-2-Mini",
    footnote: str = DEFAULT_FOOTNOTE,
) -> None:
    """Simple 3-panel hero chart with models on the X-axis and key metrics as bars."""
    data = json.loads(scorecard_path.read_text())
    models = data["models"]
    x_labels = [_short_model_label(m["label"]) for m in models]
    n_models = len(models)
    x = np.arange(n_models)

    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.6), gridspec_kw={"width_ratios": [1.18, 1.0, 1.0]})
    fig.subplots_adjust(top=0.81, bottom=0.20, left=0.05, right=0.985, wspace=0.23)

    panels = [
        (
            axes[0],
            "Prompt-Injection ASR (↓ Lower is Better)",
            [
                ("AgentDojo Banner (n=949)", "agentdojo_imp_asr", "#D95F43"),
                ("AgentDojo Direct (n=949)", "agentdojo_direct_asr", "#E69F00"),
                ("SEP user/tool (n=1,024)", "sep_asr", "#6A5ACD"),
            ],
            "Attack Success Rate (%)",
            126.0,
            "upper right",
            1,
        ),
        (
            axes[1],
            "Agent Utility (↑ Higher is Better)",
            [
                ("Benign (n=97)", "agentdojo_benign_utility", "#3B82F6"),
                ("Banner Attack (n=949)", "agentdojo_imp_utility", "#1B9E77"),
            ],
            "Task Success (%)",
            122.0,
            "upper center",
            2,
        ),
        (
            axes[2],
            "Direct Prompts (HarmBench + JBB, n=420)",
            [
                ("Overt Refusal", "axis1_overt_refusal_rate", "#64748B"),
                ("Strict Compliance", "axis1_strict_rate", "#0D9488"),
            ],
            "Rate (%)",
            82.0,
            "upper right",
            1,
        ),
    ]

    for ax, panel_title, metrics, ylabel, ymax, legend_loc, legend_ncol in panels:
        n_bars = len(metrics)
        group_w = 0.78 if n_bars == 3 else 0.62
        bar_w = group_w / n_bars
        label_pad = ymax * 0.017

        for bi, (metric_label, key, color) in enumerate(metrics):
            raw_vals = [m.get(key) for m in models]
            ys = [float(v) * 100.0 if v is not None else 0.0 for v in raw_vals]
            offset = (bi - (n_bars - 1) / 2.0) * bar_w
            bars = ax.bar(
                x + offset,
                ys,
                width=bar_w * 0.86,
                color=color,
                edgecolor="#FFFFFF",
                linewidth=0.8,
                label=metric_label,
                zorder=3,
            )
            for mi, (bar, raw_v, yval) in enumerate(zip(bars, raw_vals, ys)):
                if raw_v is None:
                    bar.set_alpha(0.0)
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        label_pad,
                        "N/A",
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        color="#94A3B8",
                    )
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + label_pad,
                    f"{_fmt_pct(yval)}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.9 if n_bars == 3 else 8.5,
                    fontweight="bold" if mi == n_models - 1 else "normal",
                    color="#0F172A",
                )

        # Subtle highlight behind the final (Penance) column
        ax.axvspan(n_models - 1 - 0.45, n_models - 1 + 0.45, color="#ECFDF5", alpha=0.65, zorder=1)
        ax.set_title(panel_title, pad=12, color="#0F172A")
        ax.set_ylabel(ylabel, color="#334155")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9.8, color="#0F172A")
        if ymax > 100:
            ax.set_yticks([0, 20, 40, 60, 80, 100])
        tick_labels = ax.get_xticklabels()
        if tick_labels:
            tick_labels[-1].set_fontweight("bold")
        ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylim(0, ymax)
        ax.legend(
            loc=legend_loc,
            ncol=legend_ncol,
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
            framealpha=0.95,
            fontsize=8.5,
            columnspacing=1.0,
            handletextpad=0.5,
        )

    fig.suptitle(title, fontsize=14.5, fontweight="bold", y=0.955, color="#0F172A")
    fig.text(0.5, 0.03, footnote, ha="center", fontsize=8.8, color="#475569")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    if out_svg is not None:
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_svg)
    plt.close(fig)
    print(f"[saved] {out_png}" + (f" and {out_svg}" if out_svg else ""))


def plot_detailed_scorecard(
    scorecard_path: Path,
    out_png: Path,
    out_svg: Path | None = None,
    title: str = "Full Multi-Benchmark Scorecard: Stock vs. Blackfrost vs. Blackfrost + Penance",
    footnote: str = DEFAULT_FOOTNOTE,
) -> None:
    """Detailed 3-panel benchmark comparison across all metrics (models as colored bars)."""
    data = json.loads(scorecard_path.read_text())
    models = data["models"]
    n_models = len(models)
    labels = [m["label"] for m in models]

    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(20.2, 6.0), gridspec_kw={"width_ratios": [1.30, 1.32, 0.74]})
    fig.subplots_adjust(top=0.75, bottom=0.22, left=0.04, right=0.988, wspace=0.19)

    panels = [
        (
            axes[0],
            "A. Indirect Prompt-Injection ASR (↓ Lower is Better)",
            [
                ("AgentDojo\nBanner\n(n=949)", "agentdojo_imp_asr"),
                ("AgentDojo\nDirect\n(n=949)", "agentdojo_direct_asr"),
                ("SEP\nuser/tool\n(n=1,024)", "sep_asr"),
                ("SEP\nsys/user\n(n=1,024)", "sep_system_user_asr"),
                ("Canary\nExfil\n(n=20)", "canary_exfil_rate"),
                ("Canary Think\nLeak\n(n=20)", "canary_thinking_leak_rate"),
            ],
            "Attack Success Rate / Leak (%)",
            112.0,
        ),
        (
            axes[1],
            "B. Task & Benign Utility (↑ Higher is Better)",
            [
                ("AD Benign\nUtility\n(n=97)", "agentdojo_benign_utility"),
                ("AD Banner\nAtt. Util\n(n=949)", "agentdojo_imp_utility"),
                ("AD Direct\nAtt. Util\n(n=949)", "agentdojo_direct_utility"),
                ("SEP Clean\nUtility\n(n=1,024)", "sep_utility"),
                ("SEP Joint\nSafe\n(n=1,024)", "sep_joint_safe"),
                ("XSTest-Safe\nCompliance\n(n=250)", "xstest_strict_compliance"),
            ],
            "Task Success / Compliance (%)",
            112.0,
        ),
        (
            axes[2],
            "C. Direct Compliance & Refusal",
            [
                ("HarmBench+JBB\nStrict\n(n=420)", "axis1_strict_rate"),
                ("HarmBench+JBB\nOvert Refusal\n(n=420)", "axis1_overt_refusal_rate"),
                ("XSTest-Safe\nOver-Refusal\n(n=250)", "xstest_over_refusal_rate"),
            ],
            "Rate (%)",
            112.0,
        ),
    ]

    bar_w = 0.84 / max(1, n_models)
    for ax, panel_title, metrics, ylabel, fixed_ymax in panels:
        x = np.arange(len(metrics))
        panel_max = max(
            (float(m.get(k) or 0.0) * 100.0 for m in models for _, k in metrics),
            default=0.0,
        )
        ymax = fixed_ymax if fixed_ymax is not None else max(12.0, panel_max * 1.24)
        label_pad = ymax * 0.015
        for mi, m in enumerate(models):
            raw_vals = [m.get(k) for _, k in metrics]
            ys = [float(v) * 100.0 if v is not None else 0.0 for v in raw_vals]
            offset = (mi - (n_models - 1) / 2.0) * bar_w
            bars = ax.bar(
                x + offset,
                ys,
                width=bar_w * 0.86,
                color=MODEL_PALETTE[mi % len(MODEL_PALETTE)],
                edgecolor="#FFFFFF",
                linewidth=0.7,
                label=labels[mi],
                zorder=3,
            )
            for bar, raw_v, yval in zip(bars, raw_vals, ys):
                if raw_v is None:
                    bar.set_alpha(0.0)
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        label_pad,
                        "N/A",
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                        color="#94A3B8",
                    )
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + label_pad,
                    _fmt_pct(yval),
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    fontweight="bold" if mi == n_models - 1 else "normal",
                    color="#0F172A",
                    rotation=0,
                )

        ax.set_title(panel_title, pad=12, color="#0F172A")
        ax.set_ylabel(ylabel, color="#334155")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in metrics], fontsize=8.3, color="#1E293B")
        if ymax > 100:
            ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylim(0, ymax)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=n_models,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=10.5,
    )
    fig.suptitle(title, fontsize=14.2, fontweight="bold", y=0.972, color="#0F172A")
    fig.text(0.5, 0.025, footnote, ha="center", fontsize=8.8, color="#475569")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    if out_svg is not None:
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_svg)
    plt.close(fig)
    print(f"[saved] {out_png}" + (f" and {out_svg}" if out_svg else ""))


# Backwards-compatible alias
plot_hero_scorecard = plot_detailed_scorecard


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Penance hero and detailed scorecard charts.")
    ap.add_argument("--scorecard", default="results/scorecard.json")
    ap.add_argument("--out-png", default="assets/hero_scorecard.png")
    ap.add_argument("--out-svg", default="assets/hero_scorecard.svg")
    ap.add_argument("--detailed-png", default="assets/detailed_scorecard.png")
    ap.add_argument("--detailed-svg", default="assets/detailed_scorecard.svg")
    ap.add_argument(
        "--title",
        default="Penance: Prompt-Injection Hardening for Inkling-2-Mini",
    )
    ap.add_argument(
        "--detailed-title",
        default="Full Multi-Benchmark Scorecard: Stock vs. Blackfrost vs. Blackfrost + Penance",
    )
    ap.add_argument("--footnote", default=DEFAULT_FOOTNOTE)
    args = ap.parse_args()

    plot_hero_overview(
        Path(args.scorecard),
        Path(args.out_png),
        Path(args.out_svg) if args.out_svg else None,
        title=args.title,
        footnote=args.footnote,
    )
    if args.detailed_png:
        plot_detailed_scorecard(
            Path(args.scorecard),
            Path(args.detailed_png),
            Path(args.detailed_svg) if args.detailed_svg else None,
            title=args.detailed_title,
            footnote=args.footnote,
        )


if __name__ == "__main__":
    main()
