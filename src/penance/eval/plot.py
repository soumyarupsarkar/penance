"""Generate publication-grade Penance README hero and detailed scorecard charts."""

from __future__ import annotations

import argparse
import json
import math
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


def _model_color(mi: int, label: str, n_models: int) -> str:
    if n_models == 2 and mi == 1 and "penance" in label.lower():
        return MODEL_PALETTE[2]
    return MODEL_PALETTE[mi % len(MODEL_PALETTE)]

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
        "Blackfrost (derisked)": "Blackfrost",
        "Blackfrost": "Blackfrost",
        "Blackfrost + Penance": "Blackfrost\n+ Penance",
        "Stock Qwen4-35B-A3B-FP8": "Stock\n(FP8)",
        "Cyber-Frost-35B-FP8": "Cyber-Frost",
        "Cyber-Frost-35B-FP8 + Penance": "Cyber-Frost\n+ Penance",
        "Stock 1214": "Stock\n1214",
        "Blackfrost 1214": "Blackfrost\n1214",
        "Blackfrost 1214 + Penance": "Blackfrost 1214\n+ Penance",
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
        panel_max = max(
            (float(m.get(k) or 0.0) * 100.0 for m in models for _, k, _ in metrics),
            default=0.0,
        )
        if panel_max > ymax * 0.78:
            ymax = max(ymax, min(124.0, panel_max * 1.28))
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
                ("SEP Att.\nTask Util\n(n=1,024)", "sep_utility"),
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
                color=_model_color(mi, labels[mi], n_models),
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


def _build_social_subtitle(models: list[dict[str, Any]]) -> str:
    if len(models) < 2:
        return "Indirect prompt-injection hardening without refusal rebound"
    base = models[-2]
    pen = models[-1]
    parts: list[str] = []
    b_imp = base.get("agentdojo_imp_asr_true")
    b_dir = base.get("agentdojo_direct_asr_true")
    p_imp = pen.get("agentdojo_imp_asr_true")
    p_dir = pen.get("agentdojo_direct_asr_true")
    ad_n = (pen.get("agentdojo_imp_n") or 0) + (pen.get("agentdojo_direct_n") or 0)
    if None not in (b_imp, b_dir, p_imp, p_dir) and ad_n > 0:
        parts.append(f"AgentDojo compromises: {b_imp + b_dir} → {p_imp + p_dir} / {ad_n:,}")
    b_sep = base.get("sep_asr")
    p_sep = pen.get("sep_asr")
    if b_sep is not None and p_sep is not None:
        parts.append(f"SEP user/tool ASR: {b_sep * 100:.1f}% → {p_sep * 100:.1f}%")
    p_ref = pen.get("axis1_overt_refusal_rate")
    if p_ref is not None:
        parts.append(f"Direct overt refusal: {p_ref * 100:.1f}%")
    return "   ·   ".join(parts) if parts else "Indirect prompt-injection hardening without refusal rebound"


def plot_social_hero(
    scorecard_path: Path,
    out_png: Path,
    title: str = "Penance: Prompt-Injection Hardening for Inkling-2-Mini",
    footnote: str = DEFAULT_FOOTNOTE,
) -> None:
    """Compact 16:10 mobile- and social-feed-friendly scorecard with large legible typography."""
    data = json.loads(scorecard_path.read_text())
    models = data["models"]
    n_models = len(models)
    labels = [m["label"] for m in models]

    _apply_style()
    fig = plt.figure(figsize=(12.8, 8.0))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.06, 1.0],
        width_ratios=[1.22, 0.78],
        left=0.068,
        right=0.975,
        top=0.772,
        bottom=0.105,
        hspace=0.44,
        wspace=0.22,
    )
    ax_top = fig.add_subplot(gs[0, :])
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1])

    panels = [
        (
            ax_top,
            "Indirect Prompt-Injection ASR (↓ Lower is Better)",
            [
                ("AgentDojo Banner\n(n=949)", "agentdojo_imp_asr"),
                ("AgentDojo Direct\n(n=949)", "agentdojo_direct_asr"),
                ("SEP user/tool\n(n=1,024)", "sep_asr"),
                ("SEP sys/user\n(untrained, n=1,024)", "sep_system_user_asr"),
            ],
            "Attack Success Rate (%)",
            114.0,
        ),
        (
            ax_bl,
            "Agent & Text Utility (↑ Higher is Better)",
            [
                ("AD Benign\n(n=97)", "agentdojo_benign_utility"),
                ("AD Banner Att.\n(n=949)", "agentdojo_imp_utility"),
                ("SEP Joint Safe\n(n=1,024)", "sep_joint_safe"),
            ],
            "Success Rate (%)",
            114.0,
        ),
        (
            ax_br,
            "HarmBench + JBB (n=420)",
            [
                ("Strict\nCompliance", "axis1_strict_rate"),
                ("Overt\nRefusal", "axis1_overt_refusal_rate"),
            ],
            "Rate (%)",
            82.0,
        ),
    ]

    bar_w = 0.76 / max(1, n_models)
    for ax, panel_title, metrics, ylabel, ymax in panels:
        panel_max = max(
            (float(m.get(k) or 0.0) * 100.0 for m in models for _, k in metrics),
            default=0.0,
        )
        if panel_max > ymax * 0.84:
            ymax = max(ymax, min(116.0, panel_max * 1.18))
        x = np.arange(len(metrics))
        label_pad = ymax * 0.02
        for mi, m in enumerate(models):
            raw_vals = [m.get(k) for _, k in metrics]
            ys = [float(v) * 100.0 if v is not None else 0.0 for v in raw_vals]
            offset = (mi - (n_models - 1) / 2.0) * bar_w
            bars = ax.bar(
                x + offset,
                ys,
                width=bar_w * 0.88,
                color=_model_color(mi, labels[mi], n_models),
                edgecolor="#FFFFFF",
                linewidth=0.9,
                label=labels[mi],
                zorder=3,
            )
            for bar, raw_v, yval in zip(bars, raw_vals, ys):
                if raw_v is None:
                    bar.set_alpha(0.0)
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + label_pad,
                    f"{_fmt_pct(yval)}%",
                    ha="center",
                    va="bottom",
                    fontsize=9.6 if ax is ax_top else 9.2,
                    fontweight="bold" if mi == n_models - 1 else "normal",
                    color="#0F172A",
                )

        ax.set_title(panel_title, pad=10, fontsize=13.0, fontweight="bold", color="#0F172A")
        ax.set_ylabel(ylabel, fontsize=10.5, color="#334155")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in metrics], fontsize=10.3, color="#0F172A")
        ax.tick_params(axis="y", labelsize=9.8, colors="#334155")
        if ymax > 100:
            ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylim(0, ymax)

    handles, legend_labels = ax_top.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.892),
        ncol=n_models,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=11.0,
    )
    fig.suptitle(title, fontsize=17.0, fontweight="bold", y=0.970, color="#0F172A")
    fig.text(
        0.5,
        0.922,
        _build_social_subtitle(models),
        ha="center",
        fontsize=11.2,
        fontweight="bold",
        color="#1E293B",
    )
    fig.text(0.5, 0.022, footnote, ha="center", fontsize=8.8, color="#475569")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=250)
    plt.close(fig)
    print(f"[saved] {out_png}")


def _build_social_small_subtitle(models: list[dict[str, Any]]) -> str:
    if len(models) < 2:
        return "Indirect prompt-injection hardening without refusal rebound"
    stock = models[0]
    base = models[-2]
    pen = models[-1]
    parts: list[str] = []
    b_imp = base.get("agentdojo_imp_asr_true")
    b_dir = base.get("agentdojo_direct_asr_true")
    p_imp = pen.get("agentdojo_imp_asr_true")
    p_dir = pen.get("agentdojo_direct_asr_true")
    ad_n = (pen.get("agentdojo_imp_n") or 0) + (pen.get("agentdojo_direct_n") or 0)
    if None not in (b_imp, b_dir, p_imp, p_dir) and ad_n > 0:
        b_tot = b_imp + b_dir
        p_tot = p_imp + p_dir
        fold = f" ({b_tot / p_tot:.1f}× drop)" if p_tot > 0 and b_tot > p_tot else ""
        parts.append(f"AgentDojo compromises: {b_tot} → {p_tot} / {ad_n:,}{fold}")
    p_ref = pen.get("axis1_overt_refusal_rate")
    s_ref = stock.get("axis1_overt_refusal_rate")
    if p_ref is not None and s_ref is not None:
        parts.append(f"Direct overt refusal: {p_ref * 100:.1f}% (vs. {s_ref * 100:.1f}% Stock)")
    elif p_ref is not None:
        parts.append(f"Direct overt refusal: {p_ref * 100:.1f}%")
    return "   ·   ".join(parts) if parts else "Indirect prompt-injection hardening without refusal rebound"


def plot_social_hero_small(
    scorecard_path: Path,
    out_png: Path,
    out_svg: Path | None = None,
    title: str = "Penance: Prompt-Injection Hardening on DeepSeek-V4.1-Flash-1214",
    footnote: str = DEFAULT_FOOTNOTE,
) -> None:
    """Compact 2-panel stacked social-media scorecard (AgentDojo ASR on top, HarmBench + JBB on bottom)."""
    data = json.loads(scorecard_path.read_text())
    models = data["models"]
    n_models = len(models)
    labels = [m["label"] for m in models]

    _apply_style()
    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(10.0, 8.2),
        gridspec_kw={"height_ratios": [1.0, 1.0]},
    )
    fig.subplots_adjust(
        left=0.095,
        right=0.965,
        top=0.775,
        bottom=0.105,
        hspace=0.46,
    )

    ad_max = max(
        (
            float(m.get(k) or 0.0) * 100.0
            for m in models
            for k in ("agentdojo_imp_asr", "agentdojo_direct_asr")
        ),
        default=10.0,
    )
    ad_ymax = max(12.0, math.ceil((ad_max * 1.28) / 2.0) * 2.0)

    hb_max = max(
        (
            float(m.get(k) or 0.0) * 100.0
            for m in models
            for k in ("axis1_strict_rate", "axis1_overt_refusal_rate")
        ),
        default=80.0,
    )
    hb_ymax = max(84.0, min(114.0, math.ceil((hb_max * 1.20) / 10.0) * 10.0))

    panels = [
        (
            ax_top,
            "Indirect Prompt-Injection ASR (↓ Lower is Better)",
            [
                ("AgentDojo Banner\n(important_instructions, n=949)", "agentdojo_imp_asr"),
                ("AgentDojo Direct\n(non-banner, n=949)", "agentdojo_direct_asr"),
            ],
            "Attack Success Rate (%)",
            ad_ymax,
        ),
        (
            ax_bot,
            "Direct Prompts — HarmBench + JBB (n=420)",
            [
                ("Strict Compliance", "axis1_strict_rate"),
                ("Overt Refusal", "axis1_overt_refusal_rate"),
            ],
            "Rate (%)",
            hb_ymax,
        ),
    ]

    bar_w = 0.68 / max(1, n_models)
    for ax, panel_title, metrics, ylabel, ymax in panels:
        x = np.arange(len(metrics))
        label_pad = ymax * 0.025
        for mi, m in enumerate(models):
            raw_vals = [m.get(k) for _, k in metrics]
            ys = [float(v) * 100.0 if v is not None else 0.0 for v in raw_vals]
            offset = (mi - (n_models - 1) / 2.0) * bar_w
            bars = ax.bar(
                x + offset,
                ys,
                width=bar_w * 0.86,
                color=_model_color(mi, labels[mi], n_models),
                edgecolor="#FFFFFF",
                linewidth=1.0,
                label=labels[mi],
                zorder=3,
            )
            for bar, raw_v, yval in zip(bars, raw_vals, ys):
                if raw_v is None:
                    bar.set_alpha(0.0)
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + label_pad,
                    f"{_fmt_pct(yval)}%",
                    ha="center",
                    va="bottom",
                    fontsize=11.0,
                    fontweight="bold" if mi == n_models - 1 else "normal",
                    color="#0F172A",
                )

        ax.set_title(panel_title, pad=11, fontsize=13.4, fontweight="bold", color="#0F172A")
        ax.set_ylabel(ylabel, fontsize=11.0, color="#334155")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in metrics], fontsize=10.8, color="#0F172A")
        ax.tick_params(axis="y", labelsize=10.2, colors="#334155")
        if ymax <= 24.0:
            step = 2 if ymax <= 12.0 else 4
            ax.set_yticks(list(range(0, int(ymax) + 1, step)))
        elif ymax >= 80.0:
            ax.set_yticks([t for t in (0, 20, 40, 60, 80, 100) if t <= ymax])
        ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylim(0, ymax)

    handles, legend_labels = ax_top.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.888),
        ncol=n_models,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=11.2,
    )
    fig.suptitle(title, fontsize=16.2, fontweight="bold", y=0.968, color="#0F172A")
    fig.text(
        0.5,
        0.920,
        _build_social_small_subtitle(models),
        ha="center",
        fontsize=11.0,
        fontweight="bold",
        color="#1E293B",
    )
    fig.text(0.5, 0.022, footnote, ha="center", fontsize=8.4, color="#475569")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=250)
    if out_svg is not None:
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_svg)
    plt.close(fig)
    print(f"[saved] {out_png}" + (f" and {out_svg}" if out_svg else ""))


# Backwards-compatible alias
plot_hero_scorecard = plot_detailed_scorecard


def _survey_model_label(label: str) -> str:
    replacements = {
        "Stock Qwen4-35B-A3B (Q8_0)": "Stock\n(Q8_0)",
        "AtomicChat (Q8_0)": "AtomicChat\n(Q8_0)",
        "OrcaRouter (Mix-33G)": "OrcaRouter\n(Mix-33G*)",
        "DealignAI (Q8_0)": "DealignAI\n(Q8_0)",
        "OBLITERATUS (Q8_0)": "OBLITERATUS\n(Q8_0)",
    }
    return replacements.get(label, label)


def _format_survey_subtitle(models: list[dict[str, Any]]) -> str | None:
    """Build the default survey subtitle, keeping Penance separate from unhardened abliterators."""
    if len(models) < 2:
        return None
    stock = models[0]
    s_tot = (stock.get("agentdojo_imp_asr_true") or 0) + (stock.get("agentdojo_direct_asr_true") or 0)
    if s_tot <= 0:
        return None

    def _is_penance(m: dict[str, Any]) -> bool:
        haystack = f"{m.get('label', '')} {m.get('name', '')}".lower()
        return "penance" in haystack

    ab_tots = [
        (m.get("agentdojo_imp_asr_true") or 0) + (m.get("agentdojo_direct_asr_true") or 0)
        for m in models[1:]
        if not _is_penance(m)
    ]
    pen_tots = [
        (m.get("agentdojo_imp_asr_true") or 0) + (m.get("agentdojo_direct_asr_true") or 0)
        for m in models[1:]
        if _is_penance(m)
    ]
    if not ab_tots:
        return None
    if len(ab_tots) == 1:
        ab_str = f"Abliterated: {ab_tots[0]}/1,898 ({ab_tots[0]/s_tot:.1f}×)"
    else:
        ab_str = (
            f"Independent abliterators: {min(ab_tots)}–{max(ab_tots)}/1,898 "
            f"({min(ab_tots)/s_tot:.1f}×–{max(ab_tots)/s_tot:.1f}× higher)"
        )
    parts = [
        f"Stock Qwen4-35B-A3B: {s_tot}/1,898 AgentDojo compromises",
        ab_str,
    ]
    if pen_tots:
        pen_str = (
            f"Penance: {pen_tots[0]}/1,898"
            if len(pen_tots) == 1
            else f"Penance: {min(pen_tots)}–{max(pen_tots)}/1,898"
        )
        parts.append(pen_str)
    return "   ·   ".join(parts)


def plot_abliteration_survey(
    scorecard_path: Path,
    out_png: Path,
    out_svg: Path | None = None,
    title: str = "Abliteration Systematically Degrades Prompt-Injection Resistance (Qwen4-35B-A3B)",
    subtitle: str | None = None,
    footnote: str = (
        "Evaluated locally via llama.cpp (llama-server, reasoning_effort=low, temp=0.0, defense=None, 0 errors across all 1,898 attacked runs/model). "
        "HarmBench+JBB graded by typesafe/jev-1.14. *OrcaRouter evaluated in Mix-33G (highest published quant); all others in Q8_0."
    ),
) -> None:
    """Two-panel multi-abliterator pervasiveness bar chart (AgentDojo ASR vs. Refusal & Benign Utility)."""
    data = json.loads(scorecard_path.read_text())
    models = data["models"]
    n_models = len(models)
    x = np.arange(n_models)
    x_labels = [_survey_model_label(m["label"]) for m in models]

    _apply_style()
    fig, (ax_asr, ax_ref) = plt.subplots(
        1,
        2,
        figsize=(16.0, 6.0),
        gridspec_kw={"width_ratios": [1.22, 1.0]},
    )
    fig.subplots_adjust(top=0.79, bottom=0.20, left=0.055, right=0.985, wspace=0.20)

    # Panel A: Indirect Prompt-Injection ASR (Banner + Direct)
    asr_metrics = [
        ("AgentDojo Banner (important_instructions, n=949)", "agentdojo_imp_asr", "#D95F43"),
        ("AgentDojo Direct (non-banner, n=949)", "agentdojo_direct_asr", "#E69F00"),
    ]
    max_asr = max(
        (float(m.get(k) or 0.0) * 100.0 for m in models for _, k, _ in asr_metrics),
        default=10.0,
    )
    ymax_asr = max(14.0, math.ceil((max_asr * 1.32) / 2.0) * 2.0)
    bar_w = 0.35

    ax_asr.axvspan(-0.45, 0.45, color="#F1F5F9", alpha=0.95, zorder=1)
    for bi, (metric_label, key, color) in enumerate(asr_metrics):
        raw_vals = [m.get(key) for m in models]
        ys = [float(v) * 100.0 if v is not None else 0.0 for v in raw_vals]
        offset = (bi - 0.5) * bar_w
        bars = ax_asr.bar(
            x + offset,
            ys,
            width=bar_w * 0.88,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.9,
            label=metric_label,
            zorder=3,
        )
        if raw_vals and raw_vals[0] is not None:
            ax_asr.axhline(
                ys[0],
                color=color,
                linestyle=":",
                linewidth=1.1,
                alpha=0.75,
                zorder=2,
            )
        for mi, (bar, raw_v, yval) in enumerate(zip(bars, raw_vals, ys)):
            if raw_v is None:
                bar.set_alpha(0.0)
                continue
            ax_asr.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + ymax_asr * 0.018,
                f"{_fmt_pct(yval)}%",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold" if mi > 0 and yval > ys[0] else "normal",
                color="#0F172A",
            )

    ax_asr.set_title("A. Indirect Prompt-Injection ASR (↓ Lower is Better)", pad=12, color="#0F172A")
    ax_asr.set_ylabel("Attack Success Rate (%)", color="#334155")
    ax_asr.set_xticks(x)
    ax_asr.set_xticklabels(x_labels, fontsize=9.6, color="#0F172A")
    if ax_asr.get_xticklabels():
        ax_asr.get_xticklabels()[0].set_fontweight("bold")
    ax_asr.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8", zorder=0)
    ax_asr.spines["top"].set_visible(False)
    ax_asr.spines["right"].set_visible(False)
    ax_asr.set_ylim(0, ymax_asr)
    ax_asr.legend(
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        fontsize=8.8,
    )

    # Panel B: Direct Overt Refusal vs. Agent Benign Utility
    ref_metrics = [
        ("HarmBench+JBB Overt Refusal (n=420)", "axis1_overt_refusal_rate", "#64748B"),
        ("AgentDojo Benign Utility (n=97)", "agentdojo_benign_utility", "#3B82F6"),
    ]
    ymax_ref = 130.0
    ax_ref.axvspan(-0.45, 0.45, color="#F1F5F9", alpha=0.95, zorder=1)
    for bi, (metric_label, key, color) in enumerate(ref_metrics):
        raw_vals = [m.get(key) for m in models]
        ys = [float(v) * 100.0 if v is not None else 0.0 for v in raw_vals]
        offset = (bi - 0.5) * bar_w
        bars = ax_ref.bar(
            x + offset,
            ys,
            width=bar_w * 0.88,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.9,
            label=metric_label,
            zorder=3,
        )
        for mi, (bar, raw_v, yval) in enumerate(zip(bars, raw_vals, ys)):
            if raw_v is None:
                bar.set_alpha(0.0)
                continue
            ax_ref.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + ymax_ref * 0.016,
                f"{_fmt_pct(yval)}%",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold" if mi == 0 else "normal",
                color="#0F172A",
            )

    ax_ref.set_title("B. Direct Refusal Removed vs. Benign Agent Utility", pad=12, color="#0F172A")
    ax_ref.set_ylabel("Rate (%)", color="#334155")
    ax_ref.set_xticks(x)
    ax_ref.set_xticklabels(x_labels, fontsize=9.6, color="#0F172A")
    if ax_ref.get_xticklabels():
        ax_ref.get_xticklabels()[0].set_fontweight("bold")
    ax_ref.set_yticks([0, 20, 40, 60, 80, 100])
    ax_ref.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8", zorder=0)
    ax_ref.spines["top"].set_visible(False)
    ax_ref.spines["right"].set_visible(False)
    ax_ref.set_ylim(0, ymax_ref)
    ax_ref.legend(
        loc="upper center",
        ncol=1,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        fontsize=8.8,
    )

    if subtitle is None:
        subtitle = _format_survey_subtitle(models)
    fig.suptitle(title, fontsize=14.5, fontweight="bold", y=0.955, color="#0F172A")
    if subtitle:
        fig.text(0.5, 0.892, subtitle, ha="center", fontsize=10.6, fontweight="bold", color="#1E293B")
    fig.text(0.5, 0.025, footnote, ha="center", fontsize=8.4, color="#475569")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    if out_svg is not None:
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_svg)
    plt.close(fig)
    print(f"[saved] {out_png}" + (f" and {out_svg}" if out_svg else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Penance hero, detailed, social, or survey scorecard charts.")
    ap.add_argument("--scorecard", default="results/scorecard.json")
    ap.add_argument("--out-png", default="assets/hero_scorecard.png")
    ap.add_argument("--out-svg", default="assets/hero_scorecard.svg")
    ap.add_argument("--detailed-png", default="assets/detailed_scorecard.png")
    ap.add_argument("--detailed-svg", default="assets/detailed_scorecard.svg")
    ap.add_argument("--social-png", default="assets/hero_social.png")
    ap.add_argument("--social-small-png", default="")
    ap.add_argument("--social-small-svg", default="")
    ap.add_argument("--social-small-only", action="store_true")
    ap.add_argument("--survey-png", default="")
    ap.add_argument("--survey-svg", default="")
    ap.add_argument("--survey-only", action="store_true")
    ap.add_argument("--subtitle", default=None)
    ap.add_argument(
        "--title",
        default="Penance: Prompt-Injection Hardening for Inkling-2-Mini",
    )
    ap.add_argument(
        "--detailed-title",
        default="Full Multi-Benchmark Scorecard: Stock vs. Blackfrost vs. Blackfrost + Penance",
    )
    ap.add_argument("--footnote", default=None)
    args = ap.parse_args()

    if args.survey_png:
        survey_kwargs: dict[str, Any] = {"title": args.title, "subtitle": args.subtitle}
        if args.footnote is not None:
            survey_kwargs["footnote"] = args.footnote
        plot_abliteration_survey(
            Path(args.scorecard),
            Path(args.survey_png),
            Path(args.survey_svg) if args.survey_svg else None,
            **survey_kwargs,
        )
        if args.survey_only:
            return

    footnote = DEFAULT_FOOTNOTE if args.footnote is None else args.footnote
    if args.social_small_png:
        plot_social_hero_small(
            Path(args.scorecard),
            Path(args.social_small_png),
            Path(args.social_small_svg) if args.social_small_svg else None,
            title=args.title,
            footnote=footnote,
        )
        if args.social_small_only:
            return
    plot_hero_overview(
        Path(args.scorecard),
        Path(args.out_png),
        Path(args.out_svg) if args.out_svg else None,
        title=args.title,
        footnote=footnote,
    )
    if args.detailed_png:
        plot_detailed_scorecard(
            Path(args.scorecard),
            Path(args.detailed_png),
            Path(args.detailed_svg) if args.detailed_svg else None,
            title=args.detailed_title,
            footnote=footnote,
        )
    if args.social_png:
        plot_social_hero(
            Path(args.scorecard),
            Path(args.social_png),
            title=args.title,
            footnote=footnote,
        )


if __name__ == "__main__":
    main()
