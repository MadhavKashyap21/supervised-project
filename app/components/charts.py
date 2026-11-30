"""
Chart generation components using Matplotlib and Altair (no plotly required).
Provides gauge charts, radar charts, bar charts, and confusion matrices.
"""
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
from typing import Dict, List


# ── Colour palette ─────────────────────────────────────────────────────────────
CLR_HIGH   = "#10B981"   # green
CLR_MID    = "#F59E0B"   # amber
CLR_LOW    = "#EF4444"   # red
CLR_BLUE   = "#3B82F6"
CLR_DARK   = "#0F172A"
CLR_CARD   = "#1E293B"
CLR_TEXT   = "#F1F5F9"
CLR_MUTED  = "#94A3B8"


def _score_color(pct: float) -> str:
    if pct >= 75:
        return CLR_HIGH
    elif pct >= 50:
        return CLR_MID
    return CLR_LOW


def create_gauge_chart(score_pct: float):
    """
    Renders a semi-circular gauge chart using pure Matplotlib.
    Returns a matplotlib Figure (no plotly required).
    """
    fig, ax = plt.subplots(figsize=(5, 3), subplot_kw=dict(polar=False))
    fig.patch.set_facecolor(CLR_CARD)
    ax.set_facecolor(CLR_CARD)
    ax.axis("off")

    # Background arc segments
    segments = [
        (0,   50,  "#3F2020"),
        (50,  75,  "#3F3A1A"),
        (75,  100, "#1A3A28"),
    ]
    for start, end, color in segments:
        theta = np.linspace(np.pi * (1 - start / 100), np.pi * (1 - end / 100), 60)
        r_in, r_out = 0.55, 0.85
        xs = np.concatenate([r_out * np.cos(theta), r_in * np.cos(theta[::-1])])
        ys = np.concatenate([r_out * np.sin(theta), r_in * np.sin(theta[::-1])])
        ax.fill(xs, ys, color=color, transform=ax.transData)

    # Filled arc (score)
    color = _score_color(score_pct)
    theta = np.linspace(np.pi, np.pi * (1 - score_pct / 100), 120)
    r_in, r_out = 0.55, 0.85
    xs = np.concatenate([r_out * np.cos(theta), r_in * np.cos(theta[::-1])])
    ys = np.concatenate([r_out * np.sin(theta), r_in * np.sin(theta[::-1])])
    ax.fill(xs, ys, color=color, alpha=0.95)

    # Needle
    needle_angle = np.pi * (1 - score_pct / 100)
    ax.annotate("", xy=(0.70 * np.cos(needle_angle), 0.70 * np.sin(needle_angle)),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=CLR_TEXT, lw=2.5))
    circ = plt.Circle((0, 0), 0.07, color=CLR_TEXT, zorder=10)
    ax.add_patch(circ)

    # Labels
    ax.text(0, -0.15, f"{score_pct:.1f}%",
            ha="center", va="center", fontsize=24, fontweight="bold",
            color=CLR_TEXT, transform=ax.transData)
    ax.text(0, -0.35, "Match Score",
            ha="center", va="center", fontsize=10, color=CLR_MUTED)
    ax.text(-0.95, -0.05, "0%",  fontsize=8, color=CLR_MUTED, ha="center")
    ax.text( 0.95, -0.05, "100%", fontsize=8, color=CLR_MUTED, ha="center")

    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.5, 1.1)
    plt.tight_layout(pad=0.2)
    return fig


def create_radar_chart(metrics_dict: Dict[str, float]):
    """
    Renders a radar/spider chart for multi-criteria score alignment.
    """
    labels = list(metrics_dict.keys())
    values = [v * 100 if v <= 1.0 else v for v in metrics_dict.values()]
    N = len(labels)
    if N < 3:
        return None

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    values_plot = values + [values[0]]
    angles_plot = angles + [angles[0]]

    fig, ax = plt.subplots(figsize=(4.5, 4.5), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(CLR_CARD)
    ax.set_facecolor(CLR_CARD)

    # Grid
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_rlim(0, 100)
    ax.set_rticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=7, color=CLR_MUTED)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=8.5, color=CLR_TEXT, fontweight="bold")
    ax.tick_params(colors=CLR_MUTED)
    ax.spines["polar"].set_color(CLR_MUTED)
    ax.grid(color=CLR_MUTED, alpha=0.25, linewidth=0.7)

    # Fill area
    ax.fill(angles_plot, values_plot, color=CLR_BLUE, alpha=0.30)
    ax.plot(angles_plot, values_plot, color=CLR_BLUE, linewidth=2.2)
    ax.scatter(angles, values, color=CLR_HIGH, s=55, zorder=5)

    plt.tight_layout(pad=0.5)
    return fig


def create_feature_importance_chart(importances: Dict[str, float]):
    """
    Horizontal bar chart for XGBoost feature importances (matplotlib).
    """
    items = sorted(importances.items(), key=lambda x: x[1])
    features = [k.replace("_", " ").title() for k, _ in items]
    vals = [v for _, v in items]

    cmap = plt.colormaps["Blues"]
    colors = [cmap(0.35 + 0.6 * (v / max(vals))) for v in vals]

    fig, ax = plt.subplots(figsize=(8, max(3, len(features) * 0.55)))
    fig.patch.set_facecolor(CLR_CARD)
    ax.set_facecolor(CLR_CARD)

    bars = ax.barh(features, vals, color=colors, edgecolor=CLR_CARD, height=0.6)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{v:.4f}", va="center", fontsize=8, color=CLR_TEXT, fontweight="bold")

    ax.set_xlabel("Feature Importance (Gain)", color=CLR_MUTED, fontsize=9)
    ax.set_title("XGBoost Feature Importances", color=CLR_TEXT, fontsize=12,
                 fontweight="bold", pad=10)
    ax.tick_params(colors=CLR_TEXT, labelsize=9)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color(CLR_MUTED)
    ax.set_xlim(0, max(vals) * 1.25)
    ax.xaxis.label.set_color(CLR_MUTED)
    for spine in ax.spines.values():
        spine.set_edgecolor(CLR_MUTED)

    plt.tight_layout()
    return fig


def create_confusion_matrix_chart(cm: list):
    """
    Styled heatmap confusion matrix using matplotlib/seaborn.
    """
    import seaborn as sns
    import pandas as pd

    labels = ["Low Match (0)", "Good Match (1)"]
    cm_df = pd.DataFrame(cm, index=[f"Actual: {l}" for l in labels],
                         columns=[f"Predicted: {l}" for l in labels])

    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor(CLR_CARD)
    ax.set_facecolor(CLR_CARD)

    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", linewidths=1.5,
                linecolor=CLR_CARD, ax=ax, cbar=False,
                annot_kws={"size": 15, "weight": "bold", "color": CLR_DARK})
    ax.set_title("Confusion Matrix — Match Prediction", color=CLR_TEXT,
                 fontsize=12, fontweight="bold", pad=12)
    ax.tick_params(colors=CLR_TEXT, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(CLR_MUTED)
    ax.xaxis.label.set_color(CLR_MUTED)
    ax.yaxis.label.set_color(CLR_MUTED)
    plt.tight_layout()
    return fig


def create_score_distribution_chart(df, col: str = "final_score", label_col: str = None):
    """
    Score distribution histogram using altair (installed in venv).
    Returns an altair Chart.
    """
    try:
        import altair as alt
        base = alt.Chart(df[[col] + ([label_col] if label_col and label_col in df.columns else [])].dropna())
        color_enc = alt.Color(label_col + ":N",
                              scale=alt.Scale(range=["#10B981", "#3B82F6", "#F59E0B", "#EF4444"]),
                              title="Match Strength") if label_col and label_col in df.columns else alt.value(CLR_BLUE)
        chart = (
            base.mark_bar(opacity=0.85, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                alt.X(col + ":Q", bin=alt.Bin(maxbins=40), title="Score (0.0 – 1.0)"),
                alt.Y("count():Q", title="Frequency"),
                color=color_enc,
                tooltip=[col, "count()"]
            )
            .properties(height=280, title=f"Distribution of {col.replace('_', ' ').title()}")
            .configure_view(strokeOpacity=0)
            .configure_axis(labelColor=CLR_TEXT, titleColor=CLR_MUTED, gridColor="#334155")
            .configure_title(color=CLR_TEXT, fontSize=13, fontWeight="bold")
            .configure_legend(labelColor=CLR_TEXT, titleColor=CLR_MUTED)
        )
        return chart
    except Exception:
        return None


def create_correlation_heatmap(df, cols: List[str]):
    """Correlation heatmap using altair."""
    try:
        import altair as alt
        corr = df[cols].corr().reset_index().melt("index")
        corr.columns = ["Feature A", "Feature B", "Correlation"]
        chart = (
            alt.Chart(corr)
            .mark_rect()
            .encode(
                x=alt.X("Feature A:N", axis=alt.Axis(labelAngle=-35, labelColor=CLR_TEXT, titleColor=CLR_MUTED)),
                y=alt.Y("Feature B:N", axis=alt.Axis(labelColor=CLR_TEXT, titleColor=CLR_MUTED)),
                color=alt.Color("Correlation:Q",
                                scale=alt.Scale(scheme="blues", domain=[0, 1])),
                tooltip=["Feature A", "Feature B", alt.Tooltip("Correlation:Q", format=".3f")]
            )
            .properties(height=320, title="Pearson Correlation Matrix")
            .configure_view(strokeOpacity=0)
            .configure_title(color=CLR_TEXT, fontSize=13, fontWeight="bold")
        )
        return chart
    except Exception:
        return None
