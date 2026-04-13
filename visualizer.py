"""
visualizer.py
-------------
Genere tous les graphiques de l'analyse reseau.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns

NET_COLORS = {
    "Fibre (1 Gbps)":   "#2ecc71",
    "WiFi 5 GHz":       "#3498db",
    "WiFi 2.4 GHz":     "#9b59b6",
    "4G LTE":           "#e67e22",
    "3G":               "#e74c3c",
    "Satellite (LEO)":  "#1abc9c",
}

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.facecolor":  "#0d1117",
    "axes.facecolor":    "#161b22",
    "text.color":        "#e6edf3",
    "axes.labelcolor":   "#e6edf3",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "axes.edgecolor":    "#30363d",
    "grid.color":        "#21262d",
    "grid.alpha":        0.8,
})

OUT = "results/plots"
os.makedirs(OUT, exist_ok=True)


def _save(fig, name: str):
    path = f"{OUT}/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Sauvegarde : {path}")
    return path


def plot_dashboard(df: pd.DataFrame) -> str:
    fig = plt.figure(figsize=(20, 14))
    fig.suptitle(
        "Network Performance Simulator — Vue d'ensemble",
        fontsize=18, fontweight="bold", color="#58a6ff", y=0.98,
    )
    gs = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

    nets = list(NET_COLORS.keys())
    colors = [NET_COLORS[n] for n in nets]

    ax1 = fig.add_subplot(gs[0, :2])
    medians = df.groupby("network")["sim_latency_ms"].median().reindex(nets)
    p95s    = df.groupby("network")["sim_latency_ms"].quantile(0.95).reindex(nets)
    bars = ax1.barh(nets, medians, color=colors, alpha=0.85, height=0.55)
    ax1.barh(nets, p95s - medians, left=medians, color=colors, alpha=0.3, height=0.55,
             label="P95 - Mediane")
    for bar, val in zip(bars, medians):
        ax1.text(bar.get_width() + 2, bar.get_y() + bar.get_height() / 2,
                 f"{val:.0f} ms", va="center", fontsize=9, color="#e6edf3")
    ax1.set_xlabel("Latence (ms)")
    ax1.set_title("Latence mediane + P95 par reseau", fontsize=11, color="#8b949e")
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(gs[0, 2])
    qs = df.groupby("network")["quality_score"].mean().reindex(nets)
    wedges, texts, autotexts = ax2.pie(
        qs, labels=None, colors=colors, autopct="%1.0f%%",
        startangle=140, pctdistance=0.75,
        wedgeprops={"edgecolor": "#0d1117", "linewidth": 1.5},
    )
    for at in autotexts:
        at.set_fontsize(8)
        at.set_color("white")
    ax2.legend(nets, loc="lower left", fontsize=7,
               bbox_to_anchor=(-0.15, -0.15), frameon=False)
    ax2.set_title("Part du score qualite", fontsize=11, color="#8b949e")

    ax3 = fig.add_subplot(gs[1, :2])
    tput = df.groupby("network")["sim_throughput_kbps"].mean().reindex(nets) / 1024
    b = ax3.bar(nets, tput, color=colors, alpha=0.85, width=0.55)
    for bar, val in zip(b, tput):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f"{val:.1f}", ha="center", fontsize=9, color="#e6edf3")
    ax3.set_ylabel("Debit moyen (Mbps)")
    ax3.set_title("Debit moyen simule par reseau", fontsize=11, color="#8b949e")
    ax3.tick_params(axis="x", rotation=20)

    ax4 = fig.add_subplot(gs[1, 2])
    loss = df.groupby("network")["sim_packet_loss_pct"].mean().reindex(nets)
    ax4.barh(nets, loss, color=colors, alpha=0.85, height=0.55)
    ax4.set_xlabel("Perte paquets (%)")
    ax4.set_title("Pertes de paquets moyennes", fontsize=11, color="#8b949e")

    ax5 = fig.add_subplot(gs[2, :])
    data_by_net = [df[df["network"] == n]["sim_latency_ms"].values for n in nets]
    parts = ax5.violinplot(data_by_net, positions=range(len(nets)),
                           showmedians=True, showextrema=True)
    for pc, col in zip(parts["bodies"], colors):
        pc.set_facecolor(col)
        pc.set_alpha(0.6)
    parts["cmedians"].set_color("#ffffff")
    parts["cbars"].set_color("#ffffff")
    parts["cmaxes"].set_color("#ffffff")
    parts["cmins"].set_color("#ffffff")
    ax5.set_xticks(range(len(nets)))
    ax5.set_xticklabels(nets, rotation=15)
    ax5.set_ylabel("Latence simulee (ms)")
    ax5.set_title("Distribution complete des latences par reseau", fontsize=11, color="#8b949e")
    ax5.grid(axis="y", alpha=0.4)

    return _save(fig, "dashboard")


def plot_heatmap_quality(df: pd.DataFrame) -> str:
    pivot = df.pivot_table(
        index="network", columns="endpoint",
        values="quality_score", aggfunc="mean",
    )
    pivot.columns = [c.split("-")[-1].strip()[:18] for c in pivot.columns]

    fig, ax = plt.subplots(figsize=(16, 6))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    cmap = sns.diverging_palette(10, 130, as_cmap=True)
    sns.heatmap(
        pivot, annot=True, fmt=".1f", cmap=cmap,
        vmin=0, vmax=100, linewidths=0.5, linecolor="#0d1117",
        ax=ax, cbar_kws={"label": "Score qualite (0-100)"},
        annot_kws={"size": 11, "weight": "bold"},
    )
    ax.set_title("Score de qualite moyen : Reseau x Endpoint",
                 fontsize=14, color="#58a6ff", pad=15)
    ax.set_xlabel("Endpoint", color="#8b949e")
    ax.set_ylabel("Reseau", color="#8b949e")
    ax.tick_params(colors="#e6edf3", rotation=20)

    return _save(fig, "heatmap_quality")


def plot_latency_by_endpoint(df: pd.DataFrame) -> str:
    endpoints = df["endpoint"].unique()
    nets = list(NET_COLORS.keys())
    x = np.arange(len(nets))
    width = 0.13

    fig, ax = plt.subplots(figsize=(18, 7))
    for i, ep in enumerate(endpoints):
        sub = df[df["endpoint"] == ep]
        vals = [sub[sub["network"] == n]["sim_latency_ms"].mean() for n in nets]
        offset = (i - len(endpoints) / 2) * width
        ax.bar(x + offset, vals, width, label=ep.split("-")[-1].strip()[:20], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(nets, rotation=20)
    ax.set_ylabel("Latence simulee moyenne (ms)")
    ax.set_title("Latence simulee par reseau et par endpoint",
                 fontsize=14, color="#58a6ff")
    ax.legend(fontsize=8, loc="upper left", framealpha=0.15)
    ax.grid(axis="y", alpha=0.4)

    return _save(fig, "latency_by_endpoint")


def plot_cdf_latency(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(12, 7))
    for net, color in NET_COLORS.items():
        data = np.sort(df[df["network"] == net]["sim_latency_ms"].values)
        cdf = np.arange(1, len(data) + 1) / len(data)
        ax.plot(data, cdf, label=net, color=color, linewidth=2.5)

    ax.axvline(100, color="#f0e68c", linestyle="--", alpha=0.5, label="Seuil 100 ms")
    ax.axvline(300, color="#ff6b6b", linestyle="--", alpha=0.5, label="Seuil 300 ms")
    ax.set_xlabel("Latence simulee (ms)")
    ax.set_ylabel("Probabilite cumulee")
    ax.set_title("CDF des latences simulees par reseau", fontsize=14, color="#58a6ff")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.4)
    ax.set_xlim(left=0)

    return _save(fig, "cdf_latency")


def plot_scatter_tput_latency(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(13, 8))
    for net, color in NET_COLORS.items():
        sub = df[df["network"] == net]
        ax.scatter(
            sub["sim_latency_ms"],
            sub["sim_throughput_kbps"] / 1024,
            c=color, label=net, alpha=0.55, s=40, edgecolors="none",
        )
    ax.set_xlabel("Latence simulee (ms)")
    ax.set_ylabel("Debit simule (Mbps)")
    ax.set_title("Debit vs Latence — tous endpoints confondus", fontsize=14, color="#58a6ff")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.4)

    return _save(fig, "scatter_throughput_latency")


def plot_correlation(df: pd.DataFrame) -> str:
    cols = ["sim_latency_ms", "sim_jitter_ms", "sim_throughput_kbps",
            "sim_packet_loss_pct", "sim_retransmissions", "quality_score"]
    labels = ["Latence", "Gigue", "Debit", "Pertes paquets", "Retransmissions", "Score qualite"]
    corr = df[cols].corr()
    corr.index = labels
    corr.columns = labels

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor("#0d1117")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm",
        vmin=-1, vmax=1, mask=mask,
        linewidths=0.5, linecolor="#0d1117", ax=ax,
        annot_kws={"size": 11},
    )
    ax.set_title("Matrice de correlation des metriques reseau",
                 fontsize=14, color="#58a6ff", pad=15)
    ax.tick_params(colors="#e6edf3")

    return _save(fig, "correlation_matrix")


def plot_boxplot_per_network(df: pd.DataFrame) -> str:
    nets = list(NET_COLORS.keys())
    data = [df[df["network"] == n]["sim_latency_ms"].values for n in nets]
    colors = [NET_COLORS[n] for n in nets]

    fig, ax = plt.subplots(figsize=(14, 7))
    bp = ax.boxplot(data, patch_artist=True, notch=True,
                    medianprops={"color": "white", "linewidth": 2},
                    whiskerprops={"color": "#8b949e"},
                    capprops={"color": "#8b949e"},
                    flierprops={"marker": "o", "markersize": 3, "alpha": 0.4})
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.set_xticks(range(1, len(nets) + 1))
    ax.set_xticklabels(nets, rotation=20)
    ax.set_ylabel("Latence simulee (ms)")
    ax.set_title("Distribution des latences par reseau (boxplot, IC 95%)",
                 fontsize=14, color="#58a6ff")
    ax.grid(axis="y", alpha=0.4)

    return _save(fig, "boxplot_latency")


def plot_retransmissions(df: pd.DataFrame) -> str:
    grp = df.groupby("network")["sim_retransmissions"].agg(["sum", "mean"]).reindex(
        list(NET_COLORS.keys())
    )
    nets = grp.index.tolist()
    colors = [NET_COLORS[n] for n in nets]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    ax1.barh(nets, grp["sum"], color=colors, alpha=0.85, height=0.55)
    ax1.set_xlabel("Retransmissions totales")
    ax1.set_title("Total retransmissions TCP par reseau", color="#8b949e")

    ax2.barh(nets, grp["mean"], color=colors, alpha=0.85, height=0.55)
    ax2.set_xlabel("Retransmissions moyennes / requete")
    ax2.set_title("Moyenne retransmissions par requete", color="#8b949e")

    fig.suptitle("Impact des pertes de paquets — Retransmissions TCP",
                 fontsize=14, color="#58a6ff")

    return _save(fig, "retransmissions_tcp")


def generate_all(df: pd.DataFrame) -> list:
    print("Generation des graphiques...")
    paths = []
    paths.append(plot_dashboard(df))
    paths.append(plot_heatmap_quality(df))
    paths.append(plot_latency_by_endpoint(df))
    paths.append(plot_cdf_latency(df))
    paths.append(plot_scatter_tput_latency(df))
    paths.append(plot_correlation(df))
    paths.append(plot_boxplot_per_network(df))
    paths.append(plot_retransmissions(df))
    return paths
