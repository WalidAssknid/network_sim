"""
analytics.py
------------
Analyse statistique approfondie des résultats de simulation réseau.
Utilise NumPy et Pandas pour produire des métriques comparatives.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Tuple, Dict


class NetworkAnalytics:
    """
    Calcule des statistiques avancées sur les résultats de simulation.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self._validate()

    def _validate(self):
        required = {
            "network", "endpoint", "sim_latency_ms", "sim_throughput_kbps",
            "sim_jitter_ms", "sim_packet_loss_pct", "sim_retransmissions",
            "quality_score", "real_latency_ms", "real_size_kb", "fetch_success",
        }
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"Colonnes manquantes : {missing}")

    # ── 1. Résumé par réseau ─────────────────────────────────────────────────
    def summary_by_network(self) -> pd.DataFrame:
        """Agrégation statistique par profil réseau."""
        grp = self.df.groupby("network")
        agg = grp.agg(
            latency_mean=("sim_latency_ms", "mean"),
            latency_median=("sim_latency_ms", "median"),
            latency_p95=("sim_latency_ms", lambda x: np.percentile(x, 95)),
            latency_std=("sim_latency_ms", "std"),
            throughput_mean_kbps=("sim_throughput_kbps", "mean"),
            throughput_p5_kbps=("sim_throughput_kbps", lambda x: np.percentile(x, 5)),
            jitter_mean=("sim_jitter_ms", "mean"),
            packet_loss_mean_pct=("sim_packet_loss_pct", "mean"),
            retransmissions_total=("sim_retransmissions", "sum"),
            quality_mean=("quality_score", "mean"),
            quality_std=("quality_score", "std"),
            n_samples=("sim_latency_ms", "count"),
        ).round(2)

        # Rang global (moins = meilleur)
        agg["rank"] = agg["quality_mean"].rank(ascending=False).astype(int)
        return agg.sort_values("quality_mean", ascending=False)

    # ── 2. Résumé par endpoint ───────────────────────────────────────────────
    def summary_by_endpoint(self) -> pd.DataFrame:
        grp = self.df.groupby(["endpoint", "type"])
        agg = grp.agg(
            real_latency_ms=("real_latency_ms", "mean"),
            real_size_kb=("real_size_kb", "mean"),
            avg_quality_score=("quality_score", "mean"),
            best_network_quality=("quality_score", "max"),
            worst_network_quality=("quality_score", "min"),
        ).round(2)
        return agg.reset_index().sort_values("avg_quality_score", ascending=False)

    # ── 3. Matrice croisée endpoint × réseau ────────────────────────────────
    def pivot_quality(self) -> pd.DataFrame:
        """Matrice qualité : lignes = réseaux, colonnes = endpoints."""
        pivot = self.df.pivot_table(
            index="network",
            columns="endpoint",
            values="quality_score",
            aggfunc="mean",
        ).round(1)
        # Noms courts pour affichage
        pivot.columns = [c.split("–")[0].strip()[:20] for c in pivot.columns]
        return pivot

    # ── 4. Analyse de variance (ANOVA one-way) ───────────────────────────────
    def anova_networks(self) -> Dict:
        """
        Test ANOVA : est-ce que les réseaux ont un effet significatif
        sur la latence simulée ?
        """
        groups = [
            grp["sim_latency_ms"].values
            for _, grp in self.df.groupby("network")
        ]
        f_stat, p_value = stats.f_oneway(*groups)
        return {
            "F_statistic": round(float(f_stat), 4),
            "p_value": round(float(p_value), 6),
            "significant_at_0.05": bool(p_value < 0.05),
            "interpretation": (
                "Les types de réseau ont un effet SIGNIFICATIF sur la latence (p < 0.05)."
                if p_value < 0.05 else
                "Pas de différence significative entre les réseaux (p >= 0.05)."
            ),
        }

    # ── 5. Corrélation latence / qualité ────────────────────────────────────
    def correlation_matrix(self) -> pd.DataFrame:
        cols = [
            "sim_latency_ms", "sim_jitter_ms",
            "sim_throughput_kbps", "sim_packet_loss_pct",
            "sim_retransmissions", "quality_score",
        ]
        return self.df[cols].corr().round(3)

    # ── 6. Percentiles de latence par réseau ────────────────────────────────
    def latency_percentiles(self) -> pd.DataFrame:
        pcts = [10, 25, 50, 75, 90, 95, 99]
        rows = []
        for net, grp in self.df.groupby("network"):
            row = {"network": net}
            for p in pcts:
                row[f"p{p}"] = round(float(np.percentile(grp["sim_latency_ms"], p)), 2)
            rows.append(row)
        return pd.DataFrame(rows).set_index("network")

    # ── 7. Meilleur réseau par endpoint ─────────────────────────────────────
    def best_network_per_endpoint(self) -> pd.DataFrame:
        idx = self.df.groupby("endpoint")["quality_score"].idxmax()
        best = self.df.loc[idx, ["endpoint", "network", "quality_score",
                                  "sim_latency_ms", "sim_throughput_kbps"]].copy()
        best.columns = ["endpoint", "best_network", "quality_score",
                        "latency_ms", "throughput_kbps"]
        return best.round(2).reset_index(drop=True)

    # ── 8. Détection d'anomalies (Z-score) ──────────────────────────────────
    def detect_anomalies(self, threshold: float = 2.5) -> pd.DataFrame:
        """
        Détecte les mesures dont la latence est anormalement haute
        (Z-score > threshold).
        """
        df = self.df.copy()
        df["z_latency"] = np.abs(stats.zscore(df["sim_latency_ms"]))
        anomalies = df[df["z_latency"] > threshold][
            ["endpoint", "network", "sim_latency_ms", "z_latency", "sim_retransmissions"]
        ].sort_values("z_latency", ascending=False)
        return anomalies.round(3).reset_index(drop=True)

    # ── 9. Rapport complet ───────────────────────────────────────────────────
    def full_report(self) -> str:
        lines = [
            "Rapport d'analyse — Simulation performances reseau",
            f"Genere le : {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Echantillons totaux : {len(self.df):,}",
            "",
        ]

        lines += ["--- Resume par reseau (trie par qualite) ---"]
        net_sum = self.summary_by_network()
        lines.append(net_sum[["latency_mean", "latency_p95", "throughput_mean_kbps",
                               "packet_loss_mean_pct", "quality_mean", "rank"]].to_string())

        lines += ["", "--- Percentiles de latence (ms) ---"]
        lines.append(self.latency_percentiles().to_string())

        lines += ["", "--- Meilleur reseau par endpoint ---"]
        lines.append(self.best_network_per_endpoint().to_string(index=False))

        lines += ["", "--- Test ANOVA : effet du reseau sur la latence ---"]
        anova = self.anova_networks()
        for k, v in anova.items():
            lines.append(f"  {k:35s}: {v}")

        lines += ["", "--- Matrice de correlation ---"]
        lines.append(self.correlation_matrix().to_string())

        anomalies = self.detect_anomalies()
        lines += ["", f"--- Anomalies de latence (Z > 2.5) : {len(anomalies)} detectees ---"]
        if len(anomalies) > 0:
            lines.append(anomalies.head(10).to_string(index=False))
        else:
            lines.append("Aucune anomalie detectee.")

        lines.append("")
        return "\n".join(lines)
