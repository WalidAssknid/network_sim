"""
main.py
-------
Point d'entrée principal du simulateur de performances réseau.
Usage : python main.py
"""

import os
import sys
import time
import json

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from fetcher import NetworkFetcher, PUBLIC_ENDPOINTS, NETWORK_PROFILES
from analytics import NetworkAnalytics
from visualizer import generate_all


def print_config():
    total = len(PUBLIC_ENDPOINTS) * len(NETWORK_PROFILES) * NetworkFetcher.REPEATS
    print(f"Endpoints  : {len(PUBLIC_ENDPOINTS)}")
    print(f"Reseaux    : {len(NETWORK_PROFILES)}")
    print(f"Repetitions: {NetworkFetcher.REPEATS} par endpoint")
    print(f"Echantillons totaux : {total}")
    print()
    print("Profils reseau :")
    for name, p in NETWORK_PROFILES.items():
        print(f"  {name:<22}  latence={p['latency_base_ms']:>4} ms  "
              f"bw={p['bandwidth_mbps']:>5} Mbps  perte={p['packet_loss_pct']}%")
    print()
    print("Endpoints publics :")
    for name in PUBLIC_ENDPOINTS:
        print(f"  {name}")


def main():
    print_config()
    print()

    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)

    # Phase 1 — Fetch + simulation
    print("Phase 1 : fetch reel + simulation reseau")
    t0 = time.perf_counter()

    fetcher = NetworkFetcher(verbose=True)
    df = fetcher.run()

    elapsed = time.perf_counter() - t0
    print(f"\nFetch termine en {elapsed:.1f}s — {len(df)} lignes generees")

    csv_path = "data/simulation_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Donnees sauvegardees : {csv_path}")

    # Phase 2 — Analyse statistique
    print("\nPhase 2 : analyse statistique")

    analytics = NetworkAnalytics(df)

    report = analytics.full_report()
    print(report)

    report_path = "results/rapport_analyse.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Rapport sauvegarde : {report_path}")

    analytics.summary_by_network().to_csv("results/summary_network.csv")
    analytics.summary_by_endpoint().to_csv("results/summary_endpoint.csv", index=False)
    analytics.latency_percentiles().to_csv("results/latency_percentiles.csv")
    analytics.best_network_per_endpoint().to_csv("results/best_network.csv", index=False)

    net_sum = analytics.summary_by_network()
    summary_json = {
        "total_samples": len(df),
        "networks": {
            net: {
                "quality_score": float(row["quality_mean"]),
                "latency_median_ms": float(row["latency_median"]),
                "throughput_mean_kbps": float(row["throughput_mean_kbps"]),
                "packet_loss_pct": float(row["packet_loss_mean_pct"]),
                "rank": int(row["rank"]),
            }
            for net, row in net_sum.iterrows()
        },
        "anova": analytics.anova_networks(),
    }
    with open("results/summary.json", "w") as f:
        json.dump(summary_json, f, indent=2)

    # Phase 3 — Graphiques
    print("\nPhase 3 : generation des graphiques")
    plot_paths = generate_all(df)

    # Synthese
    print("\nClassement des reseaux par score qualite moyen :")
    net_sum_sorted = net_sum.sort_values("quality_mean", ascending=False)
    for i, (net, row) in enumerate(net_sum_sorted.iterrows(), 1):
        bar = "█" * int(row["quality_mean"] / 4)
        print(f"  {i}. {net:<22} {bar:<25} {row['quality_mean']:.1f}/100")

    all_latencies = df["sim_latency_ms"].values
    print(f"\nStatistiques globales de latence :")
    print(f"  Min    : {np.min(all_latencies):.1f} ms")
    print(f"  Mediane: {np.median(all_latencies):.1f} ms")
    print(f"  Moyenne: {np.mean(all_latencies):.1f} ms")
    print(f"  P95    : {np.percentile(all_latencies, 95):.1f} ms")
    print(f"  Max    : {np.max(all_latencies):.1f} ms")
    print(f"  Std    : {np.std(all_latencies):.1f} ms")

    total_time = time.perf_counter() - t0
    print(f"\nTermine en {total_time:.1f}s")


if __name__ == "__main__":
    main()
