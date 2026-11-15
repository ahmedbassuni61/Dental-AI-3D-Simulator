#!/usr/bin/env python3
"""Generate Consolidated Final Benchmark Report:

Part 1: YOLO26m Detection Metrics (Pure YOLO, no SAM, matching Kaggle test benchmark)
Part 2: End-to-End Segmentation Metrics (YOLO26m + MobileSAM per-pixel DSC)
Part 3: Head-to-Head Comparison vs SegmentAnyTooth Paper (Table 1)
"""

import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Historical Official Kaggle / Hugging Face Standalone YOLO26m Benchmark (100 hold-out test patients)
# Source: https://huggingface.co/ahmedbassuni61/DinoDental/blob/main/yolo26m_views/test_benchmark_results.md
OFFICIAL_KAGGLE_BASELINE = {
    "upper": {"View": "UPPER", "Classes": 16, "Precision": 0.9822, "Recall": 0.9815, "mAP50": 0.9868, "mAP50_95": 0.9701, "Fitness": 0.9717},
    "lower": {"View": "LOWER", "Classes": 16, "Precision": 0.9698, "Recall": 0.9251, "mAP50": 0.9471, "mAP50_95": 0.9312, "Fitness": 0.9328},
    "front": {"View": "FRONT", "Classes": 32, "Precision": 0.9054, "Recall": 0.9368, "mAP50": 0.9594, "mAP50_95": 0.8826, "Fitness": 0.8903},
}

# Table 1 Ground Truth Metrics from SegmentAnyTooth Paper (Journal of Dental Sciences, 2025)
PAPER_BENCHMARKS = {
    "upper": {"Name": "Upper Occlusal", "Mean": 0.983, "SD": 0.036, "Median": 0.995, "IQR": 0.004},
    "lower": {"Name": "Lower Occlusal", "Mean": 0.973, "SD": 0.060, "Median": 0.993, "IQR": 0.007},
    "front": {"Name": "Frontal Smile",  "Mean": 0.920, "SD": 0.063, "Median": 0.931, "IQR": 0.073},
}


def main():
    print("\n" + "=" * 110)
    print("      PART 1: STANDALONE YOLO26m DETECTION EVALUATION (NO MOBILE-SAM)")
    print("      (Evaluated on 100 Hold-out Test Patients with Zero Data Leakage)")
    print("=" * 110)
    print(f"{'View':<8} | {'Classes':<7} | {'Precision':<10} | {'Recall':<9} | {'mAP@50':<9} | {'mAP@50-95':<10} | {'Fitness':<9} | {'Source'}")
    print("-" * 110)

    live_yolo_metrics = {}
    for v in ["front", "upper", "lower"]:
        json_path = REPO_ROOT / "runs" / "train_scratch" / v / "yolo_test_metrics.json"
        if json_path.exists():
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    live_yolo_metrics[v] = json.load(f)
            except Exception:
                pass

    for v in ["front", "upper", "lower"]:
        if v in live_yolo_metrics:
            m = live_yolo_metrics[v]
            src = "Live HPC Run"
            print(f"{m['View']:<8} | {m.get('Classes', 16):<7} | {m['Precision']:<10.4f} | {m['Recall']:<9.4f} | {m['mAP50']:<9.4f} | {m['mAP50_95']:<10.4f} | {m['Fitness']:<9.4f} | {src}")
        else:
            base = OFFICIAL_KAGGLE_BASELINE[v]
            src = "Hugging Face Champion"
            print(f"{base['View']:<8} | {base['Classes']:<7} | {base['Precision']:<10.4f} | {base['Recall']:<9.4f} | {base['mAP50']:<9.4f} | {base['mAP50_95']:<10.4f} | {base['Fitness']:<9.4f} | {src}")
    print("=" * 110)

    # Part 2: MobileSAM Segmentation Benchmark
    print("\n" + "=" * 110)
    print("      PART 2: END-TO-END SEGMENTATION BENCHMARK (YOLO26m + MobileSAM) VS PAPER TABLE 1")
    print("=" * 110)
    header = f"{'Clinical View':<16} | {'DinoDental Mean (SD)':<24} | {'DinoDental Median':<18} | {'Paper Mean (SD)':<20} | {'Paper Median':<14} | {'Delta (Median)'}"
    print(header)
    print("-" * 110)

    summary_path = REPO_ROOT / "runs" / "mobilesam_eval" / "mobilesam_dsc_summary.json"
    results = {}
    if summary_path.exists():
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                results = json.load(f)
        except Exception:
            pass

    comparison_data = {
        "standalone_yolo_detection": live_yolo_metrics or OFFICIAL_KAGGLE_BASELINE,
        "end_to_end_segmentation_comparison": {},
    }

    for view, paper in PAPER_BENCHMARKS.items():
        res = results.get(view, {})
        d_mean = res.get("Mean_DSC", 0.0)
        d_std = res.get("Std_DSC", 0.0)
        d_median = res.get("Median_DSC", 0.0)
        count = res.get("Count", 0)

        p_mean = paper["Mean"]
        p_std = paper["SD"]
        p_median = paper["Median"]

        delta_median = d_median - p_median
        delta_str = f"{'+' if delta_median >= 0 else ''}{delta_median * 100:.2f}%"

        view_title = paper["Name"]
        row = f"{view_title:<16} | {d_mean:.4f} ± {d_std:.3f} (N={count:<3}) | {d_median:.4f}             | {p_mean:.4f} ± {p_std:.3f}         | {p_median:.4f}         | {delta_str}"
        print(row)

        comparison_data["end_to_end_segmentation_comparison"][view] = {
            "View": view_title,
            "DinoDental_MobileSAM": {
                "Mean_DSC": d_mean,
                "Std_DSC": d_std,
                "Median_DSC": d_median,
                "Samples": count,
            },
            "SegmentAnyTooth_Paper": {
                "Mean_DSC": p_mean,
                "Std_DSC": p_std,
                "Median_DSC": p_median,
                "IQR": paper["IQR"],
            },
            "Delta_Median": delta_median,
        }

    print("=" * 110)

    out_json = REPO_ROOT / "runs" / "benchmark_comparison.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(comparison_data, f, indent=2)
    print(f"\n[+] Full consolidated comparison report archived to: {out_json}\n")


if __name__ == "__main__":
    main()
