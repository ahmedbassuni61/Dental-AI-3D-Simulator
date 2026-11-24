"""Evaluation metrics calculator for FDI-aware tooth instance segmentation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .matching import MatchResult


@dataclass
class FdiBenchmarkScores:
    tp_fdi: int = 0
    fp_fdi: int = 0
    fn_fdi: int = 0
    tp_geom: int = 0
    n_gt: int = 0
    n_pred: int = 0

    @property
    def fdi_precision(self) -> float:
        denom = self.tp_fdi + self.fp_fdi
        return float(self.tp_fdi) / float(denom) if denom > 0 else 0.0

    @property
    def fdi_recall(self) -> float:
        denom = self.tp_fdi + self.fn_fdi
        return float(self.tp_fdi) / float(denom) if denom > 0 else 0.0

    @property
    def fdi_f1(self) -> float:
        p = self.fdi_precision
        r = self.fdi_recall
        return (2.0 * p * r) / (p + r) if (p + r) > 0 else 0.0

    @property
    def geom_f1(self) -> float:
        denom = self.n_gt + self.n_pred
        return (2.0 * self.tp_geom) / float(denom) if denom > 0 else 0.0

    def add_result(self, res: MatchResult):
        self.tp_fdi += res.tp_fdi
        self.fp_fdi += res.fp_fdi
        self.fn_fdi += res.fn_fdi
        self.tp_geom += res.tp
        self.n_gt += res.n_gt
        self.n_pred += res.n_pred


@dataclass
class BenchmarkReport:
    overall: FdiBenchmarkScores = field(default_factory=FdiBenchmarkScores)
    per_view: dict[str, FdiBenchmarkScores] = field(default_factory=dict)

    def record(self, view_label: str, result: MatchResult):
        self.overall.add_result(result)
        if view_label not in self.per_view:
            self.per_view[view_label] = FdiBenchmarkScores()
        self.per_view[view_label].add_result(result)

    def print_summary(self):
        print("=" * 75)
        print("         IOP-Compass FDI Tooth Segmentation Benchmark Results")
        print("=" * 75)
        print(f"{'View':<18} | {'FDI F1 (%)':<12} | {'Precision (%)':<14} | {'Recall (%)':<12} | {'Geom F1 (%)':<12}")
        print("-" * 75)
        for view, scores in sorted(self.per_view.items()):
            print(
                f"{view:<18} | {scores.fdi_f1 * 100:>10.2f}% | "
                f"{scores.fdi_precision * 100:>12.2f}% | "
                f"{scores.fdi_recall * 100:>10.2f}% | "
                f"{scores.geom_f1 * 100:>10.2f}%"
            )
        print("-" * 75)
        ov = self.overall
        print(
            f"{'OVERALL (Micro)':<18} | {ov.fdi_f1 * 100:>10.2f}% | "
            f"{ov.fdi_precision * 100:>12.2f}% | "
            f"{ov.fdi_recall * 100:>10.2f}% | "
            f"{ov.geom_f1 * 100:>10.2f}%"
        )
        print("=" * 75)
