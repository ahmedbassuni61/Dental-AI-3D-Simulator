"""Instance matching between predicted and ground-truth teeth using Hungarian algorithm."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class ToothMatch:
    gt_index: int
    pred_index: int
    iou: float
    gt_fdi: int | None
    pred_fdi: int | None

    @property
    def fdi_correct(self) -> bool:
        return self.gt_fdi is not None and self.pred_fdi is not None and self.gt_fdi == self.pred_fdi


@dataclass
class MatchResult:
    matches: list[ToothMatch]
    unmatched_gt: list[int]
    unmatched_pred: list[int]
    n_gt: int
    n_pred: int

    @property
    def tp(self) -> int:
        """Geometrically matched true positives."""
        return len(self.matches)

    @property
    def tp_fdi(self) -> int:
        """FDI-aware true positives (IoU >= threshold AND FDI is correct)."""
        return sum(1 for m in self.matches if m.fdi_correct)

    @property
    def fp(self) -> int:
        return self.n_pred - self.tp

    @property
    def fp_fdi(self) -> int:
        """FDI-aware false positives (unmatched predictions + matched with wrong FDI)."""
        return self.n_pred - self.tp_fdi

    @property
    def fn_fdi(self) -> int:
        """FDI-aware false negatives (unmatched GT + matched with wrong FDI)."""
        return self.n_gt - self.tp_fdi


def compute_mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    """Compute IoU between two boolean masks."""
    intersection = np.logical_and(m1, m2).sum()
    if intersection == 0:
        return 0.0
    union = np.logical_or(m1, m2).sum()
    if union == 0:
        return 0.0
    return float(intersection) / float(union)


def match_instances(
    gt_masks: list[np.ndarray],
    gt_fdis: list[int | None],
    pred_masks: list[np.ndarray],
    pred_fdis: list[int | None],
    iou_threshold: float = 0.50,
) -> MatchResult:
    """Optimal 1-to-1 bipartite matching on mask IoU using Hungarian algorithm."""
    n_gt = len(gt_masks)
    n_pred = len(pred_masks)

    if n_gt == 0 and n_pred == 0:
        return MatchResult(matches=[], unmatched_gt=[], unmatched_pred=[], n_gt=0, n_pred=0)
    if n_gt == 0:
        return MatchResult(matches=[], unmatched_gt=[], unmatched_pred=list(range(n_pred)), n_gt=0, n_pred=n_pred)
    if n_pred == 0:
        return MatchResult(matches=[], unmatched_gt=list(range(n_gt)), unmatched_pred=[], n_gt=n_gt, n_pred=0)

    # Build IoU cost matrix
    iou_matrix = np.zeros((n_gt, n_pred), dtype=np.float32)
    for i, gm in enumerate(gt_masks):
        for j, pm in enumerate(pred_masks):
            iou_matrix[i, j] = compute_mask_iou(gm, pm)

    # Hungarian assignment maximizes total IoU (minimize -IoU)
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)

    matches: list[ToothMatch] = []
    matched_gt = set()
    matched_pred = set()

    for r, c in zip(row_ind, col_ind):
        iou = float(iou_matrix[r, c])
        if iou >= iou_threshold:
            matches.append(
                ToothMatch(
                    gt_index=r,
                    pred_index=c,
                    iou=iou,
                    gt_fdi=gt_fdis[r],
                    pred_fdi=pred_fdis[c],
                )
            )
            matched_gt.add(r)
            matched_pred.add(c)

    unmatched_gt = [i for i in range(n_gt) if i not in matched_gt]
    unmatched_pred = [j for j in range(n_pred) if j not in matched_pred]

    return MatchResult(
        matches=matches,
        unmatched_gt=unmatched_gt,
        unmatched_pred=unmatched_pred,
        n_gt=n_gt,
        n_pred=n_pred,
    )
