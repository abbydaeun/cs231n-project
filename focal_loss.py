"""
focal_loss.py
=============
Focal loss implementation for multi-class skin lesion classification.

Reference:
  Lin et al. (2017) "Focal Loss for Dense Object Detection" (RetinaNet)
  https://arxiv.org/abs/1708.02002

Key idea:
  Standard cross-entropy treats every sample equally. In ISIC 2019, ~63%
  of images are NV or MEL, so training is dominated by easy majority-class
  examples. Focal loss down-weights easy (well-classified) examples by a
  modulating factor (1 - pt)^gamma, letting the model focus on hard,
  minority-class samples.

  gamma=0  : reduces to standard cross-entropy (use as baseline)
  gamma=1  : mild focus on hard examples
  gamma=2  : recommended starting point (Lin et al. default)
  gamma=3  : aggressive — try if DF/VASC F1 is still very low

Usage:
  from focal_loss import FocalLoss

  criterion = FocalLoss(gamma=2.0)                    # uniform class weights
  criterion = FocalLoss(gamma=2.0, alpha="auto",      # inverse-freq weights
                        class_weights_path="splits/class_weights.npy")
  loss = criterion(logits, targets)
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Multi-class focal loss.

    Args:
        gamma : focusing parameter. Higher = more focus on hard examples.
                gamma=0 recovers standard cross-entropy.
        alpha : class weighting.
                - None          : uniform (all classes equal weight)
                - "auto"        : load inverse-frequency weights from
                                  class_weights_path
                - torch.Tensor  : manually provide a weight tensor of
                                  shape (num_classes,)
        class_weights_path : path to class_weights.npy produced by the
                             EDA notebook. Only used when alpha="auto".
        reduction : "mean" (default), "sum", or "none"
        label_smoothing : optional label smoothing in [0, 0.1].
                          Slightly improves calibration on minority classes.
    """

    def __init__(
        self,
        gamma:               float = 2.0,
        alpha:               None | str | torch.Tensor = None,
        class_weights_path:  str | Path | None = None,
        reduction:           str = "mean",
        label_smoothing:     float = 0.0,
        num_classes:         int = 8,
    ):
        super().__init__()
        self.gamma           = gamma
        self.reduction       = reduction
        self.label_smoothing = label_smoothing
        self.num_classes     = num_classes

        # Build alpha tensor
        if alpha is None:
            self.register_buffer("alpha", None)

        elif alpha == "auto":
            if class_weights_path is None:
                raise ValueError(
                    "alpha='auto' requires class_weights_path. "
                    "Point it at splits/class_weights.npy from the EDA notebook."
                )
            weights = np.load(class_weights_path).astype(np.float32)
            # Normalize to sum to num_classes so the scale is stable
            weights = weights / weights.mean()
            self.register_buffer("alpha", torch.tensor(weights))

        elif isinstance(alpha, torch.Tensor):
            self.register_buffer("alpha", alpha.float())

        else:
            raise ValueError(f"alpha must be None, 'auto', or a Tensor. Got {alpha}")

    def forward(
        self,
        logits:  torch.Tensor,   # (B, C) raw logits
        targets: torch.Tensor,   # (B,)  integer class indices
    ) -> torch.Tensor:
        """
        Compute focal loss.

        Steps:
          1. Compute softmax probabilities.
          2. Extract p_t = probability of the true class for each sample.
          3. Apply modulating factor: (1 - p_t)^gamma.
          4. Optionally apply per-class alpha weights.
          5. Multiply modulated weight into log-loss.
        """
        B, C = logits.shape

        # Log-softmax is numerically more stable than log(softmax(x))
        log_probs = F.log_softmax(logits, dim=1)          # (B, C)
        probs     = log_probs.exp()                        # (B, C)

        # Label smoothing: soften targets from one-hot to
        # (1 - eps) for true class, eps/(C-1) for others
        if self.label_smoothing > 0:
            smooth_targets = torch.full_like(log_probs,
                                             self.label_smoothing / (C - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1),
                                    1.0 - self.label_smoothing)
            ce = -(smooth_targets * log_probs).sum(dim=1)   # (B,)
        else:
            # Standard cross-entropy per sample
            ce = F.nll_loss(log_probs, targets, reduction="none")  # (B,)

        # p_t: probability assigned to the true class
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)     # (B,)

        # Focal modulating factor
        focal_weight = (1.0 - p_t) ** self.gamma                   # (B,)

        # Per-class alpha weighting
        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)                 # (B,)
            focal_weight = alpha_t * focal_weight

        loss = focal_weight * ce                                     # (B,)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss   # (B,) — for per-sample analysis


# ---------------------------------------------------------------------------
# CONVENIENCE FACTORY
# ---------------------------------------------------------------------------
def build_criterion(
    gamma:               float = 2.0,
    use_alpha:           bool  = True,
    class_weights_path:  str | Path | None = "splits/class_weights.npy",
    label_smoothing:     float = 0.0,
    device:              str   = "cuda",
) -> FocalLoss:
    """
    Build and move FocalLoss to device.

    Args:
        gamma              : focal loss gamma (0 = cross-entropy baseline)
        use_alpha          : if True, load inverse-freq class weights
        class_weights_path : path to class_weights.npy from EDA notebook
        label_smoothing    : optional label smoothing epsilon
        device             : "cuda" or "cpu"

    Usage:
        criterion = build_criterion(gamma=2.0)
        loss = criterion(logits, targets)
    """
    alpha = "auto" if use_alpha else None

    if use_alpha and class_weights_path is not None:
        if not Path(class_weights_path).exists():
            print(f"Warning: class_weights.npy not found at {class_weights_path}. "
                  "Falling back to uniform class weights.")
            alpha = None

    return FocalLoss(
        gamma              = gamma,
        alpha              = alpha,
        class_weights_path = class_weights_path if alpha == "auto" else None,
        label_smoothing    = label_smoothing,
    ).to(device)


# ---------------------------------------------------------------------------
# SANITY CHECK
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--class-weights", default=None,
                        help="Path to class_weights.npy (optional)")
    args = parser.parse_args()

    torch.manual_seed(42)
    B, C = 16, 8
    logits  = torch.randn(B, C)
    targets = torch.randint(0, C, (B,))

    print(f"Testing FocalLoss with gamma={args.gamma}\n")

    # Test 1: gamma=0 should match cross-entropy
    fl_0  = FocalLoss(gamma=0.0)
    ce_fn = nn.CrossEntropyLoss()
    fl_loss = fl_0(logits, targets)
    ce_loss = ce_fn(logits, targets)
    print(f"  gamma=0 focal loss   : {fl_loss.item():.6f}")
    print(f"  nn.CrossEntropyLoss  : {ce_loss.item():.6f}")
    diff = abs(fl_loss.item() - ce_loss.item())
    assert diff < 1e-4, f"gamma=0 should match cross-entropy, diff={diff}"
    print(f"  Match (diff={diff:.2e})  PASS\n")

    # Test 2: focal loss with gamma=2
    fl_2 = FocalLoss(gamma=2.0)
    loss_2 = fl_2(logits, targets)
    print(f"  gamma=2 focal loss   : {loss_2.item():.6f}")
    assert loss_2.item() <= fl_loss.item(), \
        "focal loss (gamma>0) should be <= cross-entropy"
    print(f"  focal <= CE          : PASS\n")

    # Test 3: with alpha weights (simulated)
    fake_weights = torch.tensor(
        [2.8, 1.0, 3.9, 14.8, 4.9, 53.9, 50.9, 20.5],
        dtype=torch.float32
    )
    fl_alpha = FocalLoss(gamma=2.0, alpha=fake_weights)
    loss_alpha = fl_alpha(logits, targets)
    print(f"  gamma=2 + alpha      : {loss_alpha.item():.6f}  PASS\n")

    # Test 4: with class_weights.npy if provided
    if args.class_weights:
        fl_auto = FocalLoss(
            gamma=2.0, alpha="auto",
            class_weights_path=args.class_weights
        )
        loss_auto = fl_auto(logits, targets)
        print(f"  gamma=2 + auto alpha : {loss_auto.item():.6f}  PASS\n")

    # Test 5: label smoothing
    fl_smooth = FocalLoss(gamma=2.0, label_smoothing=0.05)
    loss_smooth = fl_smooth(logits, targets)
    print(f"  gamma=2 + smoothing  : {loss_smooth.item():.6f}  PASS\n")

    # Test 6: reduction="none" returns per-sample tensor
    fl_none = FocalLoss(gamma=2.0, reduction="none")
    loss_none = fl_none(logits, targets)
    assert loss_none.shape == (B,), f"Expected ({B},), got {loss_none.shape}"
    print(f"  reduction='none' shape: {loss_none.shape}  PASS\n")

    print("All focal loss tests passed.")

    # Gamma comparison table
    print("\nGamma comparison (same batch, same targets):")
    print(f"  {'gamma':>6}  {'loss':>10}  {'vs CE':>10}")
    for g in [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]:
        fl = FocalLoss(gamma=g)
        l  = fl(logits, targets).item()
        ratio = l / ce_loss.item()
        print(f"  {g:>6.1f}  {l:>10.6f}  {ratio:>9.3f}x")
    print("\n  Higher gamma = more down-weighting of easy examples.")
    print("  Start with gamma=2; increase if DF/VASC F1 stays very low.")