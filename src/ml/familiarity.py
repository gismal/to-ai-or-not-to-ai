"""
How familiar does an image look to the model?
How familiar does an image look to the model?
Before deciding, the model turns every image into 576 pooled features. Images like the training data land in a compact region of that space:
very different images land far away.
The region is summarized by one centre per class and a shared spread and an image's
distance from the nearest centre (a Mahalanobis distance) says how unfamiliar it is.
When enforced (FAMILIARITY_ENFORCE=true), an unfamiliar image loses its definite verdict.
By default it runs in shadow mode, means every image is measured and counted in the metrics, but no verdict changes.
Why: docs/ENGINEERING-DOCS.md#a-familiarity-check-that-ships-switched-off

The statistics come from scripts/training/familiarity.py and live in models/familiarity.npz.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

FAMILIARITY_PATH = Path("models/familiarity.npz")


def mahalanobis(
    features: np.ndarray, means: np.ndarray, precision: np.ndarray
) -> np.ndarray:
    """
    Distance from each row of 'features' (n, d) to the nearest of 'means' (k,d)
    I used Mahalanobis because it first learns how much each number usually varies and which ones move together, then it
    measures distance relative to that. It catches unusual combinations. See more detail in ENGINEERING-DECISIONS.md
    """
    diffs = features[:, None, :] - means[None, :, :]  # (n, k, d)
    #  for each of the n images, for each of the k classes, compute the squared Mahalanobis distance
    squared = np.einsum("nkd,de,nke->nk", diffs, precision, diffs)
    # rounding can make a tiny distance slightly negative; clamp it so sqrt never gives NaN
    distances = np.sqrt(np.maximum(squared, 0.0))  # (n, k)
    # an image only has to look like one class to count as familiar: keep the nearest centre
    return distances.min(axis=1)


@dataclass(frozen=True)
class FamiliarityCheck:
    """
    Class centres, shared precision and the cut-off, fitted once on training and validation images
    """

    means: np.ndarray  # (classes, features)
    precision: np.ndarray  # (features, features): the inverse of the shared covariance
    threshold: float  # threshold is the 95th percentile of the validation distances, so 5% of familiar images are above it and 95% below

    @classmethod
    def load(cls, path: Path = FAMILIARITY_PATH) -> "FamiliarityCheck | None":
        """
        The check from disk or None if the file is missing or broken. The check is optional, so the API starts without
        it instead of crashing.
        """
        try:
            with np.load(path) as data:
                check = cls(data["means"], data["precision"], float(data["threshold"]))

        except (OSError, KeyError, ValueError):
            return None
        if check.means.shape[1] != check.precision.shape[0]:
            return None
        return check

    def distance(self, features: np.ndarray) -> np.ndarray:
        """Distance to the nearest class centre for one image or a batch"""
        return mahalanobis(np.atleast_2d(features), self.means, self.precision)

    def is_unfamiliar(self, features: np.ndarray) -> bool:
        """For one image's features."""
        return bool(self.distance(features)[0] > self.threshold)
