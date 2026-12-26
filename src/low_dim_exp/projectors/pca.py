"""PCA fitted once on all training patches; keeping the first k components gives any dimension."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA as SklearnPCA


@dataclass(frozen=True)
class PCA:
    mean: torch.Tensor          # (d,)
    components: torch.Tensor    # (d, d), one component per column, largest variance first
    variances: torch.Tensor     # (d,), variance along each component
    n_patches: int              # how many patches it was fitted on

    def transform(self, x: torch.Tensor, k: int) -> torch.Tensor:
        """Project patches (n, d) onto the first k components, giving (n, k) in the dtype of x."""
        d = self.components.shape[1] # number of components 
        if not 1 <= k <= d:
            raise ValueError(f"k must be between 1 and {d}, got {k}")
        # subtract the mean, keep the first k components and project the patches
        return (x - self.mean.to(x)) @ self.components[:, :k].to(x)

    def explained_variance(self) -> torch.Tensor:
        """Share of the total variance kept by the first 1, 2, ..., d components."""
        return self.variances.cumsum(0) / self.variances.sum()

    def dims_for(self, share: float) -> int:
        """Smallest number of components that keeps at least this share of the variance."""
        return int((self.explained_variance() < share).sum()) + 1

    def participation_ratio(self) -> float:
        """Global effective dimension.

        d if every component has the same variance, 1 if one component has all of it.
        """
        variances = self.variances.double()
        return float(variances.sum() ** 2 / variances.square().sum())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"mean": self.mean, "components": self.components,
                    "variances": self.variances, "n_patches": self.n_patches}, path)

    @classmethod
    # load the saved info and construct PCA object
    # fit PCA once, save it and then reuse later 
    def load(cls, path: Path) -> PCA:
        return cls(**torch.load(path, map_location="cpu", weights_only=True))


def fit_pca(x: np.ndarray) -> PCA:
    """Fit scikit-learn's PCA on all patches x, shape (n_patches, d), keeping every component."""
    # covariance_eigh is exact and suits many rows with few columns
    fitted = SklearnPCA(svd_solver="covariance_eigh").fit(x)
    return PCA(
        mean=torch.from_numpy(fitted.mean_),
        components=torch.from_numpy(fitted.components_.T.copy()),       
        variances=torch.from_numpy(fitted.explained_variance_),
        n_patches=len(x),
    )
