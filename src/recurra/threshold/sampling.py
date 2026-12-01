"""Pairwise-distance sampling for threshold estimation.

Design note (DD-32) -- sample pairs from the region the recurrence rate is
actually defined over.

The recurrence rate is the fraction of recurrent pairs *within the region
considered*, which excludes the Theiler band when one is used. Estimating a
threshold from pairs drawn uniformly over all (i, j) -- including the
near-diagonal pairs that will later be discarded -- biases the threshold
downwards, because near-diagonal pairs are systematically closer than
average. So the sampler honours the Theiler window, and refuses to pretend
it is sampling something it is not.

The old draft also concatenated subjects before sampling, which mixes
within-subject and between-subject distances and inflates the threshold.
Cross-record pairs are excluded here by construction: each record is
sampled separately and the samples are pooled.

Design note (DD-122) -- a sample no larger than the population is the
population.

When there are no more admissible pairs than ``n_samples``, drawing that many
pairs *with replacement* repeats some and misses about a third of them, so a
12-point meta-recurrence plot asked for a rate of 0.20 got anything from 0.13
to 0.35 depending on the seed. Every admissible pair is then taken exactly
once instead, in a fixed order and without touching the random generator: the
quantile becomes the exact one.
"""
from __future__ import annotations

import numpy as np

from ..config import SeedLike, resolve_rng
from ..core.points import as_points
from ..exceptions import ParameterError


def sample_pair_indices(n: int, *, n_samples: int = 200_000, theiler: int = 0,
                        rng: SeedLike = None,
                        max_attempts: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """The pairs ``(i, j)`` of ``n`` points the threshold estimate looks at.

    Pairs with ``|i - j| < theiler`` are rejected and redrawn, so the sample
    matches the region over which the recurrence rate is defined [DD-32,
    DD-115]; with ``theiler=0`` nothing is rejected, self-pairs included,
    exactly as the matrix keeps its line of identity. When there are no more
    admissible pairs than ``n_samples``, every one is taken once instead, and
    ``rng`` is not used [DD-122].

    Separate from the distances so that another engine can compute them on
    the same pairs, drawn by the same generator in the same order [DD-125].
    """
    rng = resolve_rng(rng)
    theiler = int(theiler)
    empty = np.array([], dtype=np.int64)
    if n < 2:
        return empty, empty

    # Ordered pairs (i, j) with |i - j| >= theiler. Ordered, because i and j
    # are drawn independently below.
    t = min(theiler - 1, n - 1)
    excluded = (n + 2 * sum(n - k for k in range(1, t + 1))) if theiler > 0 else 0
    n_valid = n * n - excluded
    if n_valid <= 0:
        raise ParameterError(
            f"theiler={theiler} excludes every pair of a {n}-point trajectory"
        )
    if n_valid <= n_samples:
        # Small enough to take every admissible pair once [DD-122].
        return admissible_pairs(n, theiler)
    k = int(n_samples)

    chunks_i, chunks_j = [], []
    got = 0
    for _ in range(max_attempts):
        need = k - got
        if need <= 0:
            break
        draw = int(need * 1.6) + 32
        i = rng.integers(0, n, size=draw)
        j = rng.integers(0, n, size=draw)
        ok = np.abs(i.astype(np.int64) - j.astype(np.int64)) >= theiler
        i, j = i[ok][:need], j[ok][:need]
        if i.size:
            chunks_i.append(i.astype(np.int64))
            chunks_j.append(j.astype(np.int64))
            got += i.size
    if not chunks_i:
        return empty, empty
    return np.concatenate(chunks_i), np.concatenate(chunks_j)


def sample_pair_distances(X: np.ndarray, *, n_samples: int = 200_000,
                          theiler: int = 0, rng: SeedLike = None,
                          metric: str = "euclidean",
                          max_attempts: int = 8) -> np.ndarray:
    """Distances between random pairs of rows of X, excluding the Theiler band.

    The full N x N matrix is never formed. The pairs are those of
    :func:`sample_pair_indices`: drawn at random, or every admissible pair
    once when there are no more than ``n_samples`` [DD-32, DD-122].
    """
    from ..recurrence.distance import pairwise_rows

    X = as_points(X, name="sample_pair_distances", warn=False)    # [DD-123]
    i, j = sample_pair_indices(X.shape[0], n_samples=n_samples, theiler=theiler,
                               rng=rng, max_attempts=max_attempts)
    if not i.size:
        return np.array([], dtype=float)
    return pairwise_rows(X, i, j, metric=metric)


def sample_cross_indices(n1: int, n2: int, *, n_samples: int = 200_000,
                         rng: SeedLike = None) -> tuple[np.ndarray, np.ndarray]:
    """The pairs ``(i, j)``, one index in each trajectory, that a cross
    threshold measures.

    Split from :func:`sample_cross_distances` with the same use of ``rng``, so
    that another engine can measure exactly the same pairs [DD-129]. When the
    two trajectories have no more pairs than ``n_samples``, every pair is
    taken once, in row-major order [DD-122].
    """
    rng = resolve_rng(rng)
    if n1 < 1 or n2 < 1:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    if n1 * n2 <= n_samples:
        i, j = np.divmod(np.arange(n1 * n2, dtype=np.int64), n2)
        return i, j
    k = int(n_samples)
    i = rng.integers(0, n1, size=k)
    j = rng.integers(0, n2, size=k)
    return i, j


def sample_cross_distances(X1: np.ndarray, X2: np.ndarray, *,
                           n_samples: int = 200_000, rng: SeedLike = None,
                           metric: str = "euclidean") -> np.ndarray:
    """Distances between random pairs drawn one from each trajectory.

    No Theiler exclusion: in a cross recurrence plot the two trajectories are
    different systems, so index proximity carries no auto-correlation
    artefact to remove.
    """
    from ..recurrence.distance import pairwise_cross_rows

    X1 = as_points(X1, name="sample_cross_distances", warn=False)  # [DD-123]
    X2 = as_points(X2, name="sample_cross_distances", warn=False)
    if X1.shape[1] != X2.shape[1]:
        raise ParameterError(
            f"cross sampling needs equal dimensionality, got {X1.shape[1]} and "
            f"{X2.shape[1]}. Both trajectories must live in the same space."
        )
    i, j = sample_cross_indices(X1.shape[0], X2.shape[0], n_samples=n_samples, rng=rng)
    if not i.size:
        return np.array([], dtype=float)
    return pairwise_cross_rows(X1, X2, i, j, metric=metric)


def admissible_pairs(n: int, theiler: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Every ordered pair ``(i, j)`` of ``n`` points with ``|i - j| >= theiler``.

    Row-major order, so the result is the same on every call. With
    ``theiler=0`` the self-pairs are included, as the matrix keeps them
    [DD-115]. Used when the admissible pairs are few enough to take them all
    instead of sampling [DD-122].
    """
    i, j = np.divmod(np.arange(n * n, dtype=np.int64), n)
    keep = np.abs(i - j) >= int(theiler)
    return i[keep], j[keep]


def subsample_points(n: int, max_points: int, rng: SeedLike = None) -> np.ndarray:
    """Sorted random subset of point indices, preserving temporal order."""
    rng = resolve_rng(rng)
    if n <= max_points:
        return np.arange(n)
    return np.sort(rng.choice(n, size=max_points, replace=False))
