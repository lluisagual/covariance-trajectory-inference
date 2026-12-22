"""Inference for finite-lag geometric profiles of rolling covariances.

The asymptotic studentizer is for iid returns, finite fourth moments, fixed
dimension/lags, m -> infinity, w -> infinity and m/w -> 0. A constant
covariance alone does not establish iid returns or exchangeability.

Exact Monte Carlo calibration applies to the unshrunk affine-invariant
Gaussian null. Return-time permutation applies to an exchangeable row law
and recomputes the complete chosen pipeline. Both use the +1 rank rule.
No eigenvalue clipping or diagonal jitter is used.
"""
from __future__ import annotations
import numpy as np
from scipy.special import ndtr


def lag_constants(lags):
    lags = np.asarray(lags, dtype=int)
    if len(lags) < 2 or np.any(lags < 1) or len(np.unique(lags)) != len(lags):
        raise ValueError("At least two distinct positive integer lags required")
    x = np.log(lags.astype(float)); x -= x.mean()
    c = x / (x @ x)
    d = np.arange(1, int(lags.max()))
    a = np.sum(c[:, None] * np.maximum(1-d[None, :]/lags[:, None], 0), axis=0)
    return c, a, float(a @ a)


def symvec(a):
    n = a.shape[-1]
    ii, jj = np.tril_indices(n, -1)
    return np.concatenate([np.diagonal(a, axis1=-2, axis2=-1),
                           np.sqrt(2)*a[..., ii, jj]], axis=-1)


def ai_profile(covariances, lags):
    """Batch path input (..., number_of_states, n, n)."""
    C = np.asarray(covariances, float)
    L = np.linalg.cholesky(C)
    inv = np.linalg.solve(L, np.broadcast_to(np.eye(C.shape[-1]), L.shape))
    out = []
    for ell in lags:
        W = inv[..., :-ell, :, :]
        R = W @ C[..., ell:, :, :] @ np.swapaxes(W, -1, -2)
        ev = np.linalg.eigvalsh((R + np.swapaxes(R, -1, -2))/2)
        if np.any(ev <= 0):
            raise FloatingPointError("Nonpositive AI eigenvalue; no clipping")
        out.append(np.mean(np.sum(np.log(ev)**2, axis=-1), axis=-1))
    return np.stack(out, axis=-1)


def le_profile(covariances, lags):
    C = np.asarray(covariances, float)
    ev, V = np.linalg.eigh((C + np.swapaxes(C, -1, -2))/2)
    if np.any(ev <= 0):
        raise FloatingPointError("Nonpositive LE eigenvalue; no clipping")
    logC = (V*np.log(ev)[..., None, :]) @ np.swapaxes(V, -1, -2)
    return np.stack([
        np.mean(np.sum((logC[..., ell:, :, :]-logC[..., :-ell, :, :])**2,
                       axis=(-2, -1)), axis=-1) for ell in lags
    ], axis=-1)


def profile_slope(profile, lags, threshold=0.0):
    c, _, _ = lag_constants(lags)
    profile = np.asarray(profile)
    good = np.isfinite(profile).all(axis=-1) & (profile > threshold).all(axis=-1)
    alpha = np.full(good.shape, np.nan)
    alpha[good] = np.log(profile[good]) @ c
    return alpha


def tangent_studentizer(covariances, lags):
    """Observable AI tangent increments at the first estimated covariance.

    The omitted common w/2 factor cancels from the effective-dimension ratio.
    """
    C = np.asarray(covariances, float)
    m = C.shape[-3]-1
    _, _, A = lag_constants(lags)
    L = np.linalg.cholesky(C[..., 0, :, :])
    inv = np.linalg.solve(L, np.broadcast_to(np.eye(C.shape[-1]), L.shape))
    d = C[..., 1:, :, :] - C[..., :-1, :, :]
    d = inv[..., None, :, :] @ d @ np.swapaxes(inv[..., None, :, :], -1, -2)
    v = symvec(d)
    v -= v.mean(axis=-2, keepdims=True)
    K = np.swapaxes(v, -1, -2) @ v / m
    tau = np.trace(K, axis1=-2, axis2=-1)
    trace_square = np.sum(K*K, axis=(-2, -1))
    effective_dimension = np.divide(tau*tau, trace_square,
                                   out=np.full_like(tau, np.nan),
                                   where=trace_square > 0)
    return np.sqrt(4*A/effective_dimension), effective_dimension


def infer_ai(covariances, lags=(1, 2, 5, 10, 20)):
    C = np.asarray(covariances)
    m, n = C.shape[-3]-1, C.shape[-1]
    profile = ai_profile(C, lags)
    alpha = profile_slope(profile, lags)
    sigma, effective_dimension = tangent_studentizer(C, lags)
    _, _, A = lag_constants(lags)
    sigma_gaussian = np.sqrt(4*A/(n*(n+1)/2))
    z_student = np.sqrt(m)*(alpha-1)/sigma
    z_gaussian = np.sqrt(m)*(alpha-1)/sigma_gaussian
    return dict(alpha=alpha, profile=profile, sigma=sigma,
                effective_dimension=effective_dimension,
                z_student=z_student, z_gaussian=z_gaussian,
                p_asymptotic_two_sided=2*ndtr(-np.abs(z_student)))


def rolling_paths(returns, w, estimator="sample", correlation=False):
    """Exact prefix-moment centered ML/LW estimator, with a batch dimension.

    Input B x T x n or T x n. Returns all complete windows.
    Central fourth powers are reconstructed algebraically from raw moments.
    """
    X = np.asarray(returns, float)
    squeeze = X.ndim == 2
    if squeeze: X = X[None, ...]
    if X.ndim != 3 or X.shape[1] < w or not np.isfinite(X).all():
        raise ValueError("Finite return array with T>=w required")
    n = X.shape[-1]
    def window_mean(V):
        cs = np.concatenate([np.zeros((V.shape[0], 1)+V.shape[2:]),
                             np.cumsum(V, axis=1)], axis=1)
        return (cs[:, w:] - cs[:, :-w])/w
    mean = window_mean(X)
    raw = window_mean(X[..., :, None]*X[..., None, :])
    S = raw - mean[..., :, None]*mean[..., None, :]
    S = (S + np.swapaxes(S, -1, -2))/2
    shrink = np.zeros(S.shape[:-2])
    if estimator == "lw":
        q = np.sum(X*X, axis=-1)
        fourth = window_mean(q*q)
        qx = window_mean(q[..., None]*X)
        mean2 = np.sum(mean*mean, axis=-1)
        central4 = (fourth - 4*np.sum(mean*qx, axis=-1)
                    + 4*np.einsum("...i,...ij,...j->...", mean, raw, mean)
                    + 2*mean2*np.trace(raw, axis1=-2, axis2=-1) - 3*mean2**2)
        frob2 = np.sum(S*S, axis=(-2, -1))
        mu = np.trace(S, axis1=-2, axis2=-1)/n
        beta = np.maximum((central4-frob2)/w, 0)
        delta = np.maximum(frob2-n*mu*mu, 0)
        shrink = np.divide(np.minimum(beta, delta), delta,
                           out=np.zeros_like(delta), where=delta > 0)
        S = (1-shrink[..., None, None])*S
        S += (shrink*mu)[..., None, None]*np.eye(n)
    elif estimator != "sample":
        raise ValueError("Estimator must be sample or lw")
    if correlation:
        sd = np.sqrt(np.diagonal(S, axis1=-2, axis2=-1))
        S = S/sd[..., :, None]/sd[..., None, :]
        S[..., np.arange(n), np.arange(n)] = 1
    return (S[0], shrink[0]) if squeeze else (S, shrink)


def selected_score(paths, lag_sets, metric="le", threshold=1e-24):
    """Predefined max of scaled absolute slope deviations across lag choices.

    An unresolved candidate has score -infinity. If all are unresolved the
    overall score is -infinity. This deterministic convention is recomputed
    inside every resample; it never creates a numerical slope for a flat path.
    """
    union = sorted(set(int(x) for lags in lag_sets for x in lags))
    P = (le_profile if metric == "le" else ai_profile)(paths, union)
    slopes = []
    scores = []
    for lags in lag_sets:
        cols = [union.index(int(ell)) for ell in lags]
        alpha = profile_slope(P[..., cols], lags, threshold)
        _, _, A = lag_constants(lags)
        score = np.where(np.isfinite(alpha), np.abs(alpha-1)/np.sqrt(A), -np.inf)
        slopes.append(alpha); scores.append(score)
    scores = np.stack(scores, axis=-1)
    return np.max(scores, axis=-1), np.stack(slopes, axis=-1), scores


def rank_pvalue(observed, references):
    references = np.asarray(references)
    return (1 + np.sum(references >= np.asarray(observed)[..., None], axis=-1)) / (
        references.shape[-1]+1)


def permutation_test(returns, w=126, lag_sets=((1, 2, 5, 10, 20),),
                     estimator="lw", correlation=True, metric="le",
                     resamples=199, seed=0, batch_size=25):
    """Exact/conservative finite-random-permutation p-value under iid rows.

    Validity also holds for a more general exchangeable row law. It does not
    follow from covariance constancy alone or from generic serial dependence.
    """
    X = np.asarray(returns, float)
    rng = np.random.default_rng(seed)
    C, _ = rolling_paths(X, w, estimator, correlation)
    obs, alpha, candidate = selected_score(C, lag_sets, metric)
    refs = []
    for start in range(0, resamples, batch_size):
        k = min(batch_size, resamples-start)
        permutations = np.stack([rng.permutation(len(X)) for _ in range(k)])
        R, _ = rolling_paths(X[permutations], w, estimator, correlation)
        value, _, _ = selected_score(R, lag_sets, metric)
        refs.extend(value.tolist())
    return dict(pvalue=float(rank_pvalue(obs, refs)),
                score=float(obs), candidate_slopes=alpha.tolist(),
                candidate_scores=candidate.tolist(),
                resamples=resamples, unresolved=bool(not np.isfinite(obs)),
                null="exchangeable return rows",
                references=np.asarray(refs))
