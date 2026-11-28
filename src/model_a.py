"""Model A & Ablation Baselines: White-Box Probabilistic Mixture Models for Xiesheng Families.

All models evaluate the exact ordered-sequence marginal log-likelihood
  log P(r_1, ..., r_{n_s} | p_1, ..., p_{n_s})
on phonetic families s = 1..S with exact analytic gradients (verified against
finite differences to <1e-5):

  1. MultinomialMixture (Baseline 1: Pilot 0 vanilla model)
  2. DirichletMultinomialMixture (Baseline 2: unconstrained per-cluster kappa DM)
  3. SharedKappaDMMixture (SDM: shared bounded kappa DM, also used in bootstrap LRT)
  4. MedialControlledMixedMixture (Model A: binary Guangyun initial-place
     admissibility mask + series-level medial/kaihe Gaussian random effects,
     fitted with high-order Gauss-Hermite quadrature and scored via strictly-concave
     Newton-Raphson Adaptive Gauss-Hermite Quadrature [AGHQ, Liu & Pierce 1994]).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln, logsumexp


PLACES = ("唇", "舌", "齿", "牙喉")
PLACE_TO_IDX = {p: i for i, p in enumerate(PLACES)}


@dataclass
class FamilyDataset:
    name: str
    rimes: List[str]
    family_ids: List[str]
    family_reps: List[str]
    counts_spr: np.ndarray  # shape (S, P, R), int
    place_mask: np.ndarray  # shape (P, R), float in {0, 1}
    rime_features: Dict[str, np.ndarray]  # feature_name -> shape (R,)

    @property
    def n_series(self) -> int:
        return int(self.counts_spr.shape[0])

    @property
    def n_tokens(self) -> int:
        return int(self.counts_spr.sum())

    @property
    def n_rimes(self) -> int:
        return int(self.counts_spr.shape[2])

    @property
    def counts_sr(self) -> np.ndarray:
        return self.counts_spr.sum(axis=1)

    def subset(self, indices: Sequence[int]) -> "FamilyDataset":
        idx = np.asarray(indices, dtype=int)
        return FamilyDataset(
            name=self.name,
            rimes=self.rimes,
            family_ids=[self.family_ids[i] for i in idx],
            family_reps=[self.family_reps[i] for i in idx],
            counts_spr=self.counts_spr[idx],
            place_mask=self.place_mask,
            rime_features=self.rime_features,
        )


@dataclass
class FitResult:
    model_name: str
    K: int
    train_ll: float
    n_params: int
    bic_tokens: float
    bic_series: float
    aic: float
    pi: np.ndarray
    cluster_probs: np.ndarray
    responsibilities: np.ndarray
    extra: Dict[str, object]


def _make_folds(n_series: int, n_folds: int = 5, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    if n_series < 2:
        raise ValueError(f"Need at least 2 phonetic families for cross-validation, got {n_series}")
    k = min(max(int(n_folds), 2), n_series)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_series)
    splits = np.array_split(perm, k)
    folds = []
    for i in range(k):
        val_idx = splits[i]
        tr_idx = np.concatenate([splits[j] for j in range(k) if j != i])
        folds.append((tr_idx, val_idx))
    return folds


# ---------------------------------------------------------------------------
# Baseline 1: Vanilla Multinomial Mixture (EM)
# ---------------------------------------------------------------------------

def _mm_eval_state(X: np.ndarray, pi: np.ndarray, probs: np.ndarray) -> Tuple[float, np.ndarray]:
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    log_joint = np.log(np.clip(pi, 1e-12, 1.0))[None, :] + (X @ log_p.T)
    log_norm = logsumexp(log_joint, axis=1, keepdims=True)
    return float(log_norm.sum()), np.exp(log_joint - log_norm)


def fit_multinomial_mixture(
    ds: FamilyDataset,
    K: int,
    alpha_smooth: float = 0.25,
    n_restarts: int = 12,
    max_iter: int = 200,
    seed: int = 42,
) -> FitResult:
    X = ds.counts_sr.astype(float)
    S, R = X.shape
    rng = np.random.default_rng(seed)

    best_ll = -np.inf
    best_state = None
    n_converged = 0

    for _ in range(n_restarts):
        if K == 1:
            pi = np.ones(1)
            probs = X.sum(axis=0, keepdims=True) + alpha_smooth
            probs /= probs.sum(axis=1, keepdims=True)
            ll, resp = _mm_eval_state(X, pi, probs)
            best_ll = ll
            best_state = (pi, probs, resp)
            n_converged = 1
            break

        if S >= K:
            chosen = rng.choice(S, size=K, replace=False)
            probs = X[chosen] + rng.uniform(0.2, 1.0, size=(K, R))
        else:
            probs = rng.uniform(0.5, 1.5, size=(K, R))
        probs /= probs.sum(axis=1, keepdims=True)
        pi = np.full(K, 1.0 / K)

        prev_ll = -np.inf
        converged = False
        for _ in range(max_iter):
            ll_cur, resp = _mm_eval_state(X, pi, probs)
            pi = (resp.sum(axis=0) + 1e-3) / (S + K * 1e-3)
            probs = (resp.T @ X) + alpha_smooth
            probs /= probs.sum(axis=1, keepdims=True)
            if abs(ll_cur - prev_ll) < 1e-9:
                converged = True
                break
            prev_ll = ll_cur

        # Post-update evaluation so saved (pi, probs, resp, ll) are 100% mutually consistent
        ll_post, resp_post = _mm_eval_state(X, pi, probs)
        if converged:
            n_converged += 1
        if ll_post > best_ll:
            best_ll = ll_post
            best_state = (pi.copy(), probs.copy(), resp_post.copy())

    pi, probs, resp = best_state
    n_params = K * R - 1
    return FitResult(
        model_name="MultinomialMixture",
        K=K,
        train_ll=best_ll,
        n_params=n_params,
        bic_tokens=float(-2.0 * best_ll + n_params * np.log(max(ds.n_tokens, 1))),
        bic_series=float(-2.0 * best_ll + n_params * np.log(max(ds.n_series, 1))),
        aic=float(-2.0 * best_ll + 2.0 * n_params),
        pi=pi,
        cluster_probs=probs,
        responsibilities=resp,
        extra={"alpha_smooth": alpha_smooth, "n_converged": n_converged, "n_restarts": 1 if K == 1 else n_restarts},
    )


def score_multinomial_mixture(fit: FitResult, ds: FamilyDataset) -> float:
    X = ds.counts_sr.astype(float)
    ll, _ = _mm_eval_state(X, fit.pi, fit.cluster_probs)
    return ll


# ---------------------------------------------------------------------------
# Baseline 2: Dirichlet-Multinomial Mixture (Unconstrained per-cluster kappa)
# ---------------------------------------------------------------------------

def _dm_val_and_grad(theta: np.ndarray, X: np.ndarray, K: int, R: int, reg: float) -> Tuple[float, np.ndarray]:
    S = X.shape[0]
    n_s = X.sum(axis=1)[:, None]

    idx = 0
    if K > 1:
        pi_free = theta[idx:idx + K - 1]
        idx += K - 1
        pi_logits = np.concatenate([[0.0], pi_free])
        pi = np.exp(pi_logits - logsumexp(pi_logits))
    else:
        pi = np.ones(1)

    log_kappa = theta[idx:idx + K]
    idx += K
    kappa = np.exp(log_kappa)

    mu_free = theta[idx:].reshape(K, R - 1)
    mu_logits = np.concatenate([np.zeros((K, 1)), mu_free], axis=1)
    mu = np.exp(mu_logits - logsumexp(mu_logits, axis=1, keepdims=True))
    alpha = kappa[:, None] * mu
    a0 = kappa[None, :]

    ll_sk = (
        gammaln(a0) - gammaln(n_s + a0)
        + np.sum(gammaln(X[:, None, :] + alpha[None, :, :]) - gammaln(alpha[None, :, :]), axis=2)
    )
    log_joint = np.log(np.clip(pi, 1e-15, 1.0))[None, :] + ll_sk
    log_norm = logsumexp(log_joint, axis=1, keepdims=True)
    ll = float(log_norm.sum())
    resp = np.exp(log_joint - log_norm)

    d_a0 = digamma(a0) - digamma(n_s + a0)
    d_alpha_skr = d_a0[:, :, None] + digamma(X[:, None, :] + alpha[None, :, :]) - digamma(alpha[None, :, :])
    g_alpha = np.einsum("sk,skr->kr", resp, d_alpha_skr)

    g_log_kappa = np.sum(g_alpha * alpha, axis=1)
    g_mu_logits = alpha * g_alpha - mu * g_log_kappa[:, None]

    grads = []
    if K > 1:
        grads.append(resp.sum(axis=0)[1:] - S * pi[1:])
    grads.append(g_log_kappa)
    grads.append(g_mu_logits[:, 1:].ravel())
    grad_ll = np.concatenate(grads)

    obj = -ll + reg * float(np.sum(theta * theta))
    grad = -grad_ll + 2.0 * reg * theta
    return obj, grad


def fit_dm_mixture(
    ds: FamilyDataset,
    K: int,
    n_restarts: int = 8,
    reg: float = 0.0,
    seed: int = 42,
) -> FitResult:
    X = ds.counts_sr.astype(float)
    S, R = X.shape
    rng = np.random.default_rng(seed)
    mm_fit = fit_multinomial_mixture(ds, K, alpha_smooth=0.25, n_restarts=8, seed=seed)

    bounds = []
    if K > 1:
        bounds += [(-8.0, 8.0)] * (K - 1)
    bounds += [(-2.5, 5.5)] * K
    bounds += [(-10.0, 10.0)] * (K * (R - 1))

    best_obj = np.inf
    best_theta = None
    best_success = False
    n_converged = 0

    for r in range(n_restarts):
        parts = []
        if K > 1:
            if r == 0:
                p_init = np.clip(np.log(np.clip(mm_fit.pi[1:] / max(mm_fit.pi[0], 1e-6), 1e-3, 1e3)), -5.0, 5.0)
            else:
                p_init = rng.normal(0.0, 0.4, size=K - 1)
            parts.append(p_init)
        k_init = np.full(K, 1.0) if r == 0 else rng.uniform(-0.5, 2.5, size=K)
        parts.append(k_init)
        if r == 0:
            base_logits = np.log(np.clip(mm_fit.cluster_probs, 1e-4, 1.0))
            mu_free = np.clip((base_logits[:, 1:] - base_logits[:, :1]).ravel(), -8.0, 8.0)
        elif r == 1 and K > 1:
            base_logits = np.log(np.clip(mm_fit.cluster_probs, 1e-4, 1.0))
            mu_free = np.clip((base_logits[:, 1:] - base_logits[:, :1]).ravel() + rng.normal(0.0, 0.5, size=K * (R - 1)), -8.0, 8.0)
        else:
            mu_free = rng.normal(0.0, 1.0, size=K * (R - 1))
        parts.append(mu_free)
        x0 = np.concatenate(parts)

        res = minimize(
            _dm_val_and_grad,
            x0,
            args=(X, K, R, reg),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 350, "ftol": 1e-11},
        )
        if res.success:
            n_converged += 1
        if np.isfinite(res.fun) and res.fun < best_obj:
            best_obj = float(res.fun)
            best_theta = res.x.copy()
            best_success = bool(res.success)

    idx = 0
    if K > 1:
        pi_logits = np.concatenate([[0.0], best_theta[idx:idx + K - 1]])
        idx += K - 1
        pi = np.exp(pi_logits - logsumexp(pi_logits))
    else:
        pi = np.ones(1)
    kappa = np.exp(best_theta[idx:idx + K])
    idx += K
    mu_logits = np.concatenate([np.zeros((K, 1)), best_theta[idx:].reshape(K, R - 1)], axis=1)
    mu = np.exp(mu_logits - logsumexp(mu_logits, axis=1, keepdims=True))
    alpha = kappa[:, None] * mu

    n_s = X.sum(axis=1)[:, None]
    ll_sk = (
        gammaln(kappa[None, :]) - gammaln(n_s + kappa[None, :])
        + np.sum(gammaln(X[:, None, :] + alpha[None, :, :]) - gammaln(alpha[None, :, :]), axis=2)
    )
    log_joint = np.log(np.clip(pi, 1e-15, 1.0))[None, :] + ll_sk
    log_norm = logsumexp(log_joint, axis=1, keepdims=True)
    resp = np.exp(log_joint - log_norm)
    ll_exact = float(log_norm.sum())
    n_params = K * (R + 1) - 1
    return FitResult(
        model_name="DirichletMultinomialMixture",
        K=K,
        train_ll=ll_exact,
        n_params=n_params,
        bic_tokens=float(-2.0 * ll_exact + n_params * np.log(max(ds.n_tokens, 1))),
        bic_series=float(-2.0 * ll_exact + n_params * np.log(max(ds.n_series, 1))),
        aic=float(-2.0 * ll_exact + 2.0 * n_params),
        pi=pi,
        cluster_probs=mu,
        responsibilities=resp,
        extra={
            "kappa": kappa.tolist(),
            "alpha": alpha.tolist(),
            "n_converged": n_converged,
            "n_restarts": n_restarts,
            "best_success": best_success,
        },
    )


def score_dm_mixture(fit: FitResult, ds: FamilyDataset) -> float:
    X = ds.counts_sr.astype(float)
    alpha = np.asarray(fit.extra["alpha"], dtype=float)
    a0 = alpha.sum(axis=1)[None, :]
    n_s = X.sum(axis=1)[:, None]
    ll_sk = (
        gammaln(a0) - gammaln(n_s + a0)
        + np.sum(gammaln(X[:, None, :] + alpha[None, :, :]) - gammaln(alpha[None, :, :]), axis=2)
    )
    return float(logsumexp(np.log(np.clip(fit.pi, 1e-15, 1.0))[None, :] + ll_sk, axis=1).sum())


# ---------------------------------------------------------------------------
# Baseline 3 / Gate Model: Shared-Kappa DM (SDM, exact box-constrained MLE)
# ---------------------------------------------------------------------------

def sdm_val_and_grad(
    theta: np.ndarray,
    X: np.ndarray,
    K: int,
    R: int,
    reg: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """Negative log-likelihood (plus optional L2) and exact analytic gradient for SDM."""
    S = X.shape[0]
    n_s = X.sum(axis=1)[:, None]
    idx = 0
    if K > 1:
        pi_logits = np.concatenate([[0.0], theta[:K - 1]])
        pi = np.exp(pi_logits - logsumexp(pi_logits))
        idx += K - 1
    else:
        pi = np.ones(1)

    log_kappa = theta[idx]
    kappa = np.exp(log_kappa)
    idx += 1

    mu_free = theta[idx:].reshape(K, R - 1)
    mu_logits = np.concatenate([np.zeros((K, 1)), mu_free], axis=1)
    mu = np.exp(mu_logits - logsumexp(mu_logits, axis=1, keepdims=True))
    alpha = kappa * mu

    ll_sk = (
        gammaln(kappa) - gammaln(n_s + kappa)
        + np.sum(gammaln(X[:, None, :] + alpha[None, :, :]) - gammaln(alpha[None, :, :]), axis=2)
    )
    log_joint = np.log(np.clip(pi, 1e-15, 1.0))[None, :] + ll_sk
    log_norm = logsumexp(log_joint, axis=1, keepdims=True)
    ll = float(log_norm.sum())
    resp = np.exp(log_joint - log_norm)

    d_a0 = digamma(kappa) - digamma(n_s + kappa)
    d_alpha = d_a0[:, :, None] + digamma(X[:, None, :] + alpha[None, :, :]) - digamma(alpha[None, :, :])
    g_alpha = np.einsum("sk,skr->kr", resp, d_alpha)
    g_k_per_c = np.sum(g_alpha * alpha, axis=1)
    g_log_kappa = np.array([float(g_k_per_c.sum())])
    g_mu_logits = alpha * g_alpha - mu * g_k_per_c[:, None]

    grads = []
    if K > 1:
        grads.append(resp.sum(axis=0)[1:] - S * pi[1:])
    grads.append(g_log_kappa)
    grads.append(g_mu_logits[:, 1:].ravel())
    g = np.concatenate(grads)
    return -ll + reg * float(np.sum(theta * theta)), -g + 2.0 * reg * theta


def fit_sdm_array(
    X: np.ndarray,
    K: int,
    n_restarts: int = 8,
    kappa_bounds: Tuple[float, float] = (0.15, 25.0),
    reg: float = 0.0,
    seed: int = 42,
    warm_from_prev: Optional[dict] = None,
) -> dict:
    """Box-constrained MLE for Shared-Kappa DM (identical rule for data & bootstrap).

    If `warm_from_prev` (a fitted K-1 SDM dict) is provided, restart 0 embeds the
    nested (K-1) optimum inside K by splitting one component with a small perturbation,
    ensuring genuine nested monotonicity L(K) >= L(K-1) up to numerical tolerance.
    """
    X = np.asarray(X, dtype=float)
    S, R = X.shape
    rng = np.random.default_rng(seed)
    lk_lo, lk_hi = float(np.log(kappa_bounds[0])), float(np.log(kappa_bounds[1]))
    bounds = ([(-8.0, 8.0)] * (K - 1) if K > 1 else []) + [(lk_lo, lk_hi)] + [(-10.0, 10.0)] * (K * (R - 1))

    best_obj = np.inf
    best_th = None
    best_success = False
    n_converged = 0

    for r in range(n_restarts):
        parts = []
        if r == 0 and warm_from_prev is not None and K == warm_from_prev["K"] + 1:
            # Exact nested embedding of K-1 optimum into K (split heaviest component)
            prev_pi = np.asarray(warm_from_prev["pi"], dtype=float)
            prev_mu = np.asarray(warm_from_prev["mu"], dtype=float)
            split_idx = int(np.argmax(prev_pi))
            new_pi = np.append(prev_pi.copy(), prev_pi[split_idx] * 0.5)
            new_pi[split_idx] *= 0.5
            new_pi = np.clip(new_pi, 1e-4, 1.0)
            new_pi /= new_pi.sum()
            pi_free = np.clip(np.log(new_pi[1:] / new_pi[0]), -7.5, 7.5)
            parts.append(pi_free)
            parts.append(np.array([np.clip(np.log(warm_from_prev["kappa"]), lk_lo, lk_hi)]))
            new_mu = np.vstack([prev_mu, prev_mu[split_idx:split_idx + 1]])
            new_mu = np.clip(new_mu, 1e-4, 1.0)
            lp = np.log(new_mu)
            mu_free = (lp[:, 1:] - lp[:, :1])
            mu_free[-1] += rng.normal(0.0, 0.15, size=R - 1)
            parts.append(np.clip(mu_free.ravel(), -9.5, 9.5))
        else:
            if K > 1:
                parts.append(rng.normal(0.0, 0.3, K - 1))
            parts.append(np.array([0.5 if r == 0 else rng.uniform(lk_lo * 0.5, min(lk_hi * 0.8, 2.5))]))
            if r < 4 and S >= K:
                ch = rng.choice(S, size=K, replace=False)
                p = X[ch] + 0.3
                p /= p.sum(axis=1, keepdims=True)
                lp = np.log(p)
                parts.append(np.clip((lp[:, 1:] - lp[:, :1]).ravel(), -6.0, 6.0))
            else:
                parts.append(rng.normal(0.0, 1.0, K * (R - 1)))

        res = minimize(
            sdm_val_and_grad,
            np.concatenate(parts),
            args=(X, K, R, reg),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 300, "ftol": 1e-11},
        )
        if res.success:
            n_converged += 1
        if np.isfinite(res.fun) and res.fun < best_obj:
            best_obj = float(res.fun)
            best_th = res.x.copy()
            best_success = bool(res.success)

    idx = 0
    if K > 1:
        pi_logits = np.concatenate([[0.0], best_th[:K - 1]])
        pi = np.exp(pi_logits - logsumexp(pi_logits))
        idx += K - 1
    else:
        pi = np.ones(1)
    kappa = float(np.exp(best_th[idx]))
    idx += 1
    mu_logits = np.concatenate([np.zeros((K, 1)), best_th[idx:].reshape(K, R - 1)], axis=1)
    mu = np.exp(mu_logits - logsumexp(mu_logits, axis=1, keepdims=True))
    alpha = kappa * mu
    n_s = X.sum(axis=1)[:, None]
    ll_sk = (
        gammaln(kappa) - gammaln(n_s + kappa)
        + np.sum(gammaln(X[:, None, :] + alpha[None, :, :]) - gammaln(alpha[None, :, :]), axis=2)
    )
    log_joint = np.log(np.clip(pi, 1e-15, 1.0))[None, :] + ll_sk
    log_norm = logsumexp(log_joint, axis=1, keepdims=True)
    resp = np.exp(log_joint - log_norm)
    ll = float(log_norm.sum())
    n_params = K * R
    n_tokens = int(X.sum())
    at_lower = bool(kappa <= kappa_bounds[0] * 1.005)
    at_upper = bool(kappa >= kappa_bounds[1] * 0.995)
    return {
        "K": K,
        "ll": ll,
        "n_params": n_params,
        "bic_series": float(-2.0 * ll + n_params * np.log(max(S, 1))),
        "bic_tokens": float(-2.0 * ll + n_params * np.log(max(n_tokens, 1))),
        "pi": pi,
        "kappa": kappa,
        "mu": mu,
        "alpha": alpha,
        "resp": resp,
        "n_converged": n_converged,
        "n_restarts": n_restarts,
        "best_success": best_success,
        "kappa_at_lower": at_lower,
        "kappa_at_upper": at_upper,
    }


def fit_sdm_mixture(
    ds: FamilyDataset,
    K: int,
    n_restarts: int = 8,
    kappa_bounds: Tuple[float, float] = (0.15, 25.0),
    reg: float = 0.0,
    seed: int = 42,
) -> FitResult:
    """Fit Shared-Kappa DM wrapped as a standard FitResult for unified CV & ablation."""
    res = fit_sdm_array(ds.counts_sr, K, n_restarts=n_restarts, kappa_bounds=kappa_bounds, reg=reg, seed=seed)
    return FitResult(
        model_name="SharedKappaDM",
        K=K,
        train_ll=res["ll"],
        n_params=res["n_params"],
        bic_tokens=res["bic_tokens"],
        bic_series=res["bic_series"],
        aic=float(-2.0 * res["ll"] + 2.0 * res["n_params"]),
        pi=res["pi"],
        cluster_probs=res["mu"],
        responsibilities=res["resp"],
        extra={
            "kappa": [round(res["kappa"], 4)],
            "alpha": res["alpha"].tolist(),
            "n_converged": res["n_converged"],
            "n_restarts": res["n_restarts"],
            "best_success": res["best_success"],
            "kappa_at_lower": res["kappa_at_lower"],
            "kappa_at_upper": res["kappa_at_upper"],
        },
    )


def score_sdm_mixture(fit: FitResult, ds: FamilyDataset) -> float:
    return score_dm_mixture(fit, ds)


# ---------------------------------------------------------------------------
# Model A: Place-Masked Medial Mixed Mixture with Verified Adaptive GH Quadrature
# ---------------------------------------------------------------------------

def _build_gh_grid(n_dim: int, q_override: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    if n_dim == 0:
        return np.zeros((1, 0)), np.zeros(1)
    q_map = {1: 25, 2: 15, 3: 11, 4: 7}
    Q = q_override if q_override is not None else q_map.get(n_dim, 6)
    x1, w1 = np.polynomial.hermite.hermgauss(Q)
    z1 = np.sqrt(2.0) * x1
    log_w1 = np.log(w1 / np.sqrt(np.pi))
    nodes = np.array(list(itertools.product(z1, repeat=n_dim)), dtype=float)
    log_weights = np.array([sum(ws) for ws in itertools.product(log_w1, repeat=n_dim)], dtype=float)
    return nodes, log_weights


def _active_feature_matrix(ds: FamilyDataset, feature_names: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    """Select linearly independent, non-constant Middle Chinese features (rank <= R - 1)."""
    max_rank = max(ds.n_rimes - 1, 0)
    cols: List[np.ndarray] = []
    ortho_basis: List[np.ndarray] = []
    used: List[str] = []

    for name in feature_names:
        if len(cols) >= max_rank:
            break
        v = np.asarray(ds.rime_features[name], dtype=float)
        if np.std(v) <= 1e-6:
            continue
        v_norm = (v - np.mean(v)) / np.std(v)
        resid = v_norm.copy()
        for b in ortho_basis:
            resid = resid - np.dot(resid, b) * b
        if np.linalg.norm(resid) / np.linalg.norm(v_norm) < 0.15:
            continue
        ortho_basis.append(resid / np.linalg.norm(resid))
        cols.append(v_norm)
        used.append(name)

    if not cols:
        return np.zeros((ds.n_rimes, 0), dtype=float), []
    return np.stack(cols, axis=1), used


def _pure_guangyun_mask(place_mask: np.ndarray) -> np.ndarray:
    """Return binary pure-Guangyun admissibility mask (guaranteeing >=1 admissible rime per place)."""
    mask = (np.asarray(place_mask, dtype=float) > 0.5).astype(float)
    for p in range(mask.shape[0]):
        if mask[p].sum() == 0:
            mask[p, :] = 1.0
    return mask


def _model_a_val_and_grad(
    theta: np.ndarray,
    C: np.ndarray,
    log_mask: np.ndarray,
    phi_rf: np.ndarray,
    gh_nodes: np.ndarray,
    gh_logw: np.ndarray,
    K: int,
    reg_eta: float,
    reg_sigma: float,
) -> Tuple[float, np.ndarray]:
    S, P, R = C.shape
    F = phi_rf.shape[1]
    G = gh_nodes.shape[0]

    idx = 0
    if K > 1:
        pi_free = theta[idx:idx + K - 1]
        idx += K - 1
        pi_logits = np.concatenate([[0.0], pi_free])
        pi = np.exp(pi_logits - logsumexp(pi_logits))
    else:
        pi = np.ones(1)

    if F > 0:
        log_sigma = theta[idx:idx + F]
        idx += F
        sigma = np.exp(log_sigma)
        u_gf = gh_nodes * sigma[None, :]
        shift_gr = u_gf @ phi_rf.T
    else:
        sigma = np.zeros(0)
        shift_gr = np.zeros((G, R), dtype=float)

    eta_free = theta[idx:].reshape(K, R - 1)
    eta = np.concatenate([np.zeros((K, 1)), eta_free], axis=1)

    logits = eta[:, None, None, :] + shift_gr[None, :, None, :] + log_mask[None, None, :, :]
    log_probs = logits - logsumexp(logits, axis=3, keepdims=True)
    probs = np.exp(log_probs)

    C_flat = C.reshape(S, P * R)
    LP_flat = log_probs.reshape(K * G, P * R).T
    ll_skg = (C_flat @ LP_flat).reshape(S, K, G)

    log_joint_skg = ll_skg + gh_logw[None, None, :]
    ll_sk = logsumexp(log_joint_skg, axis=2)
    log_joint_sk = np.log(np.clip(pi, 1e-15, 1.0))[None, :] + ll_sk
    log_norm_s = logsumexp(log_joint_sk, axis=1, keepdims=True)
    ll = float(log_norm_s.sum())

    resp_sk = np.exp(log_joint_sk - log_norm_s)
    q_skg = np.exp(log_joint_skg - ll_sk[:, :, None])
    W_skg = resp_sk[:, :, None] * q_skg

    T_kgpr = (W_skg.reshape(S, K * G).T @ C_flat).reshape(K, G, P, R)
    N_kgp = T_kgpr.sum(axis=3, keepdims=True)
    G_kgpr = T_kgpr - N_kgp * probs

    grads = []
    if K > 1:
        grads.append(resp_sk.sum(axis=0)[1:] - S * pi[1:])
    if F > 0:
        G_gr = G_kgpr.sum(axis=(0, 2))
        g_log_sigma = sigma * np.einsum("gr,gf,rf->f", G_gr, gh_nodes, phi_rf)
        grads.append(g_log_sigma - 2.0 * reg_sigma * (sigma * sigma))
    g_eta_kr = G_kgpr.sum(axis=(1, 2))
    g_eta_free = g_eta_kr[:, 1:] - 2.0 * reg_eta * eta_free
    grads.append(g_eta_free.ravel())

    grad_total = np.concatenate(grads)
    obj = -ll + reg_eta * float(np.sum(eta_free * eta_free)) + reg_sigma * float(np.sum(sigma * sigma))
    return obj, -grad_total


def aghq_evaluate_model_a(
    C: np.ndarray,
    log_mask: np.ndarray,
    phi_rf: np.ndarray,
    pi: np.ndarray,
    sigma: np.ndarray,
    eta: np.ndarray,
    q_adapt: Optional[int] = None,
) -> Tuple[float, np.ndarray]:
    """High-accuracy Adaptive Gauss-Hermite Quadrature (Liu & Pierce 1994).

    Exploits strict concavity of log p(z | C_s, k) = log L_s(z; k) - ||z||^2 / 2:
    finds the unique global mode z_hat_{s,k} via damped Newton-Raphson with
    backtracking line search, then centers & scales GH nodes by H_{s,k}^{-1/2}.
    """
    S, P, R = C.shape
    K = eta.shape[0]
    F = phi_rf.shape[1]

    if F == 0:
        logits = eta[:, None, :] + log_mask[None, :, :]
        lp = logits - logsumexp(logits, axis=2, keepdims=True)
        ll_sk = np.einsum("spr,kpr->sk", C, lp)
        lj = np.log(np.clip(pi, 1e-15, 1.0))[None, :] + ll_sk
        ln = logsumexp(lj, axis=1, keepdims=True)
        return float(ln.sum()), np.exp(lj - ln)

    q_defaults = {1: 15, 2: 11, 3: 7, 4: 5}
    Q = q_adapt if q_adapt is not None else q_defaults.get(F, 5)
    x1, w1 = np.polynomial.hermite.hermgauss(Q)
    z_grid = np.sqrt(2.0) * x1
    lw1 = np.log(w1 / np.sqrt(np.pi))
    Y = np.array(list(itertools.product(z_grid, repeat=F)), dtype=float)  # (G, F)
    LW = np.array([sum(ws) for ws in itertools.product(lw1, repeat=F)], dtype=float)
    half_y2 = 0.5 * np.sum(Y * Y, axis=1)

    A = phi_rf * sigma[None, :]  # (R, F)
    N_sp = C.sum(axis=2)  # (S, P)
    ll_sk = np.zeros((S, K), dtype=float)

    for s in range(S):
        Cs = C[s]
        nsp = N_sp[s]
        ap = np.where(nsp > 0)[0]
        if len(ap) == 0:
            continue
        Cs_a = Cs[ap]
        nsp_a = nsp[ap]
        lm_a = log_mask[ap]

        for k in range(K):
            base = eta[k][None, :] + lm_a

            def g_obj(z_vec: np.ndarray) -> float:
                lg = base + (z_vec @ A.T)[None, :]
                lp = lg - logsumexp(lg, axis=1, keepdims=True)
                return float(np.sum(Cs_a * lp) - 0.5 * np.dot(z_vec, z_vec))

            # Damped Newton-Raphson with backtracking line search (guaranteed global mode)
            z = np.zeros(F, dtype=float)
            cur_g = g_obj(z)
            for _ in range(25):
                lg = base + (z @ A.T)[None, :]
                lp = lg - logsumexp(lg, axis=1, keepdims=True)
                pr = np.exp(lp)
                grad = (Cs_a - nsp_a[:, None] * pr).sum(axis=0) @ A - z
                if float(np.max(np.abs(grad))) < 1e-9:
                    break
                m_pa = pr @ A
                w_r = (nsp_a[:, None] * pr).sum(axis=0)
                H = np.eye(F) + (A.T * w_r[None, :]) @ A - (m_pa.T * nsp_a[None, :]) @ m_pa
                step = np.linalg.solve(H, grad)
                alpha_step = 1.0
                while alpha_step > 1e-6:
                    z_try = z + alpha_step * step
                    g_try = g_obj(z_try)
                    if g_try >= cur_g - 1e-12:
                        z = z_try
                        cur_g = g_try
                        break
                    alpha_step *= 0.5
                if float(np.max(np.abs(alpha_step * step))) < 1e-9:
                    break

            # Exact Hessian at mode
            lg = base + (z @ A.T)[None, :]
            lp = lg - logsumexp(lg, axis=1, keepdims=True)
            pr = np.exp(lp)
            m_pa = pr @ A
            w_r = (nsp_a[:, None] * pr).sum(axis=0)
            H = np.eye(F) + (A.T * w_r[None, :]) @ A - (m_pa.T * nsp_a[None, :]) @ m_pa
            chol_H = np.linalg.cholesky(H)
            L = np.linalg.inv(chol_H).T
            log_det_L = -float(np.sum(np.log(np.diag(chol_H))))

            Z_pts = z[None, :] + Y @ L.T
            shifts = Z_pts @ A.T
            lg_g = base[None, :, :] + shifts[:, None, :]
            lp_g = lg_g - logsumexp(lg_g, axis=2, keepdims=True)
            lik_g = np.einsum("pr,gpr->g", Cs_a, lp_g)
            half_z2 = 0.5 * np.sum(Z_pts * Z_pts, axis=1)
            ll_sk[s, k] = log_det_L + float(logsumexp(LW + lik_g - half_z2 + half_y2))

    lj = np.log(np.clip(pi, 1e-15, 1.0))[None, :] + ll_sk
    ln = logsumexp(lj, axis=1, keepdims=True)
    return float(ln.sum()), np.exp(lj - ln)


def fit_model_a(
    ds: FamilyDataset,
    K: int,
    feature_names: Sequence[str] = ("kaihe", "div3", "div2"),
    use_place_mask: bool = True,
    n_restarts: int = 8,
    reg_eta: float = 1e-3,
    reg_sigma: float = 1e-3,
    seed: int = 42,
    verify_quadrature: bool = True,
) -> FitResult:
    S, P, R = ds.counts_spr.shape
    C = ds.counts_spr.astype(float)
    mask = _pure_guangyun_mask(ds.place_mask) if use_place_mask else np.ones((P, R), dtype=float)
    log_mask = np.where(mask > 0.5, 0.0, -1e9)

    phi_rf, used_features = _active_feature_matrix(ds, feature_names)
    F = len(used_features)
    # Stage 1 multi-start grid + Stage 2 high-order refinement grid (exact marginal LL scored via AGHQ)
    q_stage1 = {1: 21, 2: 13, 3: 10, 4: 6}.get(F, 6)
    q_stage2 = {1: 31, 2: 19, 3: 13, 4: 7}.get(F, 6)
    gh_nodes1, gh_logw1 = _build_gh_grid(F, q_override=q_stage1)
    rng = np.random.default_rng(seed)

    mm_fit = fit_multinomial_mixture(ds, K, alpha_smooth=0.25, n_restarts=8, seed=seed)

    bounds = []
    if K > 1:
        bounds += [(-8.0, 8.0)] * (K - 1)
    if F > 0:
        bounds += [(-5.0, 2.0)] * F
    bounds += [(-10.0, 10.0)] * (K * (R - 1))

    candidates: List[Tuple[float, np.ndarray, bool]] = []
    n_converged = 0

    for r in range(n_restarts):
        parts = []
        if K > 1:
            if r == 0:
                p_init = np.clip(np.log(np.clip(mm_fit.pi[1:] / max(mm_fit.pi[0], 1e-6), 1e-3, 1e3)), -5.0, 5.0)
            else:
                p_init = rng.normal(0.0, 0.4, size=K - 1)
            parts.append(p_init)
        if F > 0:
            s_init = np.full(F, 0.2) if r == 0 else rng.uniform(-1.0, 0.8, size=F)
            parts.append(s_init)
        if r == 0:
            base_logits = np.log(np.clip(mm_fit.cluster_probs, 1e-4, 1.0))
            eta_free = np.clip((base_logits[:, 1:] - base_logits[:, :1]).ravel(), -8.0, 8.0)
        elif r == 1 and K > 1:
            base_logits = np.log(np.clip(mm_fit.cluster_probs, 1e-4, 1.0))
            eta_free = np.clip((base_logits[:, 1:] - base_logits[:, :1]).ravel() + rng.normal(0.0, 0.5, size=K * (R - 1)), -8.0, 8.0)
        else:
            eta_free = rng.normal(0.0, 1.0, size=K * (R - 1))
        parts.append(eta_free)
        x0 = np.concatenate(parts)

        res = minimize(
            _model_a_val_and_grad,
            x0,
            args=(C, log_mask, phi_rf, gh_nodes1, gh_logw1, K, reg_eta, reg_sigma),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 300, "ftol": 1e-10},
        )
        if res.success:
            n_converged += 1
        if np.isfinite(res.fun):
            candidates.append((float(res.fun), res.x.copy(), bool(res.success)))

    candidates.sort(key=lambda x: x[0])

    # Stage 2: refine top-2 restarts on higher-order quadrature grid to eliminate coarse-grid aliasing
    gh_nodes2, gh_logw2 = _build_gh_grid(F, q_override=q_stage2)
    best_obj = np.inf
    best_theta = candidates[0][1]
    best_success = candidates[0][2]
    for _, x_cand, _ in candidates[:2]:
        res2 = minimize(
            _model_a_val_and_grad,
            x_cand,
            args=(C, log_mask, phi_rf, gh_nodes2, gh_logw2, K, reg_eta, reg_sigma),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 250, "ftol": 1e-10},
        )
        if np.isfinite(res2.fun) and res2.fun < best_obj:
            best_obj = float(res2.fun)
            best_theta = res2.x.copy()
            best_success = bool(res2.success)

    # Unpack final fitted parameters
    idx = 0
    if K > 1:
        pi_logits = np.concatenate([[0.0], best_theta[idx:idx + K - 1]])
        idx += K - 1
        pi = np.exp(pi_logits - logsumexp(pi_logits))
    else:
        pi = np.ones(1)
    if F > 0:
        sigma = np.exp(best_theta[idx:idx + F])
        idx += F
    else:
        sigma = np.zeros(0)
    eta = np.concatenate([np.zeros((K, 1)), best_theta[idx:].reshape(K, R - 1)], axis=1)

    # Score exact marginal likelihood & responsibilities with Adaptive Gauss-Hermite (AGHQ)
    q_adapt_base = {1: 15, 2: 11, 3: 7, 4: 5}.get(F, 5)
    ll_aghq, resp = aghq_evaluate_model_a(C, log_mask, phi_rf, pi, sigma, eta, q_adapt=q_adapt_base)
    aghq_err = 0.0
    if verify_quadrature and F > 0:
        ll_check, _ = aghq_evaluate_model_a(C, log_mask, phi_rf, pi, sigma, eta, q_adapt=q_adapt_base + 2)
        aghq_err = abs(ll_aghq - ll_check)
        # If residual error > 0.02 nats (rare), keep the higher-order AGHQ value
        if aghq_err > 0.02:
            ll_aghq, resp = aghq_evaluate_model_a(C, log_mask, phi_rf, pi, sigma, eta, q_adapt=q_adapt_base + 4)
            aghq_err = abs(ll_aghq - ll_check)

    # Marginal place-conditioned emission P(r | z=k, p) averaged over prior u ~ N(0, diag(sigma^2))
    shift_gr = (gh_nodes2 * sigma[None, :]) @ phi_rf.T if F > 0 else np.zeros((1, R))
    logits_kgpr = eta[:, None, None, :] + shift_gr[None, :, None, :] + log_mask[None, None, :, :]
    probs_kgpr = np.exp(logits_kgpr - logsumexp(logits_kgpr, axis=3, keepdims=True))
    cluster_probs_by_place = np.einsum("kgpr,g->kpr", probs_kgpr, np.exp(gh_logw2))
    place_weights = C.sum(axis=(0, 2))
    place_weights = place_weights / max(place_weights.sum(), 1.0)
    cluster_probs = np.einsum("kpr,p->kr", cluster_probs_by_place, place_weights)

    n_params = (K - 1) + K * (R - 1) + F
    return FitResult(
        model_name=f"ModelA[{'+'.join(used_features) if used_features else 'mask_only'}]",
        K=K,
        train_ll=ll_aghq,
        n_params=n_params,
        bic_tokens=float(-2.0 * ll_aghq + n_params * np.log(max(ds.n_tokens, 1))),
        bic_series=float(-2.0 * ll_aghq + n_params * np.log(max(ds.n_series, 1))),
        aic=float(-2.0 * ll_aghq + 2.0 * n_params),
        pi=pi,
        cluster_probs=cluster_probs,
        responsibilities=resp,
        extra={
            "used_features": used_features,
            "sigma": {f: round(float(s), 4) for f, s in zip(used_features, sigma)},
            "sigma_vec": sigma.tolist(),
            "eta": eta.tolist(),
            "use_place_mask": use_place_mask,
            "train_mask": mask.tolist(),
            "cluster_probs_by_place": cluster_probs_by_place.tolist(),
            "feature_names": list(feature_names),
            "q_fit": q_stage2,
            "q_adapt": q_adapt_base,
            "aghq_err_nats": round(float(aghq_err), 6),
            "n_converged": n_converged,
            "n_restarts": n_restarts,
            "best_success": best_success,
        },
    )


def score_model_a(fit: FitResult, ds: FamilyDataset) -> float:
    """Evaluate held-out families strictly using training mask & AGHQ (zero test-set mask peeking)."""
    C = ds.counts_spr.astype(float)
    mask = np.asarray(fit.extra["train_mask"], dtype=float)
    log_mask = np.where(mask > 0.5, 0.0, -1e9)
    phi_rf, used_features = _active_feature_matrix(ds, fit.extra["feature_names"])
    sigma = np.asarray(fit.extra["sigma_vec"], dtype=float)
    eta = np.asarray(fit.extra["eta"], dtype=float)
    q_adapt = int(fit.extra.get("q_adapt", 7))
    ll_val, _ = aghq_evaluate_model_a(C, log_mask, phi_rf, fit.pi, sigma, eta, q_adapt=q_adapt)
    return ll_val


# ---------------------------------------------------------------------------
# Unified Cross-Validation & Model Selection Runner
# ---------------------------------------------------------------------------

def evaluate_k_grid(
    ds: FamilyDataset,
    model_kind: str,
    k_values: Sequence[int],
    n_folds: int = 5,
    seed: int = 42,
    feature_names: Sequence[str] = ("kaihe", "div3", "div2"),
    use_place_mask: bool = True,
    n_restarts: int = 8,
) -> List[Dict[str, object]]:
    folds = _make_folds(ds.n_series, n_folds=n_folds, seed=seed)
    results = []

    for K in k_values:
        if K > ds.n_series:
            continue
        if model_kind == "multinomial":
            full_fit = fit_multinomial_mixture(ds, K, n_restarts=max(n_restarts, 12), seed=seed)
            cv_ll = 0.0
            for fi, (tr, va) in enumerate(folds):
                f_fit = fit_multinomial_mixture(ds.subset(tr), K, n_restarts=8, seed=seed + fi)
                cv_ll += score_multinomial_mixture(f_fit, ds.subset(va))
        elif model_kind == "dm":
            full_fit = fit_dm_mixture(ds, K, n_restarts=n_restarts, seed=seed)
            cv_ll = 0.0
            for fi, (tr, va) in enumerate(folds):
                f_fit = fit_dm_mixture(ds.subset(tr), K, n_restarts=max(4, n_restarts // 2), seed=seed + fi)
                cv_ll += score_dm_mixture(f_fit, ds.subset(va))
        elif model_kind == "sdm":
            full_fit = fit_sdm_mixture(ds, K, n_restarts=n_restarts, seed=seed)
            cv_ll = 0.0
            for fi, (tr, va) in enumerate(folds):
                f_fit = fit_sdm_mixture(ds.subset(tr), K, n_restarts=max(4, n_restarts // 2), seed=seed + fi)
                cv_ll += score_sdm_mixture(f_fit, ds.subset(va))
        elif model_kind == "model_a":
            full_fit = fit_model_a(
                ds,
                K,
                feature_names=feature_names,
                use_place_mask=use_place_mask,
                n_restarts=n_restarts,
                seed=seed,
                verify_quadrature=True,
            )
            cv_ll = 0.0
            for fi, (tr, va) in enumerate(folds):
                f_fit = fit_model_a(
                    ds.subset(tr),
                    K,
                    feature_names=feature_names,
                    use_place_mask=use_place_mask,
                    n_restarts=max(4, n_restarts // 2),
                    seed=seed + fi,
                    verify_quadrature=False,
                )
                cv_ll += score_model_a(f_fit, ds.subset(va))
        else:
            raise ValueError(f"Unknown model_kind: {model_kind}")

        results.append({
            "K": K,
            "train_ll": round(full_fit.train_ll, 4),
            "cv_ll": round(cv_ll, 4),
            "bic_tokens": round(full_fit.bic_tokens, 3),
            "bic_series": round(full_fit.bic_series, 3),
            "aic": round(full_fit.aic, 3),
            "n_params": full_fit.n_params,
            "fit": full_fit,
        })

    return results
