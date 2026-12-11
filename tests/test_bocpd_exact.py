"""Mathematical correctness of detector/detectors.BOCPD against INDEPENDENT reference computations.
(1) Run-length posterior vs brute-force enumeration of all 2^(T-1) change-point configurations (product-partition model,
    i.i.d. Bernoulli(h) change indicators between consecutive observations, Gamma(a0,b0)-Poisson-with-exposure segments).
(2) Negative-binomial predictive vs numerical integration of Poisson(y|theta*lam) Gamma(theta|a,b).
(3) theta() equals the brute-force posterior predictive mean of the next-step multiplier.
(4) P(r_t = 0) == hazard identically (a property of constant-hazard BOCPD, not a bug).
(5) Normalisation after truncation."""
import os, sys, itertools
import numpy as np
from scipy.special import gammaln
from scipy import integrate, stats
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from detector.detectors import BOCPD


def seg_loglik(y, lam, a0, b0):
    y = np.asarray(y, float); lam = np.asarray(lam, float)
    return (gammaln(a0 + y.sum()) - gammaln(a0) + a0 * np.log(b0) - (a0 + y.sum()) * np.log(b0 + lam.sum())
            + (y * np.log(lam)).sum() - gammaln(y + 1).sum())


def brute(y, lam, a0, b0, h):
    T = len(y); post = np.zeros(T + 1); mean_next = 0.0; Z = 0.0
    for c in itertools.product([0, 1], repeat=T - 1):
        starts = [0] + [k + 1 for k, ci in enumerate(c) if ci]
        ends = starts[1:] + [T]
        lp = sum(np.log(h) if ci else np.log1p(-h) for ci in c)
        lp += sum(seg_loglik(y[s:e], lam[s:e], a0, b0) for s, e in zip(starts, ends))
        w = np.exp(lp); L = T - starts[-1]
        post[L] += w; Z += w
        s = starts[-1]; a, b = a0 + y[s:].sum(), b0 + lam[s:].sum()
        mean_next += w * ((1 - h) * a / b + h * a0 / b0)          # next obs: same segment w.p. 1-h, new one w.p. h
    return post / Z, mean_next / Z


rng = np.random.default_rng(1); worst = 0.0; worst_m = 0.0
for trial in range(40):
    T = int(rng.integers(2, 9)); h = float(rng.choice([0.05, 0.2, 0.5])); a0 = float(rng.choice([1.0, 4.0])); b0 = float(rng.choice([1.0, 4.0]))
    lam = rng.uniform(0.3, 8, T); y = rng.poisson(lam * rng.choice([0.5, 1, 2.5], T))
    d = BOCPD(a0=a0, b0=b0, hazard=h, rmax=1000)
    for t in range(T): d.update(y[t], lam[t])
    p = d.p                                                          # index k>=1: last k obs form the current segment
    bocpd_L = p[1:] / (1 - h)
    ref, ref_mean = brute(y, lam, a0, b0, h)
    worst = max(worst, np.abs(bocpd_L - ref[1:T + 1]).max()); worst_m = max(worst_m, abs(d.theta() - ref_mean))
    assert abs(d.p_r0() - h) < 1e-12
print(f"(1) max |P_bocpd(L=k) - P_bruteforce(L=k)| over 40 random cases = {worst:.2e}")
print(f"(3) max |theta() - brute-force E[theta_next | y]|               = {worst_m:.2e}")
assert worst < 1e-10 and worst_m < 1e-10

# (2) NB predictive
mx = 0.0
for a, b, lam, y in [(4, 4, 3.0, 0), (4, 4, 3.0, 7), (1.5, 0.7, 12.0, 20), (30, 25, 0.4, 1)]:
    f = lambda th: stats.poisson.pmf(y, th * lam) * stats.gamma.pdf(th, a, scale=1 / b)
    num = integrate.quad(f, 0, np.inf, limit=200)[0]
    nb = np.exp(gammaln(a + y) - gammaln(a) - gammaln(y + 1) + a * np.log(b / (b + lam)) + y * np.log(lam / (b + lam)))
    mx = max(mx, abs(num - nb) / nb)
print(f"(2) max relative error NB predictive vs quadrature = {mx:.2e}"); assert mx < 1e-7

# (5) truncation keeps a proper distribution
d = BOCPD(hazard=0.01, rmax=50)
for t in range(400): d.update(rng.poisson(5), 5.0)
print(f"(5) after 400 updates with rmax=50: len={len(d.p)}, sum={d.p.sum():.15f}, min={d.p.min():.2e}")
assert len(d.p) == 50 and abs(d.p.sum() - 1) < 1e-12
print("BOCPD EXACTNESS TESTS PASS")
