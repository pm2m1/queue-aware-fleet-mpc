"""Demand-shift detectors and rate-ratio estimators for count data with a known seasonal exposure.

Observation model (all detectors): y_t ~ Poisson(theta_t * lam_t)
  lam_t  : nominal (historical / seasonal) expected count -> handles time-of-day pattern
  theta_t: unknown multiplicative regime factor, 1 = "history is right"
No signed residuals are ever fed to a count likelihood.

* BOCPD   : Adams & MacKay (2007) run-length recursion, Gamma(a0,b0) prior on theta,
            Poisson-with-exposure likelihood -> Negative-Binomial predictive. Constant hazard h.
* CUSUM   : two one-sided Poisson log-likelihood-ratio CUSUMs (theta1_up, theta1_dn) with exposure.
* EWMA    : no detection; exponentially weighted ratio estimate (the "simple adaptive" baseline).
"""
import numpy as np
from scipy.special import gammaln, logsumexp


class BOCPD:
    def __init__(self, a0=4.0, b0=4.0, hazard=1 / 100, rmax=300, w=5):
        self.a0, self.b0, self.h, self.rmax, self.w = a0, b0, hazard, rmax, w
        self.logR = np.array([0.0]); self.a = np.array([a0]); self.b = np.array([b0])
        self.t = 0

    def update(self, y, lam):
        lam = max(float(lam), 1e-9); y = float(y)
        a, b = self.a, self.b
        lp = gammaln(a + y) - gammaln(a) - gammaln(y + 1) + a * np.log(b / (b + lam)) + y * np.log(lam / (b + lam))
        g = self.logR + lp
        grow = g + np.log1p(-self.h)
        cp = logsumexp(g + np.log(self.h))
        logR = np.concatenate([[cp], grow])
        logR -= logsumexp(logR)
        a = np.concatenate([[self.a0], a + y]); b = np.concatenate([[self.b0], b + lam])
        if len(logR) > self.rmax:
            logR, a, b = logR[:self.rmax], a[:self.rmax], b[:self.rmax]
            logR -= logsumexp(logR)
        self.logR, self.a, self.b = logR, a, b
        self.t += 1
        return self.signal()

    @property
    def p(self):
        return np.exp(self.logR)

    def p_r0(self):                       # == hazard, always (documented pitfall)
        return self.p[0]

    def signal(self):
        """P(the current regime started within the last w observations)."""
        p = self.p
        if self.t <= self.w:                # not identifiable during warm-up
            return 0.0
        return float(p[1:self.w + 1].sum())

    def theta(self):
        p = self.p
        return float((p * self.a / self.b).sum())

    def theta_samples(self, rng, k):
        p = self.p
        idx = rng.choice(len(p), size=k, p=p / p.sum())
        return rng.gamma(self.a[idx], 1.0 / self.b[idx])


class PoissonCUSUM:
    def __init__(self, up=1.5, dn=0.67, h=5.0, a0=4.0, b0=4.0):
        self.lu, self.ld = np.log(up), np.log(dn)
        self.cu, self.cd = up - 1, dn - 1
        self.h = h; self.Su = 0.0; self.Sd = 0.0
        self.a0, self.b0 = a0, b0
        self.t = 0; self.seg_y = []; self.seg_l = []; self.since_zero_u = 0; self.since_zero_d = 0
        self.alarmed_at = None

    def update(self, y, lam):
        self.t += 1
        self.Su = max(0.0, self.Su + y * self.lu - self.cu * lam)
        self.Sd = max(0.0, self.Sd + y * self.ld - self.cd * lam)
        self.since_zero_u = 0 if self.Su == 0 else self.since_zero_u + 1
        self.since_zero_d = 0 if self.Sd == 0 else self.since_zero_d + 1
        self.seg_y.append(y); self.seg_l.append(lam)
        alarm = False
        if self.Su > self.h or self.Sd > self.h:
            alarm = True
            k = self.since_zero_u if self.Su > self.h else self.since_zero_d
            k = max(1, k)
            self.seg_y, self.seg_l = self.seg_y[-k:], self.seg_l[-k:]      # restart estimator at estimated change
            self.Su = self.Sd = 0.0; self.since_zero_u = self.since_zero_d = 0
            self.alarmed_at = self.t
        return alarm

    def theta(self):
        if self.alarmed_at is None:
            return 1.0
        return (self.a0 + sum(self.seg_y)) / (self.b0 + sum(self.seg_l))

    def recent(self, w=5):
        return self.alarmed_at is not None and self.t - self.alarmed_at < w


class EWMARatio:
    def __init__(self, alpha=0.3, c=0.5):
        self.al, self.c = alpha, c; self.Y = None; self.L = None

    def update(self, y, lam):
        if self.Y is None:
            self.Y, self.L = y, lam
        else:
            self.Y = (1 - self.al) * self.Y + self.al * y
            self.L = (1 - self.al) * self.L + self.al * lam

    def theta(self):
        return (self.Y + self.c) / (self.L + self.c) if self.Y is not None else 1.0


class Alarmer:
    """Turn a continuous signal into discrete alarms with hysteresis (re-arm below thr/2)."""
    def __init__(self, thr=0.5):
        self.thr = thr; self.armed = True

    def __call__(self, s):
        if self.armed and s > self.thr:
            self.armed = False; return True
        if not self.armed and s < self.thr / 2:
            self.armed = True
        return False
