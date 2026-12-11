"""M1: decentralized zone agents distilled from the final central method (QueueAware-MPC + A).
Each zone agent i uses ONLY: its own state (idle cars, waiting riders, recent arrivals vs profile, its own CUSUM level and P(shift),
cars inbound to it, its own profile demand), the static road graph, and messages from physical neighbours.
Per step: (1) serve own waiting riders greedily (local); (2) 2 rounds of neighbour message passing build a zone summary;
(3) summaries are gossiped for 3 hops (each zone forwards what it knows); (4) agent i scores 'stay' + every zone within 3 hops
and sends that share of its idle cars there. No central optimisation at run time.
Training data comes from Recorder (the teacher acting, recording every agent's local features and the teacher's flows)."""
import os, json, time
import numpy as np
from policies.policies import greedy_match
from policies.policies_v4 import LBL

TOPO = None


def topology(n):
    global TOPO
    if TOPO is None or TOPO[0].shape[0] != n:
        d = json.load(open(os.path.join(os.environ.get("RL4AMOD_DIR", "/home/claude/work/RL4AMOD"), "src/envs/data/macro/scenario_nyc_brooklyn.json")))
        A = np.zeros((n, n), int)
        for e in d["topology_graph"]: A[e["i"], e["j"]] = A[e["j"], e["i"]] = 1
        D = np.full((n, n), 99); np.fill_diagonal(D, 0)
        for k in range(1, n):
            R = np.linalg.matrix_power(A + np.eye(n, dtype=int), k) > 0; D[R & (D == 99)] = k
        TOPO = (A, D)
    return TOPO


NF = 18


def local_features(pol, o):
    """(n, NF) matrix; row i uses only zone i's own observations (+ static profile for zone i and the clock)."""
    n = o.arr.n; t = o.t; y = o.yhist; prof = o.prof
    idle = o.acc; backlog = np.maximum(o.Dnow.sum(1) - y[t], 0.0)
    lamz = prof[:, :, :].sum(2)
    r = np.stack([(y[max(t - k, 0)] + 1) / (lamz[max(t - k, 0)] + 1) for k in range(3)], 1)
    th = pol.theta(o); act = pol.active.astype(float) if pol.active is not None else np.zeros(n)
    p1 = pol.p1() * act if pol.lo is not None else np.zeros(n)
    inb = o.dacc[1:5].T                                            # (n,4) cars arriving at i in the next 4 steps
    fut = np.stack([lamz[min(t + k, len(lamz) - 1)] for k in range(1, 5)], 1) * th[:, None]
    X = np.concatenate([idle[:, None] / 100, backlog[:, None] / 50, np.log(r), np.log(th)[:, None], p1[:, None], act[:, None],
                        inb / 50, fut / 50, np.full((n, 1), t / 50.0), (o.Dnow.sum(1)[:, None] + 1) / 50], 1)
    return X.astype(np.float32)


class Recorder(LBL):
    """The teacher (final_qA). Also stores, per step: local features, greedy-service idle cars, teacher first-step flows."""
    def __init__(self, out=None, **kw):
        super().__init__(**kw); self.buf = []; self.out = out

    def plan(self, env, o):
        pax, reb = super().plan(env, o)
        g = greedy_match(o.acc, o.Dnow, o.arr.price[o.t]); idle_g = np.maximum(o.acc - g.sum(1), 0.0)
        self.buf.append(dict(X=local_features(self, o), idle=idle_g, reb=reb.copy(), rt=o.arr.rt[o.t].astype(np.float32)))
        return pax, reb

    def record(self, *a):
        pass


def save_buffer(pol, path):
    if not pol.buf: return
    np.savez_compressed(path, X=np.stack([b["X"] for b in pol.buf]), idle=np.stack([b["idle"] for b in pol.buf]),
                        reb=np.stack([b["reb"] for b in pol.buf]), rt=np.stack([b["rt"] for b in pol.buf]))


# ---------------- the zone-agent network (numpy forward pass; torch only for training)
def relu(x): return np.maximum(x, 0.0)


class ZoneAgents(LBL):
    def __init__(self, weights=None, hops=3, dagger_teacher=False, **kw):
        super().__init__(**kw); self.W = dict(np.load(weights)) if weights else None; self.hops = hops
        self.msgs = 0; self.rounds = []; self.dagger = dagger_teacher; self.buf = []; self.lat_ms = []

    def forward(self, X, rt):
        """Returns (n, n) matrix F[i, j] = share of agent i's idle cars sent to j (j == i means stay)."""
        W = self.W; n = X.shape[0]; A, D = topology(n)
        h = relu(X @ W["enc_w"] + W["enc_b"])                                     # local encoder
        deg = np.maximum(A.sum(1, keepdims=True), 1)
        for l in range(2):                                                         # 2 rounds of neighbour messages
            m = (A @ h) / deg
            h = relu(np.concatenate([h, m], 1) @ W[f"mp{l}_w"] + W[f"mp{l}_b"])
        reach = D <= self.hops                                                    # gossip: summaries known within 3 hops
        F = np.zeros((n, n))
        for i in range(n):
            js = np.where(reach[i])[0]
            z = np.concatenate([np.repeat(h[i][None], len(js), 0), h[js], (rt[i, js] / 10.0)[:, None], (js == i)[:, None].astype(float)], 1)
            s = (relu(z @ W["sc1_w"] + W["sc1_b"]) @ W["sc2_w"] + W["sc2_b"]).ravel()
            s = np.exp(s - s.max()); F[i, js] = s / s.sum()
        self.msgs += int(2 * A.sum() + self.hops * A.sum()); self.rounds.append(2 + self.hops)
        return F

    def plan(self, env, o):
        t0 = time.perf_counter()
        self.update(o)                                                             # each zone's own CUSUM + P(shift)
        X = local_features(self, o); rt = o.arr.rt[o.t].astype(float)
        pax = greedy_match(o.acc, o.Dnow, o.arr.price[o.t])                       # local service
        idle = np.maximum(o.acc - pax.sum(1), 0.0)
        F = self.forward(X, rt); np.fill_diagonal(F, 0.0)
        reb = F * idle[:, None]
        self.lat_ms.append(1000 * (time.perf_counter() - t0))
        if self.dagger:                                                            # teacher labels the state the student visits
            _, treb, _ = self.solve(o)
            self.buf.append(dict(X=X, idle=idle, reb=treb.copy(), rt=rt.astype(np.float32)))
        return pax, reb


def make_v5(spec, seed):
    from policies.policies_v4 import make_v4
    k = spec.get("kind"); s = dict(spec); s.pop("kind", None); s.pop("save_dir", None)
    if k == "recorder": return Recorder(seed=seed, **s)
    if k == "zone_agents": return ZoneAgents(seed=seed, **s)
    return make_v4(spec, seed)
