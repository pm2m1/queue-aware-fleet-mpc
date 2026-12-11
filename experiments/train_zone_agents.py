"""Behaviour cloning (+ DAgger data) of the teacher's first-step rebalancing into decentralized zone agents.
Same architecture as policies_v5.ZoneAgents.forward (torch version for training). Loss = cross-entropy between the agent's
destination distribution and the teacher's share of idle cars sent to each reachable zone (+ stay), weighted by idle cars.
usage: python experiments/train_zone_agents.py OUT.npz DIR1 [DIR2 ...]  (dev-seed files are excluded from training)"""
import sys, os, glob, numpy as np, torch, torch.nn as nn
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT)
from policies.policies_v5 import topology, NF
torch.manual_seed(0); np.random.seed(0)
out = sys.argv[1]; dirs = sys.argv[2:]; H = 32; HOPS = 3
files = [f for d in dirs for f in glob.glob(os.path.join(d, "*.npz"))]
X, I, R, T = [], [], [], []
for f in files:
    z = np.load(f); X.append(z["X"]); I.append(z["idle"]); R.append(z["reb"]); T.append(z["rt"])
X = torch.tensor(np.concatenate(X)); I = np.concatenate(I); R = np.concatenate(R); T = torch.tensor(np.concatenate(T), dtype=torch.float32)
n = X.shape[1]; A, D = topology(n); A = torch.tensor(A, dtype=torch.float32); reach = torch.tensor(D <= HOPS)
# targets: share of idle cars to each zone (stay = remainder); flows to unreachable zones are re-assigned to 'stay'
Y = np.zeros_like(R); idle = np.maximum(I, 1e-6)
for k in range(len(R)):
    F = R[k] / idle[k][:, None]; F[~(D <= HOPS)] = 0; np.fill_diagonal(F, 0)
    s = F.sum(1); F = F / np.maximum(s, 1)[:, None] * np.minimum(s, 1)[:, None]
    np.fill_diagonal(F, 1 - F.sum(1)); Y[k] = F
Y = torch.tensor(Y, dtype=torch.float32); Wt = torch.tensor(np.log1p(I), dtype=torch.float32)       # weight agents by idle cars
print("samples", len(X), "files", len(files), "mean stay share", float(Y.diagonal(dim1=1, dim2=2).mean()))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(NF, H); self.mp = nn.ModuleList([nn.Linear(2 * H, H) for _ in range(2)])
        self.sc1 = nn.Linear(2 * H + 2, H); self.sc2 = nn.Linear(H, 1)

    def forward(self, x, rt):                                      # x (B,n,NF), rt (B,n,n)
        h = torch.relu(self.enc(x)); deg = A.sum(1, keepdim=True).clamp(min=1)
        for l in self.mp: h = torch.relu(l(torch.cat([h, (A @ h) / deg], -1)))
        B = x.shape[0]; hi = h[:, :, None, :].expand(B, n, n, H); hj = h[:, None, :, :].expand(B, n, n, H)
        eye = torch.eye(n).expand(B, n, n)[..., None]
        s = self.sc2(torch.relu(self.sc1(torch.cat([hi, hj, rt[..., None] / 10.0, eye], -1)))).squeeze(-1)
        s = s.masked_fill(~reach, -1e9)
        return torch.log_softmax(s, -1)


net = Net(); opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-5)
idx = np.random.permutation(len(X)); nv = max(1, len(X) // 10); va, tr = idx[:nv], idx[nv:]
best = 1e9; bs = 256
EP = int(os.environ.get("EPOCHS", 60))
for ep in range(EP):
    net.train(); np.random.shuffle(tr)
    for b in range(0, len(tr), bs):
        j = tr[b:b + bs]; lp = net(X[j], T[j])
        loss = -((Y[j] * lp).sum(-1) * Wt[j]).sum() / Wt[j].sum()
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        lp = net(X[va], T[va]); vl = float(-((Y[va] * lp).sum(-1) * Wt[va]).sum() / Wt[va].sum())
        mae = float((torch.exp(lp) - Y[va]).abs().sum(-1).mul(Wt[va]).sum() / Wt[va].sum() / 2)
    if vl < best: best = vl; st = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
    if ep % 10 == 0 or ep == EP - 1: print(f"epoch {ep} val CE {vl:.4f} val share-error {mae:.3f}", flush=True)
W = {"enc_w": st["enc.weight"].T, "enc_b": st["enc.bias"], "sc1_w": st["sc1.weight"].T, "sc1_b": st["sc1.bias"],
     "sc2_w": st["sc2.weight"].T, "sc2_b": st["sc2.bias"]}
for l in range(2): W[f"mp{l}_w"] = st[f"mp.{l}.weight"].T; W[f"mp{l}_b"] = st[f"mp.{l}.bias"]
np.savez(out, **W); print("saved", out, "best val CE", best)
