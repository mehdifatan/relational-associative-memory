"""Topographic ART with RBF units, soft (gradient) learning and ART-3 fatigue + search.

TopoX = topographic ART memory (prototypes on 2D sheets: parts 5 x 10, relations 10 x 10; neighbourhood learning with a Gaussian of sheet
distance narrowing from 2.0 to 0.5; decorrelation only between prototypes far apart on the sheet), with switches:
  rbf     the code is a Gaussian RBF of the Euclidean distance, exp(-d^2 / (2 s_k^2)), instead of the triangle code; s_k^2 is each prototype's
          running mean squared distance to the inputs it wins (adaptive width)
  soft    soft competitive learning: every prototype moves toward every input in proportion to its normalised RBF response
          (responsibility), combined with the sheet neighbourhood. The usual winner-only update, w += lr (x - w), is already the gradient of
          the squared Euclidean distance 1/2 |x - w|^2 for the winner; the soft version is the gradient of the soft (Gaussian-mixture)
          energy -sum_i log sum_k exp(-|x_i - w_k|^2 / 2 s_k^2). Both are local: a unit needs only its own input and weights.
  fatigue ART-3 transmitter fatigue (choice = similarity x transmitter; use depletes, time restores)
  search  ART-3 search over the top 3 candidates (first one passing vigilance on the raw similarity learns)
With all switches off, TopoX is the TopoMem of topo.py (same updates).
"""
import torch, torch.nn.functional as F
import gabor_items as G
from artstack import ARTLayer
from topo import TopoMem

dev = G.dev


class TopoX(TopoMem):
    def __init__(self, *a, rbf=False, soft=False, fatigue=False, search=1, deplete=0.03, recover=0.1, **kw):
        super().__init__(*a, **kw)
        self.rbf, self.soft, self.fatigue, self.search, self.dep, self.rec = rbf, soft, fatigue, search, deplete, recover
        self.z = [torch.ones(len(self.Wp), device=dev), torch.ones(len(self.Wr), device=dev)]
        self.s2 = [torch.full((len(self.Wp),), 0.5, device=dev), torch.full((len(self.Wr),), 0.5, device=dev)]
    def choose(self, V, W, n, k):
        s = V @ W[:n].t(); se = s * self.z[k][:n] if self.fatigue else s
        cand = se.topk(min(self.search, n), 1).indices; ok = s.gather(1, cand) >= self.rho
        return cand.gather(1, ok.float().argmax(1)[:, None])[:, 0], ok.any(1), s
    def art(self, V, W, wins, k):
        self.step += 1; sig = self.width()
        V = V.reshape(-1, V.size(-1)); V = V[torch.randperm(len(V), generator=self.g)[:self.ns].to(dev)]; n = self.n[k]
        if n == 0: W[0] = V[0]; n = 1
        win, passed, s = self.choose(V, W, n, k); fail = torch.nonzero(~passed).squeeze(1); room = len(W) - n
        if fail.numel() and room > 0:
            pick = fail[torch.randperm(fail.numel(), generator=self.g)[:min(room, max(1, int(fail.numel() * self.recruit)))].to(dev)]
            W[n:n + len(pick)] = V[pick]; n += len(pick); win, passed, s = self.choose(V, W, n, k)
        v, w = V[passed], win[passed]; cnt = torch.bincount(w, minlength=n).float()
        d2 = (2 - 2 * s[passed]).clamp_min(0)                                   # squared Euclidean distances (unit vectors)
        dwin = d2.gather(1, w[:, None])[:, 0]                                   # adaptive RBF width: running mean of won distances
        m = torch.zeros(n, device=dev).index_add_(0, w, dwin) / cnt.clamp_min(1)
        self.s2[k][:n] = torch.where(cnt > 0, 0.9 * self.s2[k][:n] + 0.1 * m, self.s2[k][:n]).clamp_min(1e-3)
        if self.soft:                                                           # soft responsibilities (gradient of the soft energy)
            R = torch.softmax(-d2 / (2 * self.s2[k][:n][None]), 1); acc = R.t() @ v; mass = R.sum(0)
        else:
            acc = torch.zeros_like(W[:n]).index_add_(0, w, v); mass = cnt
        H = torch.exp(-self.D[k][:n, :n] ** 2 / (2 * sig ** 2)); accH, massH = H @ acc, H @ mass
        rate = (self.lr / (1 + wins[:n] / self.tau)) * (massH > 1e-3).float()
        W[:n] = F.normalize(W[:n] + rate[:, None] * (accH / massH.clamp_min(1e-6)[:, None] - W[:n]), dim=1)
        wins[:n] += cnt; self.n[k] = n
        if self.fatigue:
            use = cnt / cnt.mean().clamp_min(1e-6); z = self.z[k][:n]
            self.z[k][:n] = (z + self.rec * (1 - z) - self.dep * use).clamp(0.05, 1.0)
        if self.decor > 0 and n > 1:
            Wn = W[:n]; Gm = (Wn @ Wn.t()) * (self.D[k][:n, :n] > 2 * sig).float()
            W[:n] = F.normalize(Wn - (self.decor / n) * (Gm @ Wn), dim=1)


class XLayer(ARTLayer):
    """ARTLayer whose code is the RBF of the Euclidean distance when the memory has rbf=True (otherwise the usual triangle code)"""
    @torch.no_grad()
    def code(self, M):
        if not getattr(self.m, "rbf", False): return super().code(M)
        T = self.m.tokens(M); n0, n1 = self.m.n; s2p, s2r = self.m.s2[0][:n0], self.m.s2[1][:n1]
        dp = (2 - 2 * (T @ self.m.Wp[:n0].t())).clamp_min(0); cp = F.pad(torch.exp(-dp / (2 * s2p)), (0, self.mp - n0))
        Wr = self.m.Wr[:n1]; A = T @ Wr[:, :self.C].t(); B = T @ Wr[:, self.C:].t(); Gs = T.size(1)
        Bp = F.pad(B.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate").permute(0, 2, 3, 1); cr = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dy, dx) == (0, 0): continue
                cos = (A + Bp[:, 1 + dy:1 + dy + Gs, 1 + dx:1 + dx + Gs]) / 2 ** 0.5
                cr = cr + torch.exp(-(2 - 2 * cos).clamp_min(0) / (2 * s2r))
        cr = F.pad(cr / 8, (0, self.mr - n1))
        return torch.cat([cp, cr], -1).permute(0, 3, 1, 2)


def make_layer(C, mp, mr, seed, n_batches, **flags):
    L = XLayer(C, mp=mp, mr=mr, seed=seed, n_batches=n_batches)
    L.m = TopoX(C, mp=mp, mr=mr, rho=0.4, recruit=0.5, seed=seed, decor=L.m.decor, n_batches=n_batches, **flags)
    return L
