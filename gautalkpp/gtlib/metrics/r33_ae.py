#!/usr/bin/env python3
"""r33 learned-FGD motion autoencoders.  REAL fit only: train = split 0-5 videos (hop 5), early-stop val = split 6 (hop 25).
Variants: raw (per-axis fit mean / sd standardisation) seeds 0 1 2; cen (window mean removed, per-axis sd of centred fit windows) seed 0.
Gate G-AE: val L1 recon <= 0.5 x L1 of the window-mean predictor (computed in the same normalised space).  -> RT33/ae/*.pt + out/AE_TRAIN.json"""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/r33_morestd/scripts/r33_ae.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import sys, json, time
from pathlib import Path
import numpy as np
HERE = Path(_SRC).resolve().parent; pass; sys.dont_write_bytecode = True
from gtlib.metrics import r33_common as K                                                                     # noqa: E402
import torch, torch.nn as nn                                                               # noqa: E402
W = 50; LAT = 32; EPOCHS = 80; BS = 256; LR = 1e-3


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(3, 64, 5, padding=2), nn.LeakyReLU(0.2), nn.Conv1d(64, 128, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
                                 nn.Conv1d(128, 128, 4, stride=2, padding=1), nn.LeakyReLU(0.2), nn.Flatten(), nn.Linear(128 * 12, LAT))
        self.dec = nn.Sequential(nn.Linear(LAT, 256), nn.LeakyReLU(0.2), nn.Linear(256, 3 * W))

    def forward(self, x):                       # x [B, 3, W]
        z = self.enc(x); return self.dec(z).view(-1, 3, W), z


def windows(rot, off, idx, hop):
    out = []
    for s in idx:
        r = rot[off[s]:off[s + 1]].astype(np.float64)
        for a in range(0, len(r) - W + 1, hop): out.append(r[a:a + W])
    return np.asarray(out).reshape(-1, W, 3)


def prep(Xw, variant, st):
    X = Xw - Xw.mean(1, keepdims=True) if variant == 'cen' else Xw
    return ((X - st['mu']) / st['sd']).transpose(0, 2, 1).astype(np.float32)


def stats(real, variant):
    fo = real['fit_off']; fu = real['fit_unit']
    if variant == 'raw':
        r = real['fit_rot'].astype(np.float64); return dict(mu=r.mean(0), sd=r.std(0))
    Xw = windows(real['fit_rot'], fo, range(len(fu)), 25); X = Xw - Xw.mean(1, keepdims=True); return dict(mu=np.zeros(3), sd=X.reshape(-1, 3).std(0))


def loss_fn(xh, x):
    return (xh - x).abs().mean() + (torch.diff(xh, dim=2) - torch.diff(x, dim=2)).abs().mean()


def train(real, variant, seed, dev):
    fo, fu = real['fit_off'], real['fit_unit']; sp = np.array([K.fit_split(u) for u in fu])
    st = stats(real, variant)
    Xtr = prep(windows(real['fit_rot'], fo, np.flatnonzero(sp <= 5), 5), variant, st); Xva = prep(windows(real['fit_rot'], fo, np.flatnonzero(sp == 6), 25), variant, st)
    torch.manual_seed(seed); np.random.seed(seed); m = AE().to(dev); opt = torch.optim.Adam(m.parameters(), lr=LR)
    xt = torch.from_numpy(Xtr).to(dev); xv = torch.from_numpy(Xva).to(dev); g = torch.Generator(device='cpu').manual_seed(seed)
    best = (1e9, -1, None); hist = []
    for ep in range(EPOCHS):
        m.train(); perm = torch.randperm(len(xt), generator=g).to(dev); tl = 0.0; nb = 0
        for i in range(0, len(xt), BS):
            x = xt[perm[i:i + BS]]; xh, _ = m(x); l = loss_fn(xh, x); opt.zero_grad(); l.backward(); opt.step(); tl += float(l); nb += 1
        m.eval()
        with torch.no_grad():
            vl = 0.0; vr = 0.0; n = 0
            for i in range(0, len(xv), 4096):
                x = xv[i:i + 4096]; xh, _ = m(x); vl += float(loss_fn(xh, x)) * len(x); vr += float((xh - x).abs().mean()) * len(x); n += len(x)
        vl /= n; vr /= n; hist.append([ep, tl / nb, vl, vr])
        if vl < best[0]: best = (vl, ep, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, vr)
    base = float(np.abs(Xva - Xva.mean(2, keepdims=True)).mean())          # window-mean predictor, same normalised space
    p = K.RT33 / 'ae' / f'AE_{variant}_s{seed}.pt'; p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=best[2], variant=variant, seed=seed, mu=st['mu'], sd=st['sd'], W=W, LAT=LAT, best_epoch=best[1]), p)
    return dict(variant=variant, seed=seed, n_train=int(len(Xtr)), n_val=int(len(Xva)), best_epoch=best[1], val_loss=best[0], val_L1=best[3], winmean_L1=base,
                ratio=best[3] / base, G_AE_PASS=bool(best[3] <= 0.5 * base), file=str(p), md5=K.fmd5(p), mu=st['mu'], sd=st['sd'], hist=hist)


def main():
    K.plan_check(); t0 = time.time(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    real = dict(np.load(K.S13 / 'real.npz')); res = []
    for variant, seed in (('raw', 0), ('raw', 1), ('raw', 2), ('cen', 0)):
        r = train(real, variant, seed, dev); res.append(r); K.log(variant, seed, 'best ep', r['best_epoch'], 'val L1', round(r['val_L1'], 4), 'winmean', round(r['winmean_L1'], 4), 'PASS', r['G_AE_PASS'])
    K.dump(dict(kind='R33_AE_TRAIN', plan_md5=K.PLAN_MD5, code=K.fmd5(__file__), device=dev, runs=res, secs=round(time.time() - t0, 1)), K.OUT / 'AE_TRAIN.json')


if __name__ == '__main__':
    main()
