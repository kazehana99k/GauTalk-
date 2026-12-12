#!/usr/bin/env python3
"""R91 / M3 stage 2 -- the audio-conditioned change-code prior (UniLS three-stage recipe).

Stage 1 (M2 §变化码变体, `M2_PRIOR/ckpt/deltaseg_main.pt`) is LOADED AND FROZEN: the coarse
CHANGE codebook (V=32), the duration-bucket edges, and the 4-layer causal DeltaPrior that was
trained on motion only and has never seen audio.  Stage 2 adds, and trains, exactly three
things (A3 §2, UniLS `unils_gen/models.py:84-95` + `arlora_trainer.py:58-73`):

  * `audio_proj`      : HuBERT-1024 -> d, on the +-1 s window around each segment's START frame
  * `cross_i`         : one NEW cross-attention block per transformer layer (full training,
                        UniLS's `self_audio_attn`), output-projection ZERO-INITIALISED so that
                        at step 0 the model is bit-identical to the frozen stage-1 prior
  * LoRA (rank r)     : on every self-attention projection (in_proj q/k/v and out_proj), the two
                        FFN linears, and the two heads

Audio dropout p=0.3 during training gives a genuinely trained NO-AUDIO branch (the `null_mem`
parameter), which is what the CFG scale s interpolates away from:
    logits = uncond + s * (cond - uncond)      s=0 -> the no-audio branch, s=1 -> plain cond.
The stage-1 weights are also kept callable on their own (`arm = stage1`), which is the thing
A3 §2 says a one-shot jointly-trained model cannot give you: an audio-free prior whose TRAINING
DATA had no audio, not merely a conditioning input set to zero.
"""
from __future__ import annotations
from gtlib import paths as _gtpaths
import sys, math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

M2S = Path(_gtpaths.src('R91/M2_PRIOR/scripts'))
pass
from gtlib.metrics import m2p_common as M                                            # noqa: E402
from gtlib.metrics.segtok import NPT, segments, dur_bucket, SegVQ, seg_delta, apply_delta, seg_vel  # noqa: E402

R91 = Path(_gtpaths.src('R91'))
OUT = R91 / 'M3_AUDIO'
M2CK = R91 / 'M2_PRIOR/ckpt/deltaseg_main.pt'
HUB = Path(_gtpaths.src('HDD/.scratch_r91/m3/hub_m3.npz'))
AUD_HALF = 25          # +-1 s around the segment start, at 25 fps
AUD_LEN = 2 * AUD_HALF
HDIM = 1024


# ----------------------------------------------------------------- stage-1 prior (verbatim M2)
class DeltaPrior(nn.Module):
    """Byte-for-byte the class the checkpoint was saved with (so the ckpt loads strictly)."""

    def __init__(self, V, nb, d=256, nl=4, nh=8, ctx=16, use_pose=True):
        super().__init__()
        self.ctx, self.use_pose, self.d, self.nh, self.nl = ctx, use_pose, d, nh, nl
        self.ce, self.de = nn.Embedding(V + 1, d), nn.Embedding(nb + 1, d)
        self.pe = nn.Linear(6, d) if use_pose else None
        self.pos = nn.Parameter(torch.zeros(1, ctx, d))
        lay = nn.TransformerEncoderLayer(d, nh, 4 * d, 0.1, 'gelu', batch_first=True,
                                         norm_first=True)
        self.tf = nn.TransformerEncoder(lay, nl)
        self.hc, self.hd = nn.Linear(d, V), nn.Linear(d, nb)

    def forward(self, c, b, q):
        n = c.shape[1]
        h = self.ce(c) + self.de(b) + self.pos[:, :n]
        if self.use_pose:
            h = h + self.pe(q)
        m = torch.triu(torch.ones(n, n, dtype=torch.bool, device=c.device), 1)
        h = self.tf(h, mask=m)
        return self.hc(h), self.hd(h)


# ----------------------------------------------------------------- LoRA
class LoRA(nn.Module):
    """y += B(A(x)) * alpha/r ; B zero-init so the adapter starts as a no-op."""

    def __init__(self, din, dout, r=8, alpha=None):
        super().__init__()
        self.A = nn.Linear(din, r, bias=False)
        self.B = nn.Linear(r, dout, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.s = (alpha or r) / r

    def forward(self, x):
        return self.B(self.A(x)) * self.s


class AudioPrior(nn.Module):
    """Frozen stage-1 prior + audio cross-attention adapters + LoRA.

    Capacity is the binding constraint, not expressiveness: the stage-3 training set is 30 HDTF
    fit bands = ~1970 context windows = ~31.6k supervised next-code decisions.  A full-width
    (d=256) cross-attention in every layer is 1.05 M new parameters and overfits catastrophically
    (measured: calib NLL 10.8 nats vs uniform 3.47).  So the audio path is a BOTTLENECK adapter:
    HuBERT-1024 -> dx=64, attention in 64-D, a zero-initialised 64->256 write-back, and only in
    the top `xlayers` layers.  The 1024 input dims are kept whole (A3 §3.4-3: PCA-24 kills the
    gain); what is narrowed is the model, not the feature.
    """

    def __init__(self, base: DeltaPrior, r=4, naud=AUD_LEN, p_drop=0.3, dx=64, xnh=4,
                 xlayers=2, adrop=0.2, tdrop=0.1, fdrop=0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        d, nh, nl = base.d, base.nh, base.nl
        self.d, self.nh, self.nl, self.naud, self.p_drop = d, nh, nl, naud, p_drop
        self.dx, self.xat = dx, list(range(nl - xlayers, nl))
        self.audio_proj = nn.Linear(HDIM, dx)
        self.audio_ln = nn.LayerNorm(dx)
        self.audio_pos = nn.Parameter(torch.zeros(1, naud, dx))
        nn.init.trunc_normal_(self.audio_pos, std=0.02)
        self.null_mem = nn.Parameter(torch.zeros(1, naud, dx))
        nn.init.trunc_normal_(self.null_mem, std=0.02)
        self.adrop = nn.Dropout(adrop)
        self.fdrop = nn.Dropout(fdrop)
        # the frozen trunk was TRAINED with dropout 0.1 inside every layer; this
        # re-implementation must keep it or the adapter overfits in two epochs
        self.tdrop = nn.Dropout(tdrop)
        self.xq = nn.ModuleDict({str(i): nn.Linear(d, dx) for i in self.xat})
        self.xattn = nn.ModuleDict({str(i): nn.MultiheadAttention(dx, xnh, batch_first=True)
                                    for i in self.xat})
        self.xout = nn.ModuleDict({str(i): nn.Linear(dx, d) for i in self.xat})
        self.xnorm = nn.ModuleDict({str(i): nn.LayerNorm(d) for i in self.xat})
        for i in self.xat:
            nn.init.zeros_(self.xout[str(i)].weight); nn.init.zeros_(self.xout[str(i)].bias)
        self.lora = nn.ModuleList()
        for i in range(nl):
            self.lora.append(nn.ModuleDict({
                'qkv': LoRA(d, 3 * d, r), 'o': LoRA(d, d, r),
                'f1': LoRA(d, 4 * d, r), 'f2': LoRA(4 * d, d, r)}))
        self.lora_hc = LoRA(d, base.hc.out_features, r)
        self.lora_hd = LoRA(d, base.hd.out_features, r)

    # ---- one transformer layer, re-implemented so LoRA and the cross-attn can be inserted.
    # Mirrors nn.TransformerEncoderLayer(norm_first=True):
    #   x = x + sa(norm1(x));  [NEW] x = x + gate * xa(xnorm(x), mem);  x = x + ff(norm2(x))
    def _layer(self, i, x, mem, mask):
        lay = self.base.tf.layers[i]
        lo = self.lora[i]
        B, L, d = x.shape
        h = lay.norm1(x)
        qkv = F.linear(h, lay.self_attn.in_proj_weight, lay.self_attn.in_proj_bias) + lo['qkv'](h)
        q, k, v = qkv.chunk(3, -1)
        sh = lambda t: t.view(B, L, self.nh, d // self.nh).transpose(1, 2)
        y = F.scaled_dot_product_attention(sh(q), sh(k), sh(v), attn_mask=~mask)
        y = y.transpose(1, 2).reshape(B, L, d)
        x = x + self.tdrop(lay.self_attn.out_proj(y) + lo['o'](y))
        if mem is not None and i in self.xat:
            s = str(i)
            hq = self.xq[s](self.xnorm[s](x)).reshape(B * L, 1, self.dx)
            a, _ = self.xattn[s](hq, mem, mem, need_weights=False)
            x = x + self.xout[s](self.adrop(a.reshape(B, L, self.dx)))
        h = lay.norm2(x)
        f = lay.activation(F.linear(h, lay.linear1.weight, lay.linear1.bias) + lo['f1'](h))
        x = x + self.tdrop(F.linear(f, lay.linear2.weight, lay.linear2.bias) + lo['f2'](f))
        return x

    def memory(self, aud, drop_mask=None):
        """aud: (B, L, naud, 1024) float -> (B*L, naud, dx).  drop_mask: (B,) bool -> null_mem."""
        B, L = aud.shape[:2]
        m = self.audio_ln(self.audio_proj(self.fdrop(aud))) + self.audio_pos[:, None]
        if drop_mask is not None and drop_mask.any():
            m = torch.where(drop_mask[:, None, None, None], self.null_mem[:, None], m)
        return m.reshape(B * L, self.naud, self.dx)

    def null_memory(self, B, L, device):
        return self.null_mem.expand(B * L, -1, -1).to(device)

    def audio_params(self):
        ks = ('audio_proj', 'audio_ln', 'audio_pos', 'null_mem', 'xq', 'xattn', 'xout', 'xnorm')
        return [p for n, p in self.named_parameters()
                if p.requires_grad and n.split('.')[0] in ks]

    def other_params(self):
        aid = {id(p) for p in self.audio_params()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in aid]

    def forward(self, c, b, q, mem):
        base = self.base
        n = c.shape[1]
        x = base.ce(c) + base.de(b) + base.pos[:, :n]
        if base.use_pose:
            x = x + base.pe(q)
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=c.device), 1)
        for i in range(self.nl):
            x = self._layer(i, x, mem, mask)
        x = base.tf.norm(x) if base.tf.norm is not None else x
        return base.hc(x) + self.lora_hc(x), base.hd(x) + self.lora_hd(x)


# ----------------------------------------------------------------- data
def load_ckpt(dev='cuda', path=M2CK):
    ck = torch.load(path, map_location=dev, weights_only=False)
    V, edges = int(ck['codes']), np.asarray(ck['edges'])
    vq = SegVQ(NPT, 6, V, 64).to(dev)
    vq.load_state_dict(ck['vq'])
    vq.eval()
    nb = ck['prior']['de.weight'].shape[0] - 1
    prior = DeltaPrior(V, nb, ctx=16, use_pose=True).to(dev)
    prior.load_state_dict(ck['prior'])
    prior.eval()
    return vq, prior, V, nb, edges


def build_people(keys, vq, edges, dev='cuda'):
    """The M2 per-person structure + the segment-start-aligned audio index."""
    hub = np.load(HUB)
    S = {}
    for k in keys:
        p = M.load_person(k)
        A = np.asarray(hub[k], np.float32)
        if len(A) < p['T']:
            # M1 kept re-tracking while M3 ran: the 30 HDTF canon files grew from 2500 to 5127
            # frames mid-flight.  T is PINNED to the length this module's audio table covers, so
            # the E1c band fractions -- and therefore every number in this report and in M2's
            # -- keep referring to the same frames.  Disclosed in M3_REPORT §failures.
            T = len(A)
            for kk in ('rot', 'tr', 'R_t', 'R_rel'):
                p[kk] = p[kk][:T]
            p['T'] = T
            p['f'], p['c'] = (int(x) for x in M.K.bands(T))
        s = M.scalars(p)
        thr = M.event_rows(p['rot'][:p['f']])['thr']
        segs, _ = segments(p, thr)
        D = np.stack([seg_delta(p['rot'], p['tr'], a, b, s['s_a'], s['s_t'], NPT)
                      for a, b in segs])
        with torch.no_grad():
            code = vq.encode(torch.from_numpy(D).to(dev)).cpu().numpy()
        vel = np.array([seg_vel(p['rot'], a, b) for a, b in segs])
        dur = np.array([b - a for a, b in segs])
        assert len(A) >= p['T'], (k, len(A), p['T'])
        A = A[:p['T']]
        mu, sd = A[:p['f']].mean(0), A[:p['f']].std(0) + 1e-6      # fit-band-only z-score
        S[k] = {'p': p, 's': s, 'thr': thr, 'segs': segs, 'D': D, 'code': code, 'vel': vel,
                'dur': dur, 'bk': np.array([dur_bucket(d, edges) for d in dur], int),
                'f': p['f'], 'c': p['c'], 'T': p['T'],
                'aud': ((A - mu) / sd).astype(np.float32),
                'start': np.array([a for a, _ in segs], int),
                'start_pose': np.stack([np.concatenate([p['rot'][a] / s['s_a'],
                                                        p['tr'][a] / s['s_t']]) for a, _ in segs])}
    return S


class AudBank:
    """All people's z-scored HuBERT on the GPU as one fp16 table + per-person frame offsets, so a
    +-1 s window is a gather of 50 row indices instead of a 3.6 GB materialised training tensor.

    Index arithmetic is MODULO the person's own length for every arm, so the circular-shift
    falsifier (`shift=True`, centre += T//2) is the same operation as the real arm with a
    different offset -- no edge case can differ between an arm and its twin.
    """

    def __init__(self, S, keys, dev='cuda'):
        self.dev, self.off, self.T = dev, {}, {}
        buf, n = [], 0
        for k in keys:
            a = S[k]['aud']
            self.off[k], self.T[k] = n, len(a)
            buf.append(torch.from_numpy(a).half())
            n += len(a)
        self.tab = torch.cat(buf, 0).to(dev)
        self.rel = torch.arange(-AUD_HALF, AUD_HALF, device=dev)

    def idx(self, k, centres, shift=False):
        """centres: (n,) frame indices in that person's own timeline -> (n, naud) global rows."""
        c = torch.as_tensor(np.asarray(centres, np.int64), device=self.dev)
        T = self.T[k]
        if shift:
            c = c + T // 2
        return ((c[:, None] + self.rel[None]) % T) + self.off[k]

    def gather(self, idx):
        """(..., naud) global rows -> (..., naud, 1024) float32."""
        return self.tab[idx.reshape(-1)].reshape(*idx.shape, HDIM).float()
