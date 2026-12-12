#!/usr/bin/env python3
"""r80 model / table classes shared by r80_sgk.py, r80_es.py, r80_b4g.py.
  SGK2N     = sg/sgk2/vq/scripts/vq_model.SGK2 with the speech-branch input width as a parameter (same parameter creation order, same state-dict keys)
  R80Tables = SM.Tables without its __init__: ctx (given file, width din) and rf (sg/sgk2/resid/tables/rf.npy) full length with split-8 rows zero and never
              read; segment index from r80_common.ref_index (global row numbers = original seg.npz order); sd_p / sd_v from rf_sd.npz; log-dur stats
              over split 0-6 segments."""
import math
import numpy as np
from gtlib.r80 import r80_common as R
import torch                                                                                 # noqa: E402
import torch.nn as nn                                                                        # noqa: E402
from gtlib.sg import vq_model as VM                                                                        # noqa: E402  (read-only import)
SM = VM.SM


class R80Tables(SM.Tables):
    def __init__(self, dev, ctx_path, din):
        ix = R.ref_index(); self.dev = dev
        c = R.load_rows_mmap(ctx_path, ix); assert c.shape == (R.NF_ALL, din) and c.dtype == np.float16
        self.ctx = torch.as_tensor(c, device=dev); del c
        self.rf = torch.as_tensor(R.load_rows_mmap(R.TAB_OLD / 'rf.npy', ix, np.float32), device=dev)
        g = lambda x: torch.as_tensor(np.asarray(x, np.int64), device=dev)
        self.t, self.dur, self.fs, self.n, self.vid, self.utime = g(ix['t']), g(ix['dur']), g(ix['fs']), g(ix['sn']), g(ix['vid']), g(ix['utime'])
        self.split = ix['seg_split']
        sc = R.ref_scalars(ix); self.scalars = dict(sd_p=sc['sd_p'].tolist(), sd_v=sc['sd_v'].tolist(), ld_mu=sc['ld_mu'], ld_sd=sc['ld_sd'])
        self.sd_p = torch.as_tensor(sc['sd_p'], device=dev, dtype=torch.float32); self.sd_v = torch.as_tensor(sc['sd_v'], device=dev, dtype=torch.float32)
        self.ld_mu, self.ld_sd = sc['ld_mu'], sc['ld_sd']
        self.soff = torch.as_tensor(SM.SOFF, device=dev); self.kk = torch.arange(SM.KMAX, device=dev)


class SGK2N(VM.SGK2):
    def __init__(self, K=0, decay=0.99, din=142):
        nn.Module.__init__(self)
        self.mot = SM.Enc(6, SM.KMAX, extra=1); self.sp = SM.Enc(din, len(SM.SOFF), p_in=0.1)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / SM.TAU0)))
        self.K = K
        if K:
            self.logit_scale_q = nn.Parameter(torch.tensor(math.log(1 / SM.TAU0))); self.vq = VM.VQ(K, decay=decay)
