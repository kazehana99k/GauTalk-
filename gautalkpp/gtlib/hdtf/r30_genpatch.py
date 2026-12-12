#!/usr/bin/env python3
"""r30 copy (import r30_lib).  r29 generation patch: when the model carries an r29 style table model.__dict__['r29_S'] ([n_streams, 2] on DEV),
P4M.rollout4 runs with the bank wrapped (holder.cur = S[sid] at every step) and the holder is cleared afterwards.  Installed once."""
import sys
pass
from gtlib.hdtf import r30_lib as L                                                                        # noqa: E402
P4M = L.P4M
if not getattr(P4M.rollout4, '_r29', False):
    _ORIG = P4M.rollout4

    def rollout_r29(model, bank, *a, **k):
        S = model.__dict__.get('r29_S')
        if S is not None: bank = L.StyleBank(bank, S, model.r29_holder)
        try: o = _ORIG(model, bank, *a, **k)
        finally:
            if S is not None: model.r29_holder.cur = None
        return o
    rollout_r29._r29 = True
    P4M.rollout4 = rollout_r29
else:
    rollout_r29 = P4M.rollout4
