#!/usr/bin/env python3
"""形态量单位换算。import 时不读盘。

三种取值（S11.1b 三臂）：
  speaker          什么都不换（模型形态头采样的 z 按说话人单位，原样进检索与实现层）——等于原脚本。
  ref_retrieval    只换检索查询：rt_gencore.gen_ld 里的 PG.retrieve(…, Zq)（rt_gencore.py:143）的最后一个参数换算；实现层输入（:149）与存盘 tok_att /
                   tok_att_raw（:158）不变。语句与 QueryUnit.retrieve 逐字相同。
  ref              两处都换：包住 P4M.rollout4（在 r66 加界层外面），把返回的 o['att'] 换算后再交给 gen_ld，于是 :140 的 Zq、
                   :143 的检索、:149 的实现层特征、:158 的 tok_att 与 att_raw 全部用换算后的 z。换算前的 z
                   逐 token 另存为 tok_att_spk（float32，与 tok_* 同序）。检索收到的数组与 ref_retrieval 完全相同（float32 → float64 → 同一式子）。
换算式（两种都一样）：z_ref = (z_说话人 × sd_p + mu_p − mu_ref) ÷ sd_ref；mu_p / sd_p = 此人 ft_tr 原始三轴量的均值 / 标准差
，
  mu_ref / sd_ref = 载入的形态量表（参照说话人单位；P4C.load_attr 的 mu / sd，即 C75/attr/out/attr_norm.json）。"""
import numpy as np


def person_stats(npz, P):
    """persons_v2.npz -> (mu_p, sd_p) float64 [3]"""
    z = np.load(npz); i = [str(x) for x in z['persons']].index(P)
    return np.asarray(z['mu_p'][i], np.float64), np.asarray(z['sd_p'][i], np.float64)


class Units:
    MODES = ('speaker', 'ref_retrieval', 'ref')

    def __init__(self, mode, GC, P4M, torch, at, mu_p, sd_p):
        assert mode in self.MODES and mode != 'speaker'
        self.mode = mode; self.GC = GC; self.P4M = P4M; self.torch = torch
        self.mu_o = np.asarray(at['mu'], np.float64); self.sd_o = np.asarray(at['sd'], np.float64); self.mu_p = np.asarray(mu_p, np.float64); self.sd_p = np.asarray(sd_p, np.float64)
        self.calls = 0; self.spk = []; self._orig = None

    def conv(self, Zq):
        """QueryUnit.retrieve 第一句"""
        return (np.asarray(Zq, np.float64) * self.sd_p + self.mu_p - self.mu_o) / self.sd_o

    # ---- ref_retrieval：只换检索（QueryUnit）
    def retrieve(self, model, lib, lib4, Fi, dr, bk, valid, dv, ESq, EHq, Zq):
        Zo = self.conv(Zq); self.calls += 1
        return self._orig(model, lib, lib4, Fi, dr, bk, valid, dv, ESq, EHq, Zo)

    # ---- ref：两处都换（包住 rollout4 的输出）
    def rollout(self, model, bank, sid, t0, pose0, nseg, fmu, fsd, bm, **kw):
        o = self._orig(model, bank, sid, t0, pose0, nseg, fmu, fsd, bm, **kw)
        z = o['att'].cpu().numpy().astype(np.float64)                                      # == rt_gencore.py:140 的 Zq 语句
        Lb = bank.len[sid].cpu().numpy(); tt = o['t'].cpu().numpy(); valid = tt < Lb[:, None]
        self.spk.append(np.concatenate([z[b][valid[b]].astype(np.float32) for b in range(len(z))]) if len(z) else np.zeros((0, 3), np.float32))
        o = dict(o); o['att'] = self.torch.as_tensor(self.conv(z)); self.calls += 1
        return o

    def install(self):
        assert self._orig is None
        if self.mode == 'ref_retrieval':
            assert self.GC.PG.__name__.rsplit('.', 1)[-1] == 'p4_gen'; self._orig = self.GC.PG.retrieve; self.GC.PG.retrieve = self.retrieve
        else:
            inner = self.P4M.rollout4; self._orig = inner
            def rollout_units(*a, **k): return self.rollout(*a, **k)
            rollout_units._r29 = getattr(inner, '_r29', False); rollout_units._r66 = getattr(inner, '_r66', False); rollout_units._units = True
            self._wrapper = rollout_units; self.P4M.rollout4 = rollout_units

    def remove(self):
        if self.mode == 'ref_retrieval':
            assert self.GC.PG.retrieve == self.retrieve; self.GC.PG.retrieve = self._orig
        else:
            assert self.P4M.rollout4 is self._wrapper; self.P4M.rollout4 = self._orig
        self._orig = None

    def record(self):
        return dict(mode=self.mode, mu_p=self.mu_p.tolist(), sd_p=self.sd_p.tolist(), mu_ref=self.mu_o.tolist(), sd_ref=self.sd_o.tolist(), calls=int(self.calls),
                    formula='z_ref = (z * sd_p + mu_p - mu_ref) / sd_ref',
                    where=('PG.retrieve 的 Zq（rt_gencore.py:143）' if self.mode == 'ref_retrieval' else 'rollout4 返回的 o["att"]：检索 :143、实现层 :149、tok_att / att_raw :158 全部换算'))
