#!/usr/bin/env python3
"""S9.0 BEAT 分片用新编码器重算。

用途：把 r79 build 阶段（stage_build）的语句抄进本文件（不 import 原实验目录），只换三处：
        (i)  ctx 用 142 列口径：hub | pa | ev 标准化 | 四个词表标志 | 有词 1 列，按 D80/tables/ref142.npz 标准化（= 步骤 7 r80_b4g.py 的 ctx_z /
             unit_ctx_tracks_new；r79 的“QT 前 16 维置 0”这一局限随之消失）；
        (ii) es 用新 VQ_c1_K8_s0–2 语音支路，k4 / em 用新 C_s0–2 / VQ_c1_K8_s0–2 动作支路 + 新中心 r0（D80/sgk2/runs、D80/coarse/k4_centroids.npz）；
        (iii) 语义帧 17:39 = 0（r79 的 P = HDTF 均值改为 0；D 原本就是 0）。
      其余（S1：rot_chest、按说话人缩放的 Spine3 平移与符号规则、audio_inputs；segtok 分段；无脸分支；BEAT_TAB 的窗口与权重；
      三轴形态量 z）逐句照抄。HDTF 训练池（平移尺度、段级相关、G-FEAT 参照）在新 AB 分片与新 H2SET 上取（与旧分片除 es / sem 17:39 / k4 / em 外
      逐位相同，G-SHARDEQ）。
模式：--mode new     生产：写 --out（BEATFULL80.pkl）与同名 .json（G-FEAT80、G-BEATSIGN 的数据、来源 md5）。
      --mode legacy  门 G-BEAT80 (a) 用：r79 原口径（旧 6 个编码器、旧中心、158 列 OB_REF 标准化、QT 前 16 维 0、P = BEAT_TAB 的
                     P_fill；HDTF 池取旧 AB 分片与旧 H2SET），在副本上重算，写 --out；与 beat_full.pkl 的比较不在本文件。
输入：beat/BEAT_TAB.npz（61f97513…）、beatfull/hub_full、events、asr、wav16；BEAT 原始数据（r73 的
      conv/*.npz、raw/*/*.bvh、raw/*/*.wav，r73_lib.CONV / RAW）；r77 的同步表 R77_ADD1_BEAT.json（选 40 段录音）。
设备：编码器前向（es_of / k4_em）在显卡上（与步骤 7 相同：bf16 autocast）；其余处理器。
符号核对：
      在段级位移（段末 − 段首）上，HDTF 训练池与 BEAT 各算 (1) 俯仰与竖直平移的相关、(2) 横向转动与侧倾的相关（颈椎耦合）；
      两者在 HDTF 与 BEAT 上异号 -> 记“上下颠倒”（1）或“单轴左右镜像”（2），判不过即停。整头左右镜像（横向与侧倾同时取反）
      不改变这两个相关的符号，数据上分辨不了，列为局限（平移 x 轴按 r79 规则逐轴对齐）。"""
import os, sys, json, glob, time, math, hashlib, pickle, copy, argparse
from collections import Counter
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
S8 = HERE.parent / 's8'
for _p in (str(S8), str(HERE)):
    if _p not in sys.path: sys.path.insert(0, _p)
from gauhead import config as CF                                                           # noqa: E402

J = CF.J; R91 = J.parent
FPS = 25; LAGMAX = 5; LAG = 0.2; MAXW = 40; MINP = 3; PAUSE = 1.0
BEAT_TAB_MD5 = '61f975134218beb04a34d1ebc164fb79'                                         # r79 登记值
import re as _re                                                                           # noqa: E402
CL_RE = _re.compile(r'[,;:]["\')\]]*$'); END_RE = _re.compile(r'[.?!]["\')\]]*$')
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()


# ---------------------------------------------------------------- sem_text.split_long / sentences（逐字照抄）
def split_long(i0, i1, words, on, off):                                                    # == sg/p3/sem/scripts/sem_text.split_long
    if i1 - i0 + 1 <= MAXW: return [(i0, i1)]
    cand = np.arange(i0 + MINP - 1, i1 - MINP + 1)
    gap = on[cand + 1] - off[cand]; mid = (i0 + i1) / 2
    pref = np.array([bool(CL_RE.search(words[k].strip())) for k in cand])
    pool = cand[pref] if pref.any() else cand; g = gap[pref] if pref.any() else gap
    best = np.flatnonzero(g == g.max()); k = int(pool[best[np.argmin(np.abs(pool[best] - mid))]])
    return split_long(i0, k, words, on, off) + split_long(k + 1, i1, words, on, off)


def sentences(words, on, off, toks):                                                        # == sem_text.sentences
    n = len(words); out = []; s = 0
    for i in range(n):
        last = i == n - 1
        if last: rule = 'eof'
        elif END_RE.search(words[i].strip()): rule = 'punct'
        elif on[i + 1] - off[i] >= PAUSE: rule = 'pause'
        else: continue
        pieces = split_long(s, i, words, on, off)
        for k, (a, b) in enumerate(pieces):
            r = rule if k == len(pieces) - 1 else 'len'
            if any(toks[a:b + 1]): out.append((a, b, r))
        s = i + 1
    return out


def main():
    ap = argparse.ArgumentParser(description='r80 S9.0：BEAT 完整输入分片用新编码器重算（r79_beatfull.py build 阶段的参数化副本）')
    ap.add_argument('--mode', required=True, choices=['new', 'legacy'], help='new = 生产（新编码器、142 列、sem 17:39 = 0）；legacy = 门 G-BEAT80 (a) 用的 r79 原口径')
    ap.add_argument('--src', default=str(CF.D80 / 's9/beat_src'), help=' 的只读副本根目录（beat/、beatfull/）')
    ap.add_argument('--vq_runs', default=str(CF.D80 / 'sgk2/runs'), help='new：编码器目录（C_s0–2、VQ_c1_K8_s0–2 的 best.pt）')
    ap.add_argument('--centroids', default=str(CF.D80 / 'coarse' / CF.FN('k4_centroids')), help='new：K4 中心（取 r0_centroids）')
    ap.add_argument('--ctx_ref', default=str(CF.D80 / 'tables/ref142.npz'), help='new：142 列 ctx 的标准化参照')
    ap.add_argument('--hdtf_shards', default=str(CF.NEW['hdtf_shards']), help='new：HDTF AB 分片目录（索引在上一级 shard_index.json）')
    ap.add_argument('--h2set', default=str(CF.NEW['h2set']), help='new：train_units.json（训练录像单元表）')
    ap.add_argument('--hdtf_attr', default=str(CF.NEW['hdtf_attr']), help='G-FEAT 里 HDTF 训练池的三轴形态量表②（只作参照）')
    ap.add_argument('--out', required=True, help='输出 pkl（旁边写同名 .json）；已存在则拒绝覆盖')
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'], help='编码器前向的设备：cuda = 生产（bf16 autocast，同步骤 7）；cpu = 只给冒烟用（fp32，产物不进下游，只为核对打开文件集合）')
    A = ap.parse_args()
    out = Path(A.out); out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or out.with_suffix('.json').exists(): raise SystemExit(f'refusing to overwrite {out}')
    from gauhead import common as CM
    smoke_cpu = A.device == 'cpu'
    if smoke_cpu: assert '/smoke' in str(out), '--device cpu is for the smoke run only (output under a smoke directory)'
    import torch
    from scipy.signal import butter, sosfiltfilt
    SRC = Path(A.src); TAB = SRC / 'beat/BEAT_TAB.npz'; BFS = SRC / 'beatfull'
    pass
    from gtlib.metrics import r73_lib as L73; from gtlib.ob import os_common as OC; from gtlib.metrics import segtok as SGT                                   # noqa: E401
    AFF = OC.CATS.index('AFF')
    from gtlib.s3 import s1_data as S1D; from gtlib.s3 import s3_prep as P3p; from gtlib.s3 import s3r_prep as P3R                                  # noqa: E401
    from gtlib.sg import vq_model as VM
    from gtlib.hdtf import r30h_data as HDX
    from gauhead9 import hdtf as H9
    if A.mode == 'new':
        from gtlib.r80 import r80_model as M80                                              # SGK2N：语音支路输入宽度 142
    SM = VM.SM; DEV = A.device
    if not smoke_cpu: assert torch.cuda.is_available(), 'encoder forward runs on the GPU (bf16 autocast, as step 7)'
    CA = J / 'ob_base_r1/cache'; R16 = J / 'r16_pretrain'
    META = pickle.load(open(CA / 'meta.pkl', 'rb')); PCA = np.load(J / 'csv/s3_hubpca.npz'); PCA = (PCA['mu'], PCA['sd'], PCA['V'])
    if A.mode == 'legacy': REF = np.load(R16 / 'out' / CF.FN('ob_ref'))                           # 158 列
    else: REF = np.load(A.ctx_ref)                                                          # (i) ref142（r80_b4g.py:44,118）
    SOS_APEX = butter(4, 3.125, fs=25, output='sos')
    CI = {c: i for i, c in enumerate(OC.CATS)}; FLAGS = ('NEG', 'NUM', 'SELF', 'WE')
    rec_io = dict(items=[])
    if A.mode == 'legacy':
        RT30 = CF.RT / 'r30_hdtf'; BINFO = json.load(open(RT30 / 'b4' / CF.FN('ab_index')))['scalars']; H2 = Path(H9.ORIG_H2SET)
    else:
        H2 = H9.install_hdtf(HDX, 'redirect', A.hdtf_shards, A.h2set, rec_io); BINFO = json.load(open(Path(A.hdtf_shards).parent / CF.FN('ab_index')))['scalars']

    def recordings():
        """recording selection (40 recordings, |lag_voiced| <= 5)"""
        sync = {r['rec']: r for r in json.load(open(J / 'r77_pitchdiag/out/R77_ADD1_BEAT.json'))['a3_sync_and_time_course']['sync_summary']['per_recording']}
        metas = [json.load(open(p)) for p in sorted(glob.glob(str(L73.CONV / '*.json')))]; use = [m for m in metas if m.get('ok') and m.get('len_ok')]
        assert len(metas) == 182 and len(use) == 106
        use = [m for m in use if abs(int(sync[m['rec']]['lag_voiced'])) <= LAGMAX]; assert len(use) == 40, len(use)
        return [m['rec'] for m in use]

    def raw_path(rec, ext): return L73.RAW / rec.split('_')[0] / f'{rec}.{ext}'

    def words_of(rec):
        """word list (ok_token, normalisable), with the 'of course' AFF clearing"""
        z = np.load(L73.CONV / f'{rec}.npz', allow_pickle=False)
        W = [(float(a), float(b), str(t)) for a, b, t in zip(z['w_on'], z['w_off'], z['w_text']) if L73.ok_token(str(t)) and OC.norm(str(t))]
        raw = [w[2] for w in W]; toks, Cc, _, _, _ = OC.tag_words(raw); toks = list(toks); Cc = np.asarray(Cc, bool).copy()
        for i in range(len(W) - 1):
            if toks[i] == 'of' and toks[i + 1] == 'course': Cc[i, AFF] = False; Cc[i + 1, AFF] = False
        return W, raw, toks, Cc, np.asarray(z['rot_chest'], np.float64)

    def tr_chest(bvh_path):
        """Spine3-local part only (statements copied)"""
        offsets = []; joints = []
        with open(bvh_path, 'r', errors='replace') as f:
            for line in f:
                s = line.strip()
                if s.startswith(('ROOT', 'JOINT')): joints.append(s.split()[1])
                elif s.startswith('OFFSET'): offsets.append([float(x) for x in s.split()[1:4]])
                elif s.startswith('MOTION'): break
            _ = f.readline(); l_ft = f.readline(); ft = float(l_ft.split()[2])
            Mx = np.array([l.split(None, 27)[:27] for l in f if l.strip()], dtype=np.float64)
        assert tuple(joints[:9]) == ('Hips', 'Spine', 'Spine1', 'Spine2', 'Spine3', 'Neck', 'Neck1', 'Head', 'HeadEnd'), joints[:9]
        off9 = np.asarray(offsets[:9], np.float64); head_scale = max(2.0 * float(np.linalg.norm(off9[8])), 1e-6)
        R = [L73.euler_xyz(Mx[:, 3 + 3 * j: 6 + 3 * j]) for j in range(8)]
        R5 = R[5]; R56 = R5 @ R[6]; R567 = R56 @ R[7]
        p_chest = (off9[5][None, :] + np.einsum('nij,j->ni', R5, off9[6]) + np.einsum('nij,j->ni', R56, off9[7]) + 0.5 * np.einsum('nij,j->ni', R567, off9[8]))
        return L73.resample25((p_chest - p_chest.mean(0)) / head_scale, ft), head_scale

    def tokens(sg):
        cen, thr, pm, pv, EDGES = META['cen'], META['thr'], META['pm'], META['pv'], META['edges']
        for g in sg:
            if g is None: continue
            dd = g['d'][:, :3]; aa = np.linalg.norm(dd, axis=1); u = dd / np.maximum(aa, 1e-9)[:, None]
            g['dir'] = np.where(aa < thr, 0, 1 + np.argmax(u @ cen.T, 1)); g['bk'] = np.searchsorted(EDGES, g['dur'], side='right')
            g['fine'] = np.concatenate([g['d'], (g['prof'] - pm) @ pv.T, np.log(g['dur'])[:, None]], 1).astype(np.float32)

    def chain(S1, S2, takes, hubdir, evdir):
        fr = P3p.frames_for(S1, hubdir=hubdir, pca=PCA); sg = P3p.segs_for(S1, S2, fr, takes); tokens(sg)
        P3R.augment(fr, sg, S1, S2, evdir)
        for f, g in zip(fr, sg):
            if g is None: continue
            n = len(f['L1']); ee = np.minimum(g['s'] + g['dur'], n - 1); g['fine'][:, 22:24] = f['pose'][ee, 6:8]
        for f, g in zip(fr, sg):
            if g is None: continue
            sp = np.r_[0, np.linalg.norm(np.diff(sosfiltfilt(SOS_APEX, f['pose'][:, :3].astype(float), axis=0), axis=0), axis=1)]
            rel = np.array([np.argmax(sp[s:s + d]) / max(1, d - 1) if d > 1 else 0.5 for s, d in zip(g['s'], g['dur'])], np.float32)
            g['fine'] = np.concatenate([g['fine'][:, :24], rel[:, None], g['fine'][:, 24:]], 1).astype(np.float32)
        return fr, sg

    def ctx_z(f, FT, QT):
        """r79_beatfull.py:160-165；new 模式 QT = 有词 1 列、REF = ref142（== r80_b4g.ctx_z 的 new 分支）"""
        a, n = f['a'], len(f['L1'])
        X = np.concatenate([np.asarray(f['hub'], np.float32), f['pa'].astype(np.float32),
                            (f['ev'].astype(np.float32) - np.asarray(META['ev_mu'], np.float32)) / np.asarray(META['ev_sd'], np.float32),
                            FT[a:a + n].astype(np.float32), QT[a:a + n]], 1)
        assert X.shape[1] == (158 if A.mode == 'legacy' else 142), X.shape
        Z = np.zeros_like(X); k = REF['ctx_keep']; Z[:, k] = (X[:, k] - REF['ctx_cm'][k]) / REF['ctx_cs'][k]; return Z.astype(np.float16)
    ENC = {}

    def encoders():
        if not ENC:
            for tag, K in [(f'C_s{s}', 0) for s in (0, 1, 2)] + [(f'VQ_c1_K8_s{s}', 8) for s in (0, 1, 2)]:
                if A.mode == 'legacy':
                    m = VM.SGK2(K=K).to(DEV); m.load_state_dict(torch.load(J / 'sg/sgk2/vq/runs' / tag / 'best.pt', map_location=DEV))
                else:
                    m = M80.SGK2N(K=K, din=142).to(DEV); m.load_state_dict(torch.load(Path(A.vq_runs) / tag / 'best.pt', map_location=DEV))   # (ii) r80_b4g.encoders
                m.eval(); ENC[tag] = m
        return ENC

    @torch.no_grad()
    def es_of(ctx_list):
        E = encoders(); ctx = torch.as_tensor(np.concatenate(ctx_list), device=DEV); nn_ = np.array([len(c) for c in ctx_list]); fs = np.r_[0, np.cumsum(nn_)[:-1]]
        span_of = np.repeat(np.arange(len(nn_)), nn_); tt = torch.as_tensor(np.arange(len(span_of)) - fs[span_of], device=DEV)
        n_t = torch.as_tensor(nn_[span_of], device=DEV); f0t = torch.as_tensor(fs[span_of], device=DEV); soff = torch.as_tensor(SM.SOFF, device=DEV)
        out_ = np.zeros((len(span_of), 192), np.float16)
        for g, tag in enumerate([f'VQ_c1_K8_s{s}' for s in (0, 1, 2)]):
            m = E[tag]
            for a in range(0, len(span_of), 4096):
                r = torch.arange(a, min(a + 4096, len(span_of)), device=DEV); t = tt[r, None]; n = n_t[r, None]; f0 = f0t[r, None]
                pos = t + soff[None]; valid = (pos >= 0) & (pos < n)
                x = ctx[f0 + pos.clamp(min=0).minimum(n - 1)].float().clamp(-SM.CLAMP, SM.CLAMP) * valid[..., None]
                with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=VM.AMP and x.device.type == 'cuda'): s = m.sp(x, ~valid)   # bf16 on CUDA only (as before)
                out_[a:a + len(r), 64 * g:64 * (g + 1)] = torch.nn.functional.normalize(s.float(), dim=-1).cpu().numpy().astype(np.float16)
        return [out_[fs[i]:fs[i] + nn_[i]] for i in range(len(nn_))]

    class Base:
        def __init__(self, info):
            self.sd_p = torch.as_tensor(np.asarray(info['sd_p'], np.float32), device=DEV); self.sd_v = torch.as_tensor(np.asarray(info['sd_v'], np.float32), device=DEV)
            self.ld_mu, self.ld_sd = float(info['ld_mu']), float(info['ld_sd']); self.kk = torch.arange(SM.KMAX, device=DEV)

    class RawTables(SM.Tables):
        def __init__(self, rf, t, dur, fs, n, base):
            self.dev = DEV; g = lambda x: torch.as_tensor(np.asarray(x, np.int64), device=DEV)
            self.rf = torch.as_tensor(np.asarray(rf, np.float32), device=DEV); self.t, self.dur, self.fs, self.n = g(t), g(dur), g(fs), g(n)
            self.sd_p, self.sd_v, self.ld_mu, self.ld_sd, self.kk = base.sd_p, base.sd_v, base.ld_mu, base.ld_sd, base.kk
    CEN_FILE = (J / 'sg/p2b/coarse/codes' / CF.FN('k4_centroids')) if A.mode == 'legacy' else Path(A.centroids)
    CEN = np.load(CEN_FILE)['r0_centroids'].astype(np.float64)

    @torch.no_grad()
    def k4_em(T, N):
        E = encoders(); MC = np.zeros((N, 192), np.float32); EM = np.zeros((N, 192), np.float32)
        for g in range(3):
            for a in range(0, N, 2048):
                idx = torch.arange(a, min(a + 2048, N), device=DEV)
                MC[a:a + len(idx), 64 * g:64 * (g + 1)] = E[f'C_s{g}'].em(T, idx).cpu().numpy()
                EM[a:a + len(idx), 64 * g:64 * (g + 1)] = E[f'VQ_c1_K8_s{g}'].em(T, idx).cpu().numpy()
        X = np.concatenate([MC[:, 64 * g:64 * (g + 1)] / np.linalg.norm(MC[:, 64 * g:64 * (g + 1)], axis=1, keepdims=True) for g in range(3)], 1).astype(np.float64)
        k4 = np.argmin(((X[:, None, :] - CEN[None]) ** 2).sum(-1), 1)
        EMn = np.concatenate([EM[:, 64 * g:64 * (g + 1)] / np.linalg.norm(EM[:, 64 * g:64 * (g + 1)], axis=1, keepdims=True) for g in range(3)], 1).astype(np.float32)
        return k4.astype(np.int64), EMn

    from gtlib.ob import pat

    def axis_attrs(rot, starts, durs):                                                       # == r75_attr.axis_attrs (A only)
        rot = np.asarray(rot, np.float64); n = len(rot); lp = pat.lowpass(rot); v2 = np.diff(lp, axis=0, prepend=lp[:1]) ** 2; Aa = np.full((len(starts), 3), np.nan)
        for k in range(len(starts)):
            s = int(starts[k]); e = s + int(durs[k]); ee = min(e, n - 1); assert 0 <= s < ee, (s, e, n)
            w = v2[s + 1:ee + 1]; Aa[k] = np.log(np.sqrt(w.mean(0)) * FPS + 1.0)
        return Aa

    tab = np.load(TAB); recn = [str(x) for x in tab['rec_names']]; spkn = [str(x) for x in tab['spk_names']]
    PM_ = np.asarray(tab['P_fill'], np.float64); assert recn == recordings()

    # ---------------- HDTF training pool (hdtf30) reference: tr sd, segment-delta correlations, G-FEAT statistics
    h2 = json.load(open(H2)); stab = h2['s_table']['table']
    sp, inf, man_ = HDX.load_hdtf('AB'); HDX.check_units_table(h2, man_); HS = [x for x in sp if x['role'] == 'tr' and x['rec'] in stab]; del sp
    dvs = np.concatenate([x['frames']['pose'][x['segs']['s']] - x['frames']['L1'][x['segs']['s']] - x['off'] for x in HS]); dev_sd = dvs.std(0)
    trc = np.concatenate([x['frames']['pose'][:, 3:6] - x['frames']['pose'][:, 3:6].mean(0) for x in HS]); H_TRSD = trc.std(0); del trc
    dH = np.concatenate([x['segs']['d'][:, :6] for x in HS]); CH = np.corrcoef(dH.T)[:3, 3:]
    CHrr = np.corrcoef(dH[:, :3].T)                                                         # 符号核对：HDTF 段级位移的转动 3×3 相关（新增，只读）
    log('HDTF pool spans', len(HS), 'tr sd', H_TRSD, 'dev_sd', dev_sd.round(3))

    # ---------------- BEAT S1（float wav 用副本 wav16，不重写）
    recs = recordings(); S1 = []; Wd = {}; trs = {}; hsc = {}; AUDIO_SHORT = {}; RC64 = {}; FLOAT_WAV = []
    import soundfile as _sf
    for rec in recs:
        W, raw, toks, Cc, rc = words_of(rec); tr, hs = tr_chest(raw_path(rec, 'bvh')); assert len(tr) == len(rc), (rec, len(tr), len(rc))
        wv = raw_path(rec, 'wav'); _i = _sf.info(str(wv))
        if _i.subtype != 'PCM_16':                                                          # r79 code v2：float BEAT wav -> PCM16 副本
            wv = BFS / 'wav16' / f'{rec}.wav'; assert wv.exists(), wv; FLOAT_WAV.append(rec)
        e, v, o = S1D.audio_inputs(wv, BFS / 'asr' / f'{rec}.json'); n = len(rc); hub = np.load(BFS / 'hub_full' / f'{rec}.npy', mmap_mode='r'); assert len(hub) == n
        short = n - len(e); assert short <= 25, (rec, len(e), n); AUDIO_SHORT[rec] = int(max(short, 0))
        if short > 0: e, v, o = np.r_[e, np.repeat(e[-1:], short)], np.r_[v, np.repeat(v[-1:], short)], np.r_[o, np.repeat(o[-1:], short)]   # <= 1 s short: repeat the last frame
        Wd[rec] = (W, raw, toks, Cc); trs[rec] = tr; hsc[rec] = hs; RC64[rec] = rc
        S1.append(dict(unit=rec, a=0, b=n, rot=rc.astype(np.float32), tr=None, env=e[:n], vad=v[:n], onset=o[:n]))
    spk_of = {r: '_'.join(r.split('_')[:2]) for r in recs}; scale = {}
    for s in spkn:
        T_ = np.concatenate([trs[r] for r in recs if spk_of[r] == s]); scale[s] = H_TRSD / T_.std(0)
    for s1 in S1: s1['tr'] = (trs[s1['unit']] * scale[spk_of[s1['unit']]]).astype(np.float32)
    takes = []; segs0 = {}
    for s1 in S1:
        segs, _ = SGT.segments({'rot': RC64[s1["unit"]]}); st = np.array([a for a, _ in segs]); du = np.array([b - a for a, b in segs])
        takes.append(dict(unit=s1['unit'], off=0, start=st, dur=du)); segs0[s1['unit']] = (st, du)

    def seg_d(s1, st, du):
        n = len(s1['rot']); en = np.minimum(st + du, n); ok = st < n - 1; P = np.concatenate([s1['rot'], s1['tr']], 1).astype(float); ee = np.minimum(en[ok], n - 1)
        return P[ee] - P[st[ok]]
    dB = np.concatenate([seg_d(s1, *segs0[s1['unit']]) for s1 in S1]); CB = np.corrcoef(dB.T)[:3, 3:]; flip = np.ones(3)
    CBrr = np.corrcoef(dB[:, :3].T)
    for t in range(3):
        r = int(np.argmax(np.abs(CH[:, t])))
        if abs(CH[r, t]) >= 0.1 and np.sign(CB[r, t]) != np.sign(CH[r, t]): flip[t] = -1.0
    for s1 in S1: s1['tr'] = (s1['tr'] * flip).astype(np.float32)
    log('corr HDTF', CH.round(3).tolist(), 'BEAT', CB.round(3).tolist(), 'flip', flip)

    # ---------------- chain (S2 = None everywhere: the no-face branch)
    S2 = [None] * len(S1)
    fr, sg = chain(copy.deepcopy(S1), S2, takes, BFS / 'hub_full', BFS / 'events')
    assert all(g is not None for g in sg) and all(not f['has_au'] for f in fr)
    ctxs = []; sems = []
    for f, s1 in zip(fr, S1):
        rec = f['unit']; W, raw, toks, Cc = Wd[rec]; n = len(f['L1']); L = max([n] + [int(round(w[1] * FPS)) + 1 for w in W])
        FT = np.zeros((L, 4), np.uint8); QT = np.zeros((L, 17 if A.mode == 'legacy' else 1), np.float32)
        for i, w in enumerate(W):                                                         # == unit_ctx_tracks (prob 1.0 >= 0.5); legacy QT[:, :16] = 0; new = presence column only
            if not toks[i]: continue
            s = int(round(w[0] * FPS)); e = max(int(round(w[1] * FPS)), s + 1)
            for k, c in enumerate(FLAGS):
                if Cc[i, CI[c]]: FT[max(s, 0):min(e, L), k] = 1
            QT[max(s, 0):min(e, L), -1] = 1.0
        ctxs.append(ctx_z(f, FT, QT))
        S = np.zeros((n, 41), np.float32); tb = [bool(x) for x in toks]; on = np.array([w[0] for w in W]); off = np.array([w[1] for w in W])
        for i in range(len(W)):                                                            # semantic frames
            if not tb[i]: continue
            s = int(round(on[i] * FPS)); eL = max(int(round((off[i] + LAG) * FPS)), s + 1); eD = max(int(round(off[i] * FPS)), s + 1)
            s_, eL_, eD_ = max(0, min(n, s)), max(0, min(n, eL)), max(0, min(n, eD))
            S[s_:eL_, :17] = np.maximum(S[s_:eL_, :17], Cc[i].astype(np.float32)); S[s_:eD_, 40] = 1.0
        for a_, b_, r in sentences(raw, on, off, tb):
            f0 = int(round(on[a_] * FPS)); f1 = max(int(round((off[b_] + LAG) * FPS)), f0 + 1); f0, f1 = max(0, min(n, f0)), max(0, min(n, f1))
            S[f0:f1, 39] = 1.0
            if A.mode == 'legacy': S[f0:f1, 33:39] = PM_.astype(np.float32)               # (iii) new 模式不写 P（17:39 全 0）
        sems.append(S.astype(np.float16))
    ess = es_of(ctxs)
    nn_ = np.array([len(f['L1']) for f in fr]); fs = np.r_[0, np.cumsum(nn_)[:-1]]
    rf = np.concatenate([f['pose'][:, :3] for f in fr]); T_ = np.concatenate([g['s'] for g in sg]); Du = np.concatenate([g['dur'] for g in sg])
    FS = np.concatenate([np.full(len(g['s']), fs[j]) for j, g in enumerate(sg)]); NN = np.concatenate([np.full(len(g['s']), nn_[j]) for j, g in enumerate(sg)])
    tabx = RawTables(rf, T_, Du, FS, NN, Base(BINFO)); k4, em = k4_em(tabx, len(T_)); del tabx
    if not smoke_cpu: torch.cuda.empty_cache()
    spans = []; o = 0; cnt = Counter()
    for j, (f, g) in enumerate(zip(fr, sg)):
        rec = f['unit']; ri = recn.index(rec); si = spkn.index(spk_of[rec]); ns = len(g['s'])
        Aa = axis_attrs(f['pose'][:, :3], g['s'], g['dur']); ok = np.isfinite(Aa).all(1)
        Z = np.where(ok[:, None], (np.nan_to_num(Aa) - np.asarray(tab['spk_mu'][si])) / np.asarray(tab['spk_sd'][si]), 0.0)
        kind = np.full(ns, -1, np.int8); wt = np.zeros(ns); pos = {int(s): k for k, s in enumerate(g['s'])}
        for r_ in np.flatnonzero(np.asarray(tab['rec']) == ri):
            k = pos[int(tab['start'][r_])]; kind[k] = int(tab['kind'][r_]); wt[k] = float(tab['w'][r_])
            assert np.allclose(Z[k, :2], tab['y'][r_], atol=1e-3), (rec, k, Z[k, :2], tab['y'][r_])
        cnt['tab_rows'] += int((kind >= 0).sum()); cnt['tab_rows_seg_lt15'] += int(((kind >= 0) & (np.arange(ns) < 15)).sum())
        frames = dict(pose=f['pose'].astype(np.float32), L1=f['L1'].astype(np.float32), x=f['x'].astype(np.float32), pa=f['pa'].astype(np.float32),
                      hub=np.asarray(f['hub'], np.float16), ev=f['ev'].astype(np.float32), es=ess[j], sem=sems[j])
        segs = {k: np.asarray(g[k]) for k in ('s', 'dur', 'dir', 'bk', 'blink', 'brel', 'fine', 'prof', 'd')}
        spans.append(dict(unit=rec, person=spk_of[rec], a=0, n=int(len(f['L1'])), nseg=int(ns), role='beat', off=f['off'].astype(np.float32), has_au=bool(f['has_au']),
                          frames=frames, segs=segs, k4=k4[o:o + ns], em=em[o:o + ns], attZ=Z.astype(np.float64), att_ok=ok, attA=Aa, kind=kind, w=wt))
        o += ns
    assert o == len(k4) and cnt['tab_rows'] == len(tab['kind'])
    tabp = str(CF.RT / 'r79_beataff/beat/BEAT_TAB.npz')                     # r79 记录的表路径（只作字段值，不打开）
    pickle.dump(dict(spans=spans, tab=tabp, tab_md5=fmd5(TAB), tr_scale={s: scale[s].tolist() for s in spkn}, tr_flip=flip.tolist(), H_tr_sd=H_TRSD.tolist(),
                     corr_hdtf=CH.tolist(), corr_beat=CB.tolist(), head_scale=hsc, audio_short=AUDIO_SHORT, float_wav=FLOAT_WAV, note='r79 ADD1 BEAT full inputs (S2 None)'), open(out, 'wb'))
    log('BEATFULL', A.mode, out, fmd5(out), dict(cnt))

    # ---------------- G-FEAT（参照 = 本进程的 HDTF 训练池）
    def stats(rows_iter):
        s1 = None; s2 = None; n = 0
        for X in rows_iter:
            X = np.asarray(X, np.float64); s1 = X.sum(0) if s1 is None else s1 + X.sum(0); s2 = (X ** 2).sum(0) if s2 is None else s2 + (X ** 2).sum(0); n += len(X)
        m = s1 / n; return m, np.sqrt(np.maximum(s2 / n - m ** 2, 0)), n
    evn = lambda x: (x['frames']['ev'] - np.asarray(META['ev_mu'])) / np.asarray(META['ev_sd'])
    fmu, fsd = np.asarray(META['fmu']), np.asarray(META['fsd'])
    Q = dict(pose=lambda x: x['frames']['pose'], L1=lambda x: x['frames']['L1'], x=lambda x: x['frames']['x'], pa=lambda x: x['frames']['pa'], ev=evn,
             hub=lambda x: x['frames']['hub'], es=lambda x: x['frames']['es'], sem=lambda x: x['frames']['sem'],
             dev=lambda x: (x['frames']['pose'][x['segs']['s']] - x['frames']['L1'][x['segs']['s']] - x['off']) / dev_sd,
             fine=lambda x: (x['segs']['fine'] - fmu) / fsd)
    _hA = np.load(A.hdtf_attr); _ix = {str(k): i for i, k in enumerate(_hA['keys'])}
    _sl = lambda x: slice(int(_hA['off'][_ix[f"{x['person']}|{x['unit']}|{int(x['a'])}"]]), int(_hA['off'][_ix[f"{x['person']}|{x['unit']}|{int(x['a'])}"] + 1]))
    _hZ = [np.asarray(_hA['Z'][_sl(x)])[np.asarray(_hA['ok'][_sl(x)], bool)] for x in HS]
    gf = dict(gate='G-FEAT80' if A.mode == 'new' else 'G-FEAT(legacy)', rule='|mean_BEAT - mean_HDTF| > 3 sd_HDTF listed; every listed dim must be an ADD1 fill item or explained (r79 ADD1 sec. 3)',
              quantities={}, flagged=[])
    Q['attZ'] = None
    for k, fn in Q.items():
        if k == 'attZ': mH, sH, nH = stats(iter(_hZ)); mB, sB, nB = stats(np.asarray(x['attZ'])[np.asarray(x['att_ok'], bool)] for x in spans)
        else: mH, sH, nH = stats(fn(x) for x in HS); mB, sB, nB = stats(fn(x) for x in spans)
        zz = np.abs(mB - mH) / np.maximum(sH, 1e-9)
        gf['quantities'][k] = dict(n_hdtf=nH, n_beat=nB, mean_hdtf=mH.tolist(), sd_hdtf=sH.tolist(), mean_beat=mB.tolist(), sd_beat=sB.tolist(), shift_in_sd=zz.tolist(),
                                   max_shift=float(zz.max()), sd_ratio_median=float(np.median(sB / np.maximum(sH, 1e-9))))
        for d in np.flatnonzero(zz > 3): gf['flagged'].append(dict(q=k, dim=int(d), shift_sd=float(zz[d]), mean_hdtf=float(mH[d]), sd_hdtf=float(sH[d]), mean_beat=float(mB[d]), sd_beat=float(sB[d])))
    cat = lambda key, K, src: np.bincount(np.concatenate([np.asarray(key(x)) for x in src]).astype(int), minlength=K) / sum(len(key(x)) for x in src)
    for nm, key, K in (('dir', lambda x: x['segs']['dir'], 7), ('bk', lambda x: x['segs']['bk'], 5), ('blink', lambda x: x['segs']['blink'], 2), ('k4', lambda x: x['k4'], 4)):
        gf['quantities'][nm] = dict(hdtf=cat(key, K, HS).tolist(), beat=cat(key, K, spans).tolist())
    gf['tr'] = dict(H_tr_sd=H_TRSD.tolist(), scale={s: scale[s].tolist() for s in spkn}, corr_hdtf=CH.tolist(), corr_beat=CB.tolist(), flip=flip.tolist())
    # ---------------- 符号核对的数据
    gsign = dict(rule='pitch-vs-vertical-translation corr (CH[0,1] vs CB[0,1], before the tr flips) and yaw-vs-roll corr of segment deltas must have the same sign in HDTF and BEAT; '
                      'a whole-head left-right mirror (yaw and roll both negated) is not identifiable from these correlations',
                 hdtf=dict(pitch_vs_try=float(CH[0, 1]), yaw_vs_roll=float(CHrr[1, 2]), rot_corr=CHrr.tolist()),
                 beat=dict(pitch_vs_try=float(CB[0, 1]), yaw_vs_roll=float(CBrr[1, 2]), rot_corr=CBrr.tolist()), n_hdtf=int(len(dH)), n_beat=int(len(dB)))
    aff_rank = Counter()
    for s in spans:
        k = np.asarray(s['kind']); aff_rank[s['person']] += int(((k == 1) & (np.arange(len(k)) >= 15)).sum())
    rank = sorted(aff_rank.items(), key=lambda x: (-x[1], x[0]))
    info = dict(kind='r80_beatfull80' if A.mode == 'new' else 'r80_beatfull_legacy', mode=A.mode, out=str(out), out_md5=fmd5(out), G_FEAT=gf, G_BEATSIGN_data=gsign,
                aff_windows_rank=rank, n_speakers=len(spkn), speakers=spkn, hdtf_index_md5=inf['index_md5'], h2set=str(H2), h2set_md5=fmd5(H2), hdtf_redirect=rec_io,
                encoders=(dict(runs=str(A.vq_runs), md5={t: fmd5(Path(A.vq_runs) / t / 'best.pt') for t in ENC}) if A.mode == 'new' else 'legacy sg/sgk2/vq/runs'),
                centroids=dict(file=str(CEN_FILE), md5=fmd5(CEN_FILE)), ctx_ref=(dict(file=A.ctx_ref, md5=fmd5(A.ctx_ref)) if A.mode == 'new' else 'OB_REF 158 (legacy)'),
                src=str(SRC), src_manifest_md5=fmd5(SRC / 'MANIFEST.md5'), tab_md5=fmd5(TAB), counts=dict(cnt), float_wav=FLOAT_WAV,
                gpu_peak=(dict(max_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20, max_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20, device=torch.cuda.get_device_name(0)) if not smoke_cpu else 'cpu smoke'),
                device=A.device,
                script_md5=fmd5(Path(__file__).resolve()), t=time.strftime('%Y-%m-%dT%H:%M:%S'))
    json.dump(info, open(out.with_suffix('.json'), 'w'), indent=1, default=float)
    from gauhead.arguments import write_cfg                                                 # noqa: E402  T4：配置记录
    write_cfg(out.with_suffix('.cfg_args.json'), A)
    log('G-FEAT flagged', len(gf['flagged']), [(f['q'], f['dim'], round(f['shift_sd'], 2)) for f in gf['flagged']][:80])
    log('sign data', json.dumps(gsign)[:400]); log('aff rank', rank)


if __name__ == '__main__':
    t0 = time.time(); main(); log('done', round(time.time() - t0, 1), 's')
