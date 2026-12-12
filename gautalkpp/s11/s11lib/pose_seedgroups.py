"""只用于种子子集的描述读数（met45，read_more met --seed_groups_per_arm）。

one_per_arm 是 r40_multiid/scripts/r40_pose.py（md5 385d4ca8f77005cd1c880ce88c5e936d）第 38–85 行 one() 的副本，唯一的差别：
  原函数所有臂共用一个种子组权重 u = multinomial(nseed, 1/nseed)（nseed 缺省 3）；子集臂只有 2 个种子组时，抽到不存在的第 3 组会让该臂权重全 0 → 统计量空 → sqrtm 报错。
  副本按各臂实际种子组数 k 抽 u_k = multinomial(k, 1/k)：每个复本在 w 之后、按 k 从小到大各抽一次，同组数的臂共用；w 的抽取与顺序不变；第 0 个复本 u_k 全 1。
  所有臂都是 3 组时，抽取次数与顺序与原函数（nseed=3）相同。
r40_pose 模块不动：bind(P40) 用 r40_pose 模块的全局名（L、L33、BL、B、DIST、ctx_of、np）绑定副本，不往该模块写任何名字。
"""
import types
import numpy as np


def one_per_arm(tr_sp, te_sp, arm_rot, rng):
    """tr_sp / te_sp: lists of span dicts (frames pose / pa); arm_rot: {name: (rot [M, sum T_test, 3], seed [M], src)} on the concatenated test pieces.
    Returns (R replicate dicts per arm incl. REAL, meta)."""
    rtr = [s['frames']['pose'][:, :3].astype(np.float64) for s in tr_sp]; ctr = [ctx_of(s['frames']) for s in tr_sp]
    rte = [s['frames']['pose'][:, :3].astype(np.float64) for s in te_sp]; cte = [ctx_of(s['frames']) for s in te_sp]
    thr = float(np.percentile(np.concatenate([c[:, 2] for c in ctr]), 85))
    Qs = [L.quantities(r, L.ER.euler_to_R(r)) for r in rtr]
    js_hi = np.array([np.percentile(np.concatenate([q[k] for q in Qs]), 99.5) for k in range(L.NQ)])
    scw = np.concatenate([L.win_feats(r) for r in rtr]).std(0); scw = np.where(scw > 1e-8, scw, 1.0)
    VF = sum(L.span_vec(r, c[:, 2], thr, js_hi) for r, c in zip(rtr, ctr)); kin = VF[L.LAY['kin']]
    fs = np.sqrt(np.maximum(np.diag(kin[10:].reshape(9, 9)) / kin[0] - (kin[1:10] / kin[0]) ** 2, 0)); sck = np.where(fs > 1e-8, fs, 1.0)
    REF = L.RefStats(VF, sck, scw); enc = L33.Enc(); REF33 = L33.ref_of(sum(L33.span_vec(r, c, enc) for r, c in zip(rtr, ctr)))
    o = np.r_[0, np.cumsum([len(r) for r in rte])]
    blk = [(i, slice(b * BL, (b + 1) * BL)) for i, r in enumerate(rte) for b in range(len(r) // BL)]; NBLK = len(blk)

    def vecs(rot):
        M = len(rot); A = np.zeros((M, NBLK, L.FLAT)); Bv = np.zeros((M, NBLK, L33.FLAT))
        for d in range(M):
            for b, (i, s) in enumerate(blk):
                x = rot[d, o[i]:o[i + 1]][s]; A[d, b] = L.span_vec(x, cte[i][s, 2], thr, js_hi, rte[i][s]); Bv[d, b] = L33.span_vec(x, cte[i][s], enc)
        return A, Bv
    arms = {'REAL': dict(rot=np.concatenate(rte)[None], seed=np.zeros(1, int))}
    for nm, (rot, seed, src) in arm_rot.items():
        assert rot.shape[1:] == (o[-1], 3) and np.isfinite(rot).all(), (nm, rot.shape, o[-1]); arms[nm] = dict(rot=rot, seed=seed)
    V31, V33 = {}, {}
    for nm, a in arms.items(): V31[nm], V33[nm] = vecs(a['rot'])
    names = [n for n in arms if n != 'REAL']; R = {}
    KG = {}                                                                                  # 每臂实际种子组数 k（seed 须是 0..k-1 全有）
    for nm in names:
        sd = np.asarray(arms[nm]['seed']); k = int(sd.max()) + 1; assert set(sd.tolist()) == set(range(k)), (nm, 'seed groups not 0..k-1'); KG[nm] = k
    KS = sorted(set(KG.values()))                                                            # k 从小到大

    def agg(nm, w, u):
        s = arms[nm]['seed']; ws = u[s]
        return np.einsum('d,b,dbf->f', ws, w, V31[nm]), np.einsum('d,b,dbf->f', ws, w, V33[nm])
    for rep in range(B + 1):
        w = np.ones(NBLK) if rep == 0 else rng.multinomial(NBLK, np.full(NBLK, 1 / NBLK)).astype(float)
        U = {k: (np.ones(k) if rep == 0 else rng.multinomial(k, np.full(k, 1 / k)).astype(float)) for k in KS}   # w 之后按 k 从小到大各抽一次，同组数的臂共用
        xr31, xr33 = agg('REAL', w, np.ones(1) * 1.0)
        gt = L33.ref_of(xr33); rr = {**L.read(xr31, REF), **L33.read(xr33, REF33, gt)}
        R.setdefault('REAL', []).append(rr)
        for nm in names:
            x31, x33 = agg(nm, w, U[KG[nm]]); oo = {**L.read(x31, REF), **L33.read(x33, REF33, gt)}
            d = {}
            for k, how in DIST.items():
                if k not in oo: continue
                d[k] = oo[k] if how == 'm' else (abs(oo[k] - rr[k]) if how == 'abs' else abs(np.log(oo[k])) if oo[k] and oo[k] > 0 else np.nan)
            oo['_dist'] = d; R.setdefault(nm, []).append(oo)
    meta = dict(thr_onset=thr, js_hi=js_hi.tolist(), n_ref=int(sum(len(r) for r in rtr)), n_test=int(o[-1]), n_blocks=NBLK, n_tr_pieces=len(rtr), n_te_pieces=len(rte))
    return R, names, meta


def bind(P40):
    """返回绑定到 r40_pose 模块全局名的 one_per_arm（不修改 P40 模块的名字表）"""
    assert P40.__name__.rsplit('.', 1)[-1] == 'r40_pose', P40.__name__
    return types.FunctionType(one_per_arm.__code__, vars(P40), 'one_per_arm', one_per_arm.__defaults__, one_per_arm.__closure__)
