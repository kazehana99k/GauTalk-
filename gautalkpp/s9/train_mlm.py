#!/usr/bin/env python3
"""掩码段预训练（MLM）的新入口：第 8 步参照说话人 MLM + 第 9 步多人 MLM。
第 8 步的版本（C80/s8/train_mlm.py）只有参照说话人一支（本文件的 --data ref）；本文件是它带 --data hdtf30 分支的新版本（不改 s8）。

--data ref    = 第 8 步版本的语句逐句照抄（split 0–6 训练、split 7 掩码目标早停；与 s8 版本逐位相同）。
--data hdtf30  原脚本 --data hdtf30（--val fold3）的语句：训练行 = HDTF AB 分片 role tr 且录像在 H2SET s_table 的片段
                 （--exclude_persons 排除本组的人），经 r30h_data.build_generic（EMT 开、形态量关）；BM / dev_sd 在这些片段上算；验证 = 参照说话人第 3 折
                 （unit_folds，FOLD_SEED 20261017），固定验证掩码。
输入：参照说话人缓存与类别表、e_m_target、es_frames、参照说话人语义帧（第 8 步 gauhead/redirect.py 改写冻结库 sg/p3/base/p3lib 的全局量）；HDTF 分片目录与 H2SET
      （gauhead9/hdtf.py；--paths original = 原脚本的常量）。
输出：<runs>/<tag>_s<seed>.pt（E3 / 第一阶段初始化用，去掉 mlm_lib.EXCLUDE 的键）、<tag>_s<seed>_full.pt、<tag>_s<seed>.json、<tag>_s<seed>.cfg_args.json。
语句出处：ref = C80/s8/train_mlm.py 第 44–147 行；hdtf30 = 原脚本 --data hdtf30 部分逐句照抄（顺序、随机数用法不变），只改：路径来自参数；json 的
      sem_frames_md5 在 redirect 时记 --ref_sem 的 md5；多写 redirect / sentinel / threads 字段与 cfg_args。subset / units_file / fixed_steps / sem_null_all /
      person 选项本链不用，不搬。
等价门：gates/run_geq9.sh mlm（--paths original 与 redirect 指回旧文件，对原脚本 --data hdtf30 同机同线程逐位）；--data ref 对 s8 版本逐位相同。"""
import sys, json, time, argparse, math, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 's8')); from gauhead import runtime as _RT; sys.path.pop(0); _RT.early_env(__file__, sys.argv[1:]) if __name__ == '__main__' else None   # T2：import numpy 之前；不给新参数时只执行无副作用的空操作
import numpy as np
HERE = Path(__file__).resolve().parent
S8 = HERE.parent / 's8'
for _p in (str(S8), str(HERE)):
    if _p not in sys.path: sys.path.insert(0, _p)
from gauhead import config as CF                                                           # noqa: E402
from gauhead.arguments import PathParams, OptimParams, AuditParams, write_cfg, check_exclude, PipelineParams, RootParams, apply_roots   # noqa: E402
from gauhead9.args9 import HdtfParams                                                      # noqa: E402

J30 = CF.J / 'r30_hdtf'
R30_CRIT_MD5 = 'b7f606a2b74731d707e8cbf10bf3cef9'
FOLD_SEED = 20261017


def main():
    ap = argparse.ArgumentParser(description='r80 第 8–9 步 MLM（mlm_pretrain.py / r40_mlm.py --data hdtf30 的参数化入口）')
    pp = PathParams(ap, lib='p3l'); op = OptimParams(ap); hp = HdtfParams(ap); au = AuditParams(ap); PipelineParams(ap); RootParams(ap, model_path=False)
    g = ap.add_argument_group('本程序')
    g.add_argument('--data', default='ref', choices=['ref', 'hdtf30'], help='ref = 参照说话人 split 0–6 / 7（S8.2）；hdtf30 = HDTF AB 训练池 + 参照说话人第 3 折验证（S9 阶段 0，r40_mlm.py）')
    g.add_argument('--tag', default='MLM', help='产物名前缀（默认 MLM）')
    g.add_argument('--seed', type=int, default=0, help='种子（torch / numpy / 掩码生成器 seed + 1301）')
    g.add_argument('--runs', required=True, help='输出目录')
    g.add_argument('--smoke', action='store_true', help='原脚本的 --smoke：1 个 epoch，中途与结尾各验证一次')
    g.add_argument('--lr', type=float, default=3e-4, help='开环（第一 / 第二阶段、MLM、微调开环）AdamW 学习率')
    g.add_argument('--lr_cl', type=float, default=1e-4, help='闭环 AdamW 学习率')
    g.add_argument('--warmup', type=int, default=300, help='线性预热步数')
    g.add_argument('--snap_dir', default='', help='hdtf30：每次验证另存一份完整状态（r40_mlm --snap_dir；不用随机数）；空 = 不存')
    A = ap.parse_args()
    _RT.check_parsed(A, __file__); _RT.apply_device(A, CF.J); apply_roots(ap, A)                      # T2：设备（载入冻结库之前）与数据根；不给新参数时只执行无副作用的空操作
    check_exclude(A)                                                                        # --data hdtf30: --exclude_persons or --no_exclude
    if A.p_null is None: A.p_null = 0.15                                                    # 原脚本默认
    if A.data == 'ref':
        if A.exclude_persons or A.snap_dir: raise SystemExit('--data ref: --exclude_persons / --snap_dir do not apply')
        return run_ref(A, pp)
    return run_hdtf30(A, pp)


# ====================================================================== --data ref：C80/s8/train_mlm.py 第 44–147 行逐句照抄
def run_ref(A, pp):
    from gauhead import common as CM, redirect as RD
    mods = CM.load_lib(A.lib); P3, C, torch, PM = mods['P3'], mods['C'], mods['torch'], mods['PM']
    from gtlib.sg import mlm_lib as ML                                                                    # noqa: E402
    redir = RD.install(pp.extract(A), C, P3, None, mods['lib_dir'])
    M, V = C.M, C.V; DEV = PM.DEV; CTX = M.CTX; CLIP = 10.0
    RUNS = Path(A.runs); RUNS.mkdir(parents=True, exist_ok=True)
    tag = f'{A.tag}_s{A.seed}'
    CM.no_clobber([RUNS / f'{tag}.pt', RUNS / f'{tag}_full.pt', RUNS / f'{tag}.json'], A.allow_overwrite)
    torch.manual_seed(A.seed); np.random.seed(A.seed)
    DS = C.data(); meta = dict(DS.meta)
    c_slot, K = P3.load_classes()
    keep = [s['j'] for s in DS.spans if s['nseg'] >= M.CTX + 1 and s['split'] in P3.FIT + (P3.SEL,)]
    tr_ids = [i for i in keep if DS.split[i] in P3.FIT]; va_ids = [i for i in keep if DS.split[i] == P3.SEL]
    assert all(DS.split[i] <= 7 for i in keep)
    fr = {i: C.frames(i, es=True) for i in keep}
    for i in keep: fr[i]['sem'] = P3.sem_span(i, 'true')
    sg = {i: DS.segs(i) for i in keep}
    if A.smoke:
        n_ep = sum(max(0, DS.spans[i]['nseg'] - M.CTX + 1) for i in tr_ids) // A.bs
        A.max_steps, A.val_every = n_ep, max(1, n_ep // 2)
    lpos = [np.log(np.concatenate([sg[i]['fine'][:, 22 + k] for i in tr_ids])) for k in range(2)]
    lpos = [l[np.isfinite(l) & (l > np.log(V.ZTH))] for l in lpos]
    BM = (np.array([l.mean() for l in lpos], np.float32), np.array([l.std() for l in lpos], np.float32))
    BM_t = (torch.as_tensor(BM[0], device=DEV), torch.as_tensor(BM[1], device=DEV))
    devs = np.concatenate([fr[i]['pose'][sg[i]['s']] - fr[i]['L1'][sg[i]['s']] - fr[i]['off'] for i in tr_ids]); dev_sd = devs.std(0)
    EMT = P3.emt()
    bank_tr = PM.BankSem([fr[i] for i in tr_ids], meta, dev_sd, es=True, sem=True); Ttr, Wtr, Htr = PM.build3(tr_ids, sg, fr, c_slot, K, meta, EMT)
    bank_va = PM.BankSem([fr[i] for i in va_ids], meta, dev_sd, es=True, sem=True); Tva, Wva, Hva = PM.build3(va_ids, sg, fr, c_slot, K, meta, EMT)
    cfg = ML.gemb_cfg(K, A.tau, A.p_null, A.p_sem)
    model = PM.make3(cfg).to(DEV); model.set_aux_seed(A.seed)
    sd_md5 = lambda m: hashlib.md5(b''.join(p.detach().cpu().numpy().tobytes() for p in m.state_dict().values())).hexdigest()
    init_md5 = sd_md5(model)
    aux = ML.make_aux(192).to(DEV)
    MV = ML.val_masks(len(Wva)).to(DEV); gen_m = torch.Generator(device='cpu').manual_seed(A.seed + ML.TRAIN_MASK_OFFSET)
    params = list(model.parameters()) + list(aux.parameters())
    names = [f'model.{n}' for n, _ in model.named_parameters()] + [f'aux.{n}' for n, _ in aux.named_parameters()]

    def grad_state():
        return {n: bool(p.grad is not None and bool(p.grad.abs().sum() > 0)) for n, p in zip(names, params)}

    @torch.no_grad()
    def val(null_all=False, sem_all=False, hide_next_ctx=False, chunk=512):
        model.eval(); aux.eval(); tot = {}; n = 0; top1 = 0.0; nce = []; etop = []
        for i in range(0, len(Wva), chunk):
            st = Wva[i:i + chunk]; mk = MV[i:i + chunk]; B = len(st)
            nw = torch.ones(B, dtype=torch.bool, device=DEV) if null_all else None; sw = torch.ones(B, dtype=torch.bool, device=DEV) if sem_all else None
            R = ML.forward(model, aux, bank_va, Tva, st, mk, BM_t, nw, sw, hide_next_ctx)
            for k, v in R['out'].items(): tot[k] = tot.get(k, 0.0) + float(v[mk].sum())
            n += int(mk.sum()); top1 += float((R['o_dir'][mk].argmax(-1) == R['dir'][mk]).sum())
            e, t = R['ehat'][mk], R['em'][mk]; nce.append(PM.infonce(e, t, R['f'][mk], model.emb_tau).cpu().numpy())
            etop.append(((e @ t.T).argmax(1) == torch.arange(len(e), device=DEV)).float().cpu().numpy())
        model.train(); aux.train(); r = {k: v / n for k, v in tot.items()}; r['total'] = sum(r.values()); r['top1_dir'] = top1 / n
        r['emb'] = float(np.concatenate(nce).mean()); r['emb_top1_chunk'] = float(np.concatenate(etop).mean()); r['objective'] = r['total'] + A.emb_w * r['emb']; r['n_masked'] = n
        return r

    res = dict(tag=tag, step='P3-BUILD-B MLM pretraining', cfg3=model.cfg3, K=K, classes=str(P3.CLASSES), classes_md5=C.fmd5(P3.CLASSES), seed=A.seed, smoke=A.smoke,
               null_p=A.p_null, sem_p=A.p_sem, emb_w=A.emb_w, tau=A.tau, nmask=list(ML.NMASK), val_mask_seed=ML.VAL_MASK_SEED, train_mask_seed=A.seed + ML.TRAIN_MASK_OFFSET,
               dev_zeroed=True, backbone_call='bb(x, causal=False)', exclude_prefixes=list(ML.EXCLUDE), init_md5=init_md5,
               n_params_model=PM.n_params(model), n_params_aux=PM.n_params(aux), n_train_spans=len(tr_ids), n_val_spans=len(va_ids), n_train_windows=int(len(Wtr)),
               n_val_windows=int(len(Wva)), val_masked_rate=float(MV.float().mean()), fit_splits=list(P3.FIT), val_split=P3.SEL, dev_sd=dev_sd.tolist(),
               brow_logmu=BM[0].tolist(), brow_logsd=BM[1].tolist(), criteria=C.CRIT,
               script_md5={'train_mlm.py': C.fmd5(Path(__file__).resolve()), 'mlm_lib.py': C.fmd5(ML.__file__)}, p3sem_md5=P3.ps_md5(),
               sem_frames_md5=RD.sem_md5(P3), emt_md5=C.fmd5(P3.EMT_FILE), Ttr_md5=Htr, Tva_md5=Hva,
               hp=dict(max_steps=A.max_steps, bs=A.bs, val_every=A.val_every, patience=A.patience, lr=A.lr, wd=0.01, warmup=A.warmup, clip=CLIP),
               redirect=redir, sentinel=RD.STATE['sentinel'])
    t0 = time.time(); gn = []; gstat = []; ever = {n: False for n in names}
    opt = torch.optim.AdamW(params, lr=A.lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / A.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, A.max_steps) / A.max_steps)))
    best, bad, step, curve, best_step = 1e9, 0, 0, [], 0; rs = np.random.RandomState(A.seed); masked_rate = []
    while step < A.max_steps and bad < A.patience:
        perm = rs.permutation(len(Wtr))
        for i in range(0, len(perm) - A.bs + 1, A.bs):
            st = Wtr[perm[i:i + A.bs]]; B = len(st); mk = ML.draw_masks(B, gen_m).to(DEV); masked_rate.append(float(mk.float().mean()))
            nw = torch.rand(B, device=DEV) < A.p_null; sw = torch.rand(B, device=DEV, generator=model.aux()) < A.p_sem
            R = ML.forward(model, aux, bank_tr, Ttr, st, mk, BM_t, nw, sw)
            obj, _, _ = ML.loss(R, mk, A.emb_w, model.emb_tau)
            opt.zero_grad(set_to_none=True); obj.backward(); g_ = float(torch.nn.utils.clip_grad_norm_(params, CLIP)); gn.append(g_); opt.step(); sch.step(); step += 1
            for n_, p_ in zip(names, params):
                if not ever[n_] and p_.grad is not None and bool(p_.grad.abs().sum() > 0): ever[n_] = True
            if step == 1: res['grad_step1'] = grad_state()
            if step % A.val_every == 0:
                v = val(); gg = np.array(gn[-A.val_every:]); gstat.append((step, float(np.median(gg)), float((gg > CLIP).mean()))); curve.append((step, v))
                print(step, {k: round(x, 4) for k, x in v.items()}, flush=True)
                if v['objective'] < best - 1e-4:
                    best, bad, best_step = v['objective'], 0, step; sd = model.state_dict()
                    torch.save({k: sd[k] for k in ML.init_keys(sd)}, RUNS / f'{tag}.pt'); torch.save(dict(model=sd, aux=aux.state_dict()), RUNS / f'{tag}_full.pt')
                else: bad += 1
                if bad >= A.patience or step >= A.max_steps: break
    res['grad_last'] = grad_state(); res['grad_ever'] = ever
    grp = lambda d, pre: [n for n in d if n.startswith(pre)]
    res['grad_reach_groups'] = {g_: dict(n=len(grp(ever, 'model.' + g_)), ever=float(np.mean([ever[n] for n in grp(ever, 'model.' + g_)])))
                                for g_ in ('bb.', 'e_', 'c_', 'h_bk', 'h_bl', 'h_mdn', 'h_brow', 'h_dur', 'h_blk', 'h_dir', 'E_s', 'null_sp', 'sem_enc', 'sem_null', 'Sf', 'Sc', 'Se', 'cb_', 'eh_')}
    res['grad_reach_groups']['aux'] = dict(n=len(grp(ever, 'aux.')), ever=float(np.mean([ever[n] for n in grp(ever, 'aux.')])))
    res.update(val_best=best, best_step=best_step, steps=step, curve=curve, val_at_best=[c[1] for c in curve if c[0] == best_step][0] if curve else None,
               train_masked_rate_mean=float(np.mean(masked_rate)), grad_stats=gstat, grad_median_all=float(np.median(gn)), clip_frac_all=float((np.array(gn) > CLIP).mean()),
               finite=bool(np.isfinite(gn).all() and np.isfinite(best)))
    full = torch.load(RUNS / f'{tag}_full.pt', map_location=DEV); model.load_state_dict(full['model']); aux.load_state_dict(full['aux'])
    dg = dict(full=val(), speech_null=val(null_all=True), sem_null=val(sem_all=True), next_ctx_hidden=val(hide_next_ctx=True))
    dg['class_nll_rel_increase_speech_null'] = (dg['speech_null']['dir'] - dg['full']['dir']) / dg['speech_null']['dir']
    dg['class_nll_rel_increase_sem_null'] = (dg['sem_null']['dir'] - dg['full']['dir']) / dg['sem_null']['dir']
    dg['bk_nll_change_next_ctx_hidden'] = dg['next_ctx_hidden']['bk'] - dg['full']['bk']; dg['dur_nll_change_next_ctx_hidden'] = dg['next_ctx_hidden']['dur'] - dg['full']['dur']
    res['diagnostics_at_best'] = dg
    sd = model.state_dict(); res['init_file_keys'] = ML.init_keys(sd); res['excluded_keys'] = sorted(k for k in sd if k.startswith(ML.EXCLUDE))
    res['secs'] = time.time() - t0; res['ckpt_md5'] = C.fmd5(RUNS / f'{tag}.pt'); res['full_md5'] = C.fmd5(RUNS / f'{tag}_full.pt')
    from gauhead import runtime as RTX
    res['threads'] = RTX.thread_record()
    json.dump(res, open(RUNS / f'{tag}.json', 'w'), indent=1, default=float)
    write_cfg(RUNS / f'{tag}.cfg_args.json', A, dict(redirect=redir))
    print(json.dumps({k: v for k, v in res.items() if k not in ('curve', 'dev_sd', 'grad_stats', 'Ttr_md5', 'Tva_md5', 'code_md5', 'criteria', 'grad_step1', 'grad_last', 'grad_ever',
                                                              'init_file_keys', 'excluded_keys', 'redirect')}, default=float))


# ====================================================================== --data hdtf30：原脚本语句逐句照抄
def run_hdtf30(A, pp):
    from gauhead import common as CM, redirect as RD
    from gauhead9 import hdtf as H9
    mods = CM.load_lib(A.lib); P3, C, torch, PM = mods['P3'], mods['C'], mods['torch'], mods['PM']
    from gtlib.sg import mlm_lib as ML                                                                    # noqa: E402
    pass
    redir = RD.install(pp.extract(A), C, P3, None, mods['lib_dir'])
    M, V = C.M, C.V; DEV = PM.DEV; CTX = M.CTX; CLIP = 10.0
    RUNS = Path(A.runs); RUNS.mkdir(parents=True, exist_ok=True)
    tag = f'{A.tag}_s{A.seed}'
    CM.no_clobber([RUNS / f'{tag}.pt', RUNS / f'{tag}_full.pt', RUNS / f'{tag}.json'], A.allow_overwrite)
    torch.manual_seed(A.seed); np.random.seed(A.seed)
    DS = C.data(); meta = dict(DS.meta)
    c_slot, K = P3.load_classes()

    def unit_folds(D):
        units = []
        for s in range(7):
            ids, T, vid = C.split_info(s); units += [D.spans[int(j)]['unit'] for j in ids]
        fu = np.asarray(sorted(set(units))); perm = np.random.default_rng(FOLD_SEED).permutation(len(fu))
        return {str(fu[p]): i % 4 for i, p in enumerate(perm)}

    SUBU = None
    from gtlib.hdtf import r30h_data as HD                                                                 # noqa: E402  (pure module)
    H2SET = H9.install_hdtf(HD, A.paths, A.hdtf_shards, A.h2set, redir)
    UF = unit_folds(DS); keep = [s['j'] for s in DS.spans if s['nseg'] >= M.CTX + 1 and s['split'] in P3.FIT]
    tr_ids = [i for i in keep if UF[DS.spans[i]['unit']] in (0, 1, 2) and (SUBU is None or DS.spans[i]['unit'] in SUBU)]
    va_ids = [i for i in keep if UF[DS.spans[i]['unit']] == 3]; keep = tr_ids + va_ids
    tr_ids = []; keep = list(va_ids)                                                       # --data hdtf30
    assert all(DS.split[i] <= 7 for i in keep) and not (set(tr_ids) & set(va_ids))
    VAL_IDS_MD5 = hashlib.md5(','.join(str(int(x)) for x in sorted(va_ids)).encode()).hexdigest()
    fr = {i: C.frames(i, es=True) for i in keep}
    for i in keep: fr[i]['sem'] = P3.sem_span(i, 'true')
    sg = {i: DS.segs(i) for i in keep}
    if A.smoke:
        n_ep = sum(max(0, DS.spans[i]['nseg'] - M.CTX + 1) for i in tr_ids) // A.bs
        A.max_steps, A.val_every = n_ep, max(1, n_ep // 2)
    # r34: HDTF training rows (r30 AB shards, H2SET_AB train recordings), true OFF
    _h2 = json.load(open(H2SET)); _sp, _inf, _man = HD.load_hdtf('AB'); HD.check_units_table(_h2, _man)
    _stab = _h2['s_table']['table']; EXCL = set(x for x in A.exclude_persons.split(',') if x); HROWS = [(HD.hdtf_frames(x), HD.hdtf_item(x)) for x in _sp if x['role'] == 'tr' and x['rec'] in _stab and x['person'] not in EXCL]
    _found = sorted({x['person'] for x in _sp if x['role'] == 'tr' and x['rec'] in _stab and x['person'] in EXCL})
    HINFO = dict(exclude_persons=sorted(EXCL), h2set=str(H2SET), h2set_md5=HD.fmd5(H2SET), index_md5=_inf['index_md5'], n_spans=len(HROWS), hours=round(sum(len(f['pose']) for f, _ in HROWS) / 25 / 3600, 4))
    del _sp
    if EXCL: assert set(_found) == EXCL, f'--exclude_persons not all found in the training pool: {sorted(EXCL - set(_found))}'
    SEMZ = H9.assert_sem_zero([f for f, _ in HROWS], A, 'HDTF training spans')
    lpos = [np.log(np.concatenate([it['sg']['fine'][:, 22 + k] for _, it in HROWS])) for k in range(2)]
    lpos = [l[np.isfinite(l) & (l > np.log(V.ZTH))] for l in lpos]
    BM = (np.array([l.mean() for l in lpos], np.float32), np.array([l.std() for l in lpos], np.float32))
    BM_t = (torch.as_tensor(BM[0], device=DEV), torch.as_tensor(BM[1], device=DEV))
    devs = np.concatenate([f['pose'][it['sg']['s']] - f['L1'][it['sg']['s']] - f['off'] for f, it in HROWS]); dev_sd = devs.std(0)
    EMT = P3.emt()
    bank_tr = PM.BankSem([f for f, _ in HROWS], meta, dev_sd, es=True, sem=True); Ttr, Wtr, Htr = HD.build_generic([it for _, it in HROWS], meta, K, M, C.amd5, DEV, EMT_on=True, AT_on=False)
    bank_va = PM.BankSem([fr[i] for i in va_ids], meta, dev_sd, es=True, sem=True); Tva, Wva, Hva = PM.build3(va_ids, sg, fr, c_slot, K, meta, EMT)
    cfg = ML.gemb_cfg(K, A.tau, A.p_null, A.p_sem)
    model = PM.make3(cfg).to(DEV); model.set_aux_seed(A.seed)
    sd_md5 = lambda m: hashlib.md5(b''.join(p.detach().cpu().numpy().tobytes() for p in m.state_dict().values())).hexdigest()
    init_md5 = sd_md5(model)
    aux = ML.make_aux(192).to(DEV)
    MV = ML.val_masks(len(Wva)).to(DEV); gen_m = torch.Generator(device='cpu').manual_seed(A.seed + ML.TRAIN_MASK_OFFSET)
    params = list(model.parameters()) + list(aux.parameters())
    names = [f'model.{n}' for n, _ in model.named_parameters()] + [f'aux.{n}' for n, _ in aux.named_parameters()]

    def grad_state():
        return {n: bool(p.grad is not None and bool(p.grad.abs().sum() > 0)) for n, p in zip(names, params)}

    @torch.no_grad()
    def val(null_all=False, sem_all=False, hide_next_ctx=False, chunk=512):
        model.eval(); aux.eval(); tot = {}; n = 0; top1 = 0.0; nce = []; etop = []
        for i in range(0, len(Wva), chunk):
            st = Wva[i:i + chunk]; mk = MV[i:i + chunk]; B = len(st)
            nw = torch.ones(B, dtype=torch.bool, device=DEV) if null_all else None; sw = torch.ones(B, dtype=torch.bool, device=DEV) if sem_all else None
            R = ML.forward(model, aux, bank_va, Tva, st, mk, BM_t, nw, sw, hide_next_ctx)
            for k, v in R['out'].items(): tot[k] = tot.get(k, 0.0) + float(v[mk].sum())
            n += int(mk.sum()); top1 += float((R['o_dir'][mk].argmax(-1) == R['dir'][mk]).sum())
            e, t = R['ehat'][mk], R['em'][mk]; nce.append(PM.infonce(e, t, R['f'][mk], model.emb_tau).cpu().numpy())
            etop.append(((e @ t.T).argmax(1) == torch.arange(len(e), device=DEV)).float().cpu().numpy())
        model.train(); aux.train(); r = {k: v / n for k, v in tot.items()}; r['total'] = sum(r.values()); r['top1_dir'] = top1 / n
        r['emb'] = float(np.concatenate(nce).mean()); r['emb_top1_chunk'] = float(np.concatenate(etop).mean()); r['objective'] = r['total'] + A.emb_w * r['emb']; r['n_masked'] = n
        return r

    res = dict(tag=tag, step='P3-BUILD-B MLM pretraining', cfg3=model.cfg3, K=K, classes=str(P3.CLASSES), classes_md5=C.fmd5(P3.CLASSES), seed=A.seed, smoke=A.smoke,
               null_p=A.p_null, sem_p=A.p_sem, emb_w=A.emb_w, tau=A.tau, nmask=list(ML.NMASK), val_mask_seed=ML.VAL_MASK_SEED, train_mask_seed=A.seed + ML.TRAIN_MASK_OFFSET,
               dev_zeroed=True, backbone_call='bb(x, causal=False)', exclude_prefixes=list(ML.EXCLUDE), init_md5=init_md5,
               n_params_model=PM.n_params(model), n_params_aux=PM.n_params(aux), n_train_spans=len(tr_ids), n_val_spans=len(va_ids), n_train_windows=int(len(Wtr)),
               n_val_windows=int(len(Wva)), val_masked_rate=float(MV.float().mean()), fit_splits=list(P3.FIT), val_split=P3.SEL, dev_sd=dev_sd.tolist(),
               brow_logmu=BM[0].tolist(), brow_logsd=BM[1].tolist(), criteria=C.CRIT,
               script_md5={'train_mlm.py': C.fmd5(Path(__file__).resolve()), 'mlm_lib.py': C.fmd5(ML.__file__)}, p3sem_md5=P3.ps_md5(),
               sem_frames_md5=RD.sem_md5(P3), emt_md5=C.fmd5(P3.EMT_FILE), Ttr_md5=Htr, Tva_md5=Hva,
               hp=dict(max_steps=A.max_steps, bs=A.bs, val_every=A.val_every, patience=A.patience, lr=A.lr, wd=0.01, warmup=A.warmup, clip=CLIP),
               r34=dict(data=A.data, units_file=None, units_key=None, sem_null_all=False, hdtf=HINFO, n_train_units=None,
                        script=str(Path(__file__).resolve()), script_md5=C.fmd5(__file__), plan='r34_lowdata/PLAN_zh.md 187e17a5'),
               r30=dict(subset='ALL', val='fold3', fixed_steps=0, val_ids_sorted_md5=VAL_IDS_MD5, n_train_units=0,
                        script=str(Path(__file__).resolve()), script_md5=C.fmd5(__file__), criterion='b7f606a2b74731d707e8cbf10bf3cef9'))
    res['r40'] = dict(person=None, person_pkl=None, hdtf=None, plan='r40_multiid/PLAN_zh.md 8a01e50e')
    t0 = time.time(); gn = []; gstat = []; ever = {n: False for n in names}
    opt = torch.optim.AdamW(params, lr=A.lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / A.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, A.max_steps) / A.max_steps)))
    best, bad, step, curve, best_step = 1e9, 0, 0, [], 0; rs = np.random.RandomState(A.seed); masked_rate = []
    while step < A.max_steps and bad < A.patience:
        perm = rs.permutation(len(Wtr))
        for i in range(0, len(perm) - A.bs + 1, A.bs):
            st = Wtr[perm[i:i + A.bs]]; B = len(st); mk = ML.draw_masks(B, gen_m).to(DEV); masked_rate.append(float(mk.float().mean()))
            nw = torch.rand(B, device=DEV) < A.p_null; sw = torch.rand(B, device=DEV, generator=model.aux()) < A.p_sem
            R = ML.forward(model, aux, bank_tr, Ttr, st, mk, BM_t, nw, sw)
            obj, _, _ = ML.loss(R, mk, A.emb_w, model.emb_tau)
            opt.zero_grad(set_to_none=True); obj.backward(); g = float(torch.nn.utils.clip_grad_norm_(params, CLIP)); gn.append(g); opt.step(); sch.step(); step += 1
            for n_, p_ in zip(names, params):
                if not ever[n_] and p_.grad is not None and bool(p_.grad.abs().sum() > 0): ever[n_] = True
            if step == 1: res['grad_step1'] = grad_state()
            if step % A.val_every == 0:
                v = val(); gg = np.array(gn[-A.val_every:]); gstat.append((step, float(np.median(gg)), float((gg > CLIP).mean()))); curve.append((step, v))
                print(step, {k: round(x, 4) for k, x in v.items()}, flush=True)
                if A.snap_dir: Path(A.snap_dir).mkdir(parents=True, exist_ok=True); torch.save(dict(model=model.state_dict(), aux=aux.state_dict()), Path(A.snap_dir) / f'{tag}_snap{step}.pt')
                if v['objective'] < best - 1e-4:
                    best, bad, best_step = v['objective'], 0, step; sd = model.state_dict()
                    torch.save({k: sd[k] for k in ML.init_keys(sd)}, RUNS / f'{tag}.pt'); torch.save(dict(model=sd, aux=aux.state_dict()), RUNS / f'{tag}_full.pt')
                else: bad += 1
                if bad >= A.patience or step >= A.max_steps: break
    res['grad_last'] = grad_state(); res['grad_ever'] = ever
    grp = lambda d, pre: [n for n in d if n.startswith(pre)]
    res['grad_reach_groups'] = {g_: dict(n=len(grp(ever, 'model.' + g_)), ever=float(np.mean([ever[n] for n in grp(ever, 'model.' + g_)])))
                                for g_ in ('bb.', 'e_', 'c_', 'h_bk', 'h_bl', 'h_mdn', 'h_brow', 'h_dur', 'h_blk', 'h_dir', 'E_s', 'null_sp', 'sem_enc', 'sem_null', 'Sf', 'Sc', 'Se', 'cb_', 'eh_')}
    res['grad_reach_groups']['aux'] = dict(n=len(grp(ever, 'aux.')), ever=float(np.mean([ever[n] for n in grp(ever, 'aux.')])))
    res.update(val_best=best, best_step=best_step, steps=step, curve=curve, val_at_best=([c[1] for c in curve if c[0] == best_step] or [None])[0] if curve else None,
               train_masked_rate_mean=float(np.mean(masked_rate)), grad_stats=gstat, grad_median_all=float(np.median(gn)), clip_frac_all=float((np.array(gn) > CLIP).mean()),
               finite=bool(np.isfinite(gn).all() and np.isfinite(best)))
    full = torch.load(RUNS / f'{tag}_full.pt', map_location=DEV); model.load_state_dict(full['model']); aux.load_state_dict(full['aux'])
    dg = dict(full=val(), speech_null=val(null_all=True), sem_null=val(sem_all=True), next_ctx_hidden=val(hide_next_ctx=True))
    dg['class_nll_rel_increase_speech_null'] = (dg['speech_null']['dir'] - dg['full']['dir']) / dg['speech_null']['dir']
    dg['class_nll_rel_increase_sem_null'] = (dg['sem_null']['dir'] - dg['full']['dir']) / dg['sem_null']['dir']
    dg['bk_nll_change_next_ctx_hidden'] = dg['next_ctx_hidden']['bk'] - dg['full']['bk']; dg['dur_nll_change_next_ctx_hidden'] = dg['next_ctx_hidden']['dur'] - dg['full']['dur']
    res['diagnostics_at_best'] = dg
    sd = model.state_dict(); res['init_file_keys'] = ML.init_keys(sd); res['excluded_keys'] = sorted(k for k in sd if k.startswith(ML.EXCLUDE))
    res['secs'] = time.time() - t0; res['ckpt_md5'] = C.fmd5(RUNS / f'{tag}.pt'); res['full_md5'] = C.fmd5(RUNS / f'{tag}_full.pt')
    from gauhead import runtime as RTX
    res.update(threads=RTX.thread_record(), redirect=redir, sentinel=RD.STATE['sentinel'], s9=dict(sem_zero_banks=SEMZ, lr=A.lr, warmup=A.warmup))
    json.dump(res, open(RUNS / f'{tag}.json', 'w'), indent=1, default=float)
    write_cfg(RUNS / f'{tag}.cfg_args.json', A, dict(redirect=redir))
    print(json.dumps({k: v for k, v in res.items() if k not in ('curve', 'dev_sd', 'grad_stats', 'Ttr_md5', 'Tva_md5', 'code_md5', 'criteria', 'grad_step1', 'grad_last', 'grad_ever',
                                                              'init_file_keys', 'excluded_keys', 'redirect')}, default=float))


if __name__ == '__main__':
    main()
