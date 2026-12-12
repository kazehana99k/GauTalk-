#!/usr/bin/env python3
"""生成器（GenModel4，E3 配置）训练的新入口：第 8 步参照说话人旁链 + 第 9 步多人预训练 + 第 10 步逐人微调。第 8 步的版本（C80/s8/train_motion.py）只有参照说话人一支（本文件的 --data ref），本文件是它带第 9–10 步分支的新版本（不改 s8）。

--data ref（参照说话人 split 0–6 训练、split 7 早停；S8.3）：
    --stage ol / s2 / cl = 第 8 步版本的语句逐句照抄（run_ref；与 s8 版本逐位相同）。
--data hdtf30（HDTF AB 分片 role tr 且录像在 H2SET s_table 的片段训练、参照说话人第 3 折早停；S9.1）：
    --stage ol  第一阶段 = 原脚本 --mode ol --data hdtf30 --val fold3（--init MLM，部分载入，ss_ramp 250）
    --stage s2  第二阶段 = 原脚本 --freeze stage2（--init 第一阶段最好点 --init_full；方案定 --ss_ramp 0）；
                加 --beat 时 = 原脚本 --beatfull 的 BEAT 项（语句抄进本文件，不 import r79 目录）
    --stage cl  闭环 = 原脚本 --mode cl（1500 步，起点 = --init；原脚本固定读 <runs>/<arm>_ol_s<seed>.pt）；加 --beat 同上
--data person：
    --stage ft_ol  = 原脚本 --mode ol --data person --freeze heads（--ss_ramp 0 时记录 r66 T1）
    --stage ft_cl  = 原脚本 --mode cl（--cl_eval = r66 T2）
    --freeze_attr_path / --drop_attr_losses 原脚本的两个开关（默认关；关时每条语句是 r66 / r40 的语句）
输入：参照说话人缓存（经冻结库 C.data()）、类别表、e_m_target、es_frames、参照说话人语义帧、形态量表①（参照说话人第 3 折 / split 7 验证用）——经第 8 步
      gauhead/redirect.py 改写冻结库 sg/p4/build/p4lib 的模块全局量；HDTF 分片目录与 H2SET、HDTF 形态量表②、逐人分片与逐人形态量表③——经
      gauhead9/hdtf.py（--paths original = 原脚本，一个全局量都不改）。
输出：<runs>/<arm>_<out_tag>_s<seed>.{pt,json}、<...>.cfg_args.json；多人 / 逐人闭环另存每 250 步的 <tag>_step<k>.{pt,json}（r40 语句）；已存在则拒绝覆盖。
语句出处：hdtf30 / person 的数据、模型、损失、日程、早停、闭环、json 字段同原脚本（不带 --beatfull 时的语句）
      加 r66 的 T1 / T2 与 r82 的两个开关，逐句照抄、顺序与随机数用法不变；改动只有：路径来自参数；闭环与逐人
      开环的起点由 --init 给出（cl 的 cfg 取 --init 旁边的 json）；json 的 sem_frames_md5 在 redirect 时记 --ref_sem 的 md5；BEAT 项按设计 加了
      --beat_aff_mult（5 -> 2）、--beat_holdout（留出说话人不进训练窗口，留出人上的量另用私有随机数流记录）；--record_batches 记 HDTF 批次下标 md5
      （G-BEATISO，不用随机数）；多写 redirect / sentinel / threads / s9 字段与 cfg_args。lora、sem_null_all、subset、fixed_ol_steps 等本链不用的选项不搬。
等价门：gates/run_geq9.sh（--paths original 与 --paths redirect 且指回旧文件，对原脚本同机同线程逐位）。"""
import sys, os, json, time, argparse, math, hashlib, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 's8')); from gauhead import runtime as _RT; sys.path.pop(0); _RT.early_env(__file__, sys.argv[1:]) if __name__ == '__main__' else None   # T2：import numpy 之前；不给新参数时只执行无副作用的空操作
import numpy as np
HERE = Path(__file__).resolve().parent
S8 = HERE.parent / 's8'
for _p in (str(S8), str(HERE)):
    if _p not in sys.path: sys.path.insert(0, _p)
from gauhead import config as CF                                                           # noqa: E402  (第 8 步包，只读引用)
from gauhead.arguments import PathParams, OptimParams, ModelParams, AuditParams, write_cfg, check_exclude, PipelineParams, RootParams, apply_roots   # noqa: E402
from gauhead9.args9 import HdtfParams, StageParams9, BeatParams                            # noqa: E402

TRAIN2_PREFIX = ('sem_enc.', 'sem_null', 'Sc.', 'Sf.', 'Se.', 'Sa.', 'saux.', 'Wa.', 'Wg.', 'Pa.', 'Wg2.', 'h_att.', 'a_in.', 'Pe.')
FROZEN_PREFIX = ('bb.', 'e_dir.', 'e_bk.', 'e_bl.', 'e_fine.', 'e_state.', 'e_hub.', 'E_s.', 'null_sp', 'sem_enc.', 'sem_null', 'Sc.', 'Sf.', 'Se.')
ATTR_PATH_PREFIX = ('h_att.', 'a_in.', 'Pe.', 'Sa.', 'saux.', 'Wa.', 'Wg.', 'Pa.', 'Wg2.')
J30 = CF.J / 'r30_hdtf'
R30_CRIT_MD5 = 'b7f606a2b74731d707e8cbf10bf3cef9'
FOLD_SEED = 20261017
STAGE_MODE = dict(ol='ol', s2='ol', cl='cl', ft_ol='ol', ft_cl='cl')
AUTO_FREEZE = dict(ol='none', s2='stage2', cl='none', ft_ol='heads', ft_cl='heads')


def main():
    ap = argparse.ArgumentParser(description='r80 第 8–10 步生成器训练（p4_train / r40_train / r75_train2 / r79_train4 / r66_train / r82_train 的参数化入口）')
    pp = PathParams(ap, lib='p4l'); op = OptimParams(ap); mp = ModelParams(ap); sp = StageParams9(ap); hp = HdtfParams(ap); bp = BeatParams(ap); au = AuditParams(ap); PipelineParams(ap); RootParams(ap)
    g = ap.add_argument_group('本程序')
    g.add_argument('--data', default='ref', choices=['ref', 'hdtf30', 'person'], help='ref = 参照说话人 split 0–6 / 7（S8.3）；hdtf30 = HDTF AB 训练池 + 参照说话人第 3 折验证（S9）；person = 一人 ft_tr / ft_va（S10）')
    g.add_argument('--val', default='', choices=['', 'split7', 'fold3', 'ft_va'], help='早停集（空 = 按 --data：ref -> split7，hdtf30 -> fold3，person -> ft_va；给出时须与之一致）')
    g.add_argument('--smoke', action='store_true', help='原脚本的 --smoke（1 个 epoch；闭环 20 步）')
    g.add_argument('--lr', type=float, default=3e-4, help='开环（第一 / 第二阶段、MLM、微调开环）AdamW 学习率')
    g.add_argument('--lr_cl', type=float, default=1e-4, help='闭环 AdamW 学习率')
    g.add_argument('--warmup', type=int, default=300, help='线性预热步数')
    g.add_argument('--record_batches', action='store_true', help='记录 HDTF 批次下标序列的 md5（每次验证与结束时；G-BEATISO 用；不用随机数）')
    A = ap.parse_args()
    _RT.check_parsed(A, __file__); _RT.apply_device(A, CF.J); apply_roots(ap, A)                      # T2：设备（载入冻结库之前）与数据根；不给新参数时只执行无副作用的空操作
    if A.model_path and not A.runs: A.runs = A.model_path                                    # T2：产物根
    want_val = dict(ref='split7', hdtf30='fold3', person='ft_va')[A.data]
    if A.val and A.val != want_val: raise SystemExit(f'--data {A.data} early-stops on {want_val}, got --val {A.val}')
    A.val = want_val
    if A.data in ('ref', 'hdtf30') and A.stage not in ('ol', 's2', 'cl'): raise SystemExit(f'--data {A.data}: stage must be ol / s2 / cl')
    check_exclude(A)                                                                        # --data hdtf30: --exclude_persons or --no_exclude
    if A.data == 'person' and A.stage not in ('ft_ol', 'ft_cl'): raise SystemExit('--data person: stage must be ft_ol / ft_cl')
    if not A.runs: raise SystemExit('--runs is required')
    fz = AUTO_FREEZE[A.stage]
    if A.freeze not in ('auto', fz): raise SystemExit(f'--stage {A.stage} implies --freeze {fz}, got {A.freeze}')
    A.freeze = fz; A.mode = STAGE_MODE[A.stage]
    if (A.freeze_attr_path or A.drop_attr_losses) and A.data != 'person': raise SystemExit('--freeze_attr_path / --drop_attr_losses are fine-tuning switches (--data person)')
    if A.beat != 'none' and not (A.data == 'hdtf30' and A.stage in ('s2', 'cl')) and not A.gate_fwd: raise SystemExit('--beat is only for --data hdtf30 stage s2 / cl (or --gate_fwd)')
    if A.beat != 'none' and not A.beat_holdout: raise SystemExit('--beat needs --beat_holdout (names, or none)')
    if A.data == 'ref':
        if A.beat != 'none' or A.record_batches or A.stats_from or A.snap_dir or A.cl_eval: raise SystemExit('--data ref runs the step-8 statements only (no BEAT / ft options)')
        return run_ref(A, pp)
    return run_multi(A, pp)


# ====================================================================== --data ref：第 8 步版本（C80/s8/train_motion.py 第 52–200 行）逐句照抄
def run_ref(A, pp):
    if A.stage == 's2': assert A.init and A.init_full, 'stage s2 needs --init <stage-1 best> --init_full (r75_train2.py:236)'
    if A.stage == 'cl': assert A.init, 'stage cl needs --init <stage-2 (or stage-1) best checkpoint>'
    from gauhead import common as CM, redirect as RD
    mods = CM.load_lib(A.lib); P3, C, torch, PM, P4C, P4M = mods['P3'], mods['C'], mods['torch'], mods['PM'], mods['P4C'], mods['P4M']
    redir = RD.install(pp.extract(A), C, P3, P4C, mods['lib_dir'])
    M, V = C.M, C.V; DEV = PM.DEV; CLIP = 10.0
    RUNS = Path(A.runs); RUNS.mkdir(parents=True, exist_ok=True)
    tag = f'{A.arm}_{A.out_tag or A.stage}_s{A.seed}'
    CM.no_clobber([RUNS / f'{tag}.pt', RUNS / f'{tag}.json'], A.allow_overwrite)
    torch.manual_seed(A.seed); np.random.seed(A.seed)
    DS = C.data(); meta = dict(DS.meta)
    c_slot, K = P3.load_classes()
    keep = [s['j'] for s in DS.spans if s['nseg'] >= M.CTX + 1 and s['split'] in P3.FIT + (P3.SEL,)]
    tr_ids = [i for i in keep if DS.split[i] in P3.FIT]; va_ids = [i for i in keep if DS.split[i] == P3.SEL]
    assert all(DS.split[i] <= 7 for i in keep)
    compat = False; no_emb = False
    any4 = A.dual_path
    p_null = A.p_null if A.p_null is not None else (0.30 if A.dual_path else 0.15)
    assert A.backbone == 'tf' or ':' in A.backbone
    cfg = dict(ncls=K, emb=not no_emb, sem=True, poe=False, null_x3=True, backbone=A.backbone, emb_tau=A.tau, p_null=p_null, p_sem=A.p_sem, d_proj=A.d_proj,
               st_hidden=A.st_hidden)
    if any4: cfg.update(intent_first=False, extra_attrs=False, dual_path=A.dual_path, ehat_detach=True, ss_ramp=A.ss_ramp,
                        att_k=A.att_k, aux_emb_w=A.aux_emb_w, aux_att_w=A.aux_att_w)
    init_pt = Path(A.init) if A.init else None
    if A.mode == 'cl':
        _olj = json.load(open(init_pt.with_suffix('.json'))); cfg = dict(_olj.get('cfg4') or _olj['cfg3']); compat = bool(_olj['compat']); A.emb_w = float(_olj['emb_w'])
        if _olj.get('attr'): A.attr_dir = _olj['attr']['src']
    SEM_ON = cfg['sem']
    AT = P4C.load_attr(A.attr_dir) if (cfg.get('extra_attrs') or cfg.get('dual_path')) else None
    fr = {i: C.frames(i, es=True) for i in keep}
    if SEM_ON:
        for i in keep: fr[i]['sem'] = P3.sem_span(i, 'true')
    sg = {i: DS.segs(i) for i in keep}
    if A.smoke:
        n_ep = sum(max(0, DS.spans[i]['nseg'] - M.CTX + 1) for i in tr_ids) // A.bs
        A.max_steps, A.val_every, A.cl_steps = n_ep, max(1, n_ep // 2), 20
        if any4 and A.mode == 'ol': A.ss_ramp = max(1, n_ep // 2); cfg['ss_ramp'] = A.ss_ramp
    lpos = [np.log(np.concatenate([sg[i]['fine'][:, 22 + k] for i in tr_ids])) for k in range(2)]
    lpos = [l[np.isfinite(l) & (l > np.log(V.ZTH))] for l in lpos]
    BM = (np.array([l.mean() for l in lpos], np.float32), np.array([l.std() for l in lpos], np.float32))
    BM_t = (torch.as_tensor(BM[0], device=DEV), torch.as_tensor(BM[1], device=DEV))
    devs = np.concatenate([fr[i]['pose'][sg[i]['s']] - fr[i]['L1'][sg[i]['s']] - fr[i]['off'] for i in tr_ids]); dev_sd = devs.std(0)
    EMT = P3.emt() if cfg['emb'] else None
    bank_tr = PM.BankSem([fr[i] for i in tr_ids], meta, dev_sd, es=True, sem=SEM_ON); Ttr, Wtr, Htr = P4M.build4(tr_ids, sg, fr, c_slot, K, meta, EMT, AT)
    bank_va = PM.BankSem([fr[i] for i in va_ids], meta, dev_sd, es=True, sem=SEM_ON); Tva, Wva, Hva = P4M.build4(va_ids, sg, fr, c_slot, K, meta, EMT, AT)
    model = P4M.make4(cfg).to(DEV); model.set_aux_seed(A.seed)
    NULL_P = model.p_null if not compat else 0.15; SEM_P = model.p_sem if SEM_ON else 0.0; EMB_W = A.emb_w if cfg['emb'] else 0.0
    sd_md5 = lambda m: hashlib.md5(b''.join(p.detach().cpu().numpy().tobytes() for p in m.state_dict().values())).hexdigest()
    init_info = None
    init_md5 = sd_md5(model)
    if A.mode == 'ol' and A.init: init_info = P4M.load_partial4(model, A.init)
    if A.init_full: assert A.mode == 'ol' and init_info is not None and not init_info.get('missing') and not init_info.get('shape_mismatch'), init_info

    def mmd(x, y, bws=(0.5, 1.0, 2.0)):
        def k(a, b):
            d2 = torch.cdist(a, b) ** 2; return sum(torch.exp(-d2 / (2 * w * w)) for w in bws)
        return k(x, x).mean() + k(y, y).mean() - 2 * k(x, y).mean()

    def step_opt(opt, loss, gn):
        opt.zero_grad(set_to_none=True); loss.backward()
        g = float(torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)); gn.append(g); opt.step()

    def val():
        r, _, _ = P4M.val_nll4(model, bank_va, Tva, Wva, BM_t, emb_w=EMB_W, p_ss=1.0); return r

    def grad_reach():
        out = {}
        for grp in ('sem_enc', 'Sc', 'Sf', 'Se', 'eh_', 'cb_', 'bb', 'Ce', 'Fe', 'a_in', 'Pe', 'Sa', 'h_att', 'saux', 'Wa', 'Wg', 'Pa', 'Wg2'):
            ps = [p for n, p in model.named_parameters() if (n.startswith(grp + '.') if grp not in ('eh_', 'cb_') else n.startswith(grp))]
            if ps: out[grp] = float(np.mean([float(p.grad is not None and bool(p.grad.abs().sum() > 0)) for p in ps]))
        return out

    def apply_freeze():
        if A.freeze == 'none': return model.parameters()
        for n, p in model.named_parameters():
            if not n.startswith(TRAIN2_PREFIX): p.requires_grad_(False)
        return [p for p in model.parameters() if p.requires_grad]

    res = dict(tag=tag, arm=A.arm, stage=A.stage, cfg3=model.cfg3, cfg4=model.cfg4 if model.any4 else None, compat=compat, K=K, classes=str(P3.CLASSES), classes_md5=C.fmd5(P3.CLASSES),
               mode=A.mode, seed=A.seed, beta=A.beta if A.mode == 'cl' else None, clip=CLIP, smoke=A.smoke, null_p=NULL_P, sem_p=SEM_P, emb_w=EMB_W,
               n_params=PM.n_params(model), n_params_backbone=PM.n_params(model.bb), n_params_v5_backbone=PM.v5_backbone_params(), init_md5=init_md5,
               n_params_new=int(sum(p.numel() for n, p in model.named_parameters() if n.startswith(P4M.NEW_PREFIX))),
               init=init_info, expert=None, n_train_spans=len(tr_ids), n_val_spans=len(va_ids), n_train_windows=int(len(Wtr)), n_val_windows=int(len(Wva)),
               fit_splits=list(P3.FIT), val_split=P3.SEL, dev_sd=dev_sd.tolist(), brow_logmu=BM[0].tolist(), brow_logsd=BM[1].tolist(), criteria=C.CRIT,
               criterion4_md5=P4C.CRIT_MD5, plan_md5=P4C.PLAN_MD5, p3sem_md5=(P3.ps_md5() if SEM_ON else None),
               sem_frames_md5=(RD.sem_md5(P3) if SEM_ON else None), es_frames_md5_head=C.fmd5(C.ES_FILE)[:8],
               emt_md5=(C.fmd5(P3.EMT_FILE) if cfg['emb'] else None), attr=(P4C.attr_tag(AT) if AT is not None else None),
               fmu=np.asarray(meta['fmu']).tolist(), fsd=np.asarray(meta['fsd']).tolist(), Ttr_md5=Htr, Tva_md5=Hva,
               hp=dict(max_steps=A.max_steps, cl_steps=A.cl_steps, bs=A.bs, val_every=A.val_every, patience=A.patience, stop_after=A.stop_after,
                       ss_ramp=(model.ss_ramp if model.any4 else None), detach=(model.ehat_detach if model.any4 else None)),
               r75=dict(freeze=A.freeze, train2_prefix=list(TRAIN2_PREFIX), trainable_groups=(sorted({n.split('.')[0] for n, _ in model.named_parameters() if n.startswith(TRAIN2_PREFIX)})
                                                                                               if A.freeze == 'stage2' else None)),
               script_md5=C.fmd5(Path(__file__).resolve()), init_file=(str(init_pt) if init_pt else None), init_file_md5=(C.fmd5(init_pt) if init_pt else None),
               redirect=redir, sentinel=RD.STATE['sentinel'])
    t0 = time.time(); gn = []; gstat = []
    if A.mode == 'ol':
        params = apply_freeze(); res['n_trainable'] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        opt = torch.optim.AdamW(params, lr=A.lr, weight_decay=0.01)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / A.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, A.max_steps) / A.max_steps)))
        best, bad, step, curve, best_step = 1e9, 0, 0, [], 0; rs = np.random.RandomState(A.seed); stop = False
        ramp = model.ss_ramp if model.any4 else 0; ss_trace = []; ss_at_val = []
        while step < A.max_steps and bad < A.patience and not stop:
            perm = rs.permutation(len(Wtr))
            for i in range(0, len(perm) - A.bs + 1, A.bs):
                p_ss = min(1.0, step / ramp) if ramp > 0 else 1.0
                _, loss, _, _, _, _, _, ext = P4M.tf_loss4(model, bank_tr, Ttr, Wtr[perm[i:i + A.bs]], BM_t, null_p=NULL_P, sem_p=SEM_P, emb_w=EMB_W, p_ss=p_ss)
                step_opt(opt, loss, gn); sch.step(); step += 1
                if model.any4 and ext.get('use_pred') is not None and (step % 25 == 1): ss_trace.append((step, p_ss, float(ext['use_pred'].float().mean())))
                if step == 1: res['grad_reach_step1'] = grad_reach()
                if step % A.val_every == 0:
                    v = val(); g_ = np.array(gn[-A.val_every:]); gstat.append((step, float(np.median(g_)), float((g_ > CLIP).mean()))); curve.append((step, v))
                    if model.any4: ss_at_val.append((step, p_ss, step >= ramp))
                    print(step, 'p_ss %.3f' % p_ss, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()}, flush=True)
                    eligible = step >= ramp
                    if eligible and v['objective'] < best - 1e-4: best, bad, best_step = v['objective'], 0, step; torch.save(model.state_dict(), RUNS / f'{tag}.pt')
                    elif eligible: bad += 1
                    if bad >= A.patience or step >= A.max_steps: break
                if A.stop_after and step >= A.stop_after: stop = True; break
        if A.stop_after and not (RUNS / f'{tag}.pt').exists() or (A.stop_after and best_step == 0): torch.save(model.state_dict(), RUNS / f'{tag}.pt')
        res['grad_reach_last'] = grad_reach(); res['ss_trace'] = ss_trace; res['ss_at_val'] = ss_at_val if model.any4 else None
        res.update(val_best=best, best_step=best_step, steps=step, curve=curve, val_at_best=[c[1] for c in curve if c[0] == best_step][0] if curve and best_step else None)
    else:
        ol = init_pt; model.load_state_dict(torch.load(ol, map_location=DEV)); res['ol_ckpt_md5'] = C.fmd5(ol)
        olj = json.load(open(ol.with_suffix('.json'))); assert (olj.get('cfg4') or olj['cfg3']) == (model.cfg4 if model.any4 else model.cfg3), 'CL config differs from OL'
        res['init'] = olj.get('init')
        opt = torch.optim.AdamW(model.parameters(), lr=A.lr_cl, weight_decay=0.01)
        rs = np.random.RandomState(A.seed + 100); real_dev = torch.as_tensor(devs / dev_sd, device=DEV).float()
        real_amp = torch.as_tensor(np.linalg.norm(np.concatenate([sg[i]['fine'][:, :3] for i in tr_ids]), axis=1), device=DEV).float(); amp_sd = float(real_amp.std())
        curve = []; masked = []
        for step in range(1, A.cl_steps + 1):
            _, ltf, _, _, _, _, _, _ = P4M.tf_loss4(model, bank_tr, Ttr, Wtr[rs.randint(0, len(Wtr), A.bs)], BM_t, null_p=NULL_P, sem_p=SEM_P, emb_w=EMB_W, p_ss=1.0)
            g = torch.as_tensor(rs.randint(1, len(Ttr['sid']), 32), device=DEV)
            same = Ttr['sid'][g] == Ttr['sid'][g - 1]; g = torch.where(same, g, g + 1)
            prev = (Ttr['dir'][g - 1], Ttr['bk'][g - 1], Ttr['bl'][g - 1], Ttr['fine'][g - 1])
            out = P4M.rollout4(model, bank_tr, Ttr['sid'][g], Ttr['t'][g], Ttr['pose'][g], 32, meta['fmu'], meta['fsd'], BM, reparam=True, prev=prev, want_att=False)
            alive = (out['t'] < (bank_tr.len[Ttr['sid'][g]] - 1)[:, None])
            masked.append(float(1 - alive.float().mean())); am = alive.reshape(-1)
            gd = out['dev'].reshape(-1, 8)[am]; ga = (out['fine'][..., :3].norm(dim=-1).reshape(-1, 1) / amp_sd)[am]
            rd = real_dev[torch.randint(0, len(real_dev), (1024,), device=DEV)]; ra = real_amp[torch.randint(0, len(real_amp), (1024,), device=DEV)][:, None] / amp_sd
            lm = mmd(gd, rd) + mmd(ga, ra)
            step_opt(opt, ltf + A.beta * lm, gn)
            if step == 1: res['grad_reach_step1'] = grad_reach()
            if step % A.val_every == 0 or step == A.cl_steps:
                v = val(); g_ = np.array(gn[-A.val_every:]); gstat.append((step, float(np.median(g_)), float((g_ > CLIP).mean()))); curve.append((step, v, float(lm)))
                print(step, round(v['objective'], 3), round(float(lm), 4), 'masked %.3f' % np.mean(masked[-A.val_every:]), flush=True)
            if A.stop_after and step >= A.stop_after: break
        torch.save(model.state_dict(), RUNS / f'{tag}.pt'); res.update(curve=curve, val_final=curve[-1][1] if curve else None, cl_masked_frac=float(np.mean(masked)))
    from gauhead import runtime as RTX
    res.update(grad_stats=gstat, grad_median_all=float(np.median(gn)), clip_frac_all=float((np.array(gn) > CLIP).mean()), secs=time.time() - t0,
               ckpt_md5=C.fmd5(RUNS / f'{tag}.pt'), finite=bool(np.isfinite(gn).all()), state_md5=sd_md5(model), threads=RTX.thread_record())
    json.dump(res, open(RUNS / f'{tag}.json', 'w'), indent=1, default=float)
    write_cfg(RUNS / f'{tag}.cfg_args.json', A, dict(redirect=redir))
    print(json.dumps({k: v for k, v in res.items() if k not in ('curve', 'dev_sd', 'grad_stats', 'fmu', 'fsd', 'Ttr_md5', 'Tva_md5', 'code_md5', 'criteria', 'ss_trace', 'redirect')}, default=float))


# ====================================================================== --data hdtf30 / person：原脚本语句（+ r66 T1 / T2 + r82 开关）逐句照抄
def run_multi(A, pp):
    if A.stage in ('s2', 'ft_ol'): assert A.init and A.init_full, f'stage {A.stage} needs --init <checkpoint> --init_full'
    if A.mode == 'cl': assert A.init, f'stage {A.stage} needs --init <checkpoint before the closed loop> (its json gives the config)'
    if A.data == 'person': assert A.person_pkl and A.person, '--data person needs --person_pkl and --person'
    assert not A.freeze_attr_path or A.freeze == 'heads', '--freeze_attr_path needs --freeze heads'
    from gauhead import common as CM, redirect as RD
    from gauhead9 import hdtf as H9
    mods = CM.load_lib(A.lib); P3, C, torch, PM, P4C, P4M = mods['P3'], mods['C'], mods['torch'], mods['PM'], mods['P4C'], mods['P4M']
    pass
    redir = RD.install(pp.extract(A), C, P3, P4C, mods['lib_dir'])
    M, V = C.M, C.V; DEV = PM.DEV; CLIP = 10.0
    RUNS = Path(A.runs); RUNS.mkdir(parents=True, exist_ok=True)
    tag = f'{A.arm}_{A.out_tag or A.stage}_s{A.seed}'
    CM.no_clobber([RUNS / f'{tag}.pt', RUNS / f'{tag}.json'], A.allow_overwrite)
    init_pt = Path(A.init) if A.init else None
    torch.manual_seed(A.seed); np.random.seed(A.seed)
    DS = C.data(); meta = dict(DS.meta)
    c_slot, K = P3.load_classes()

    def unit_folds(D):
        units = []
        for s in range(7):
            ids, T, vid = C.split_info(s); units += [D.spans[int(j)]['unit'] for j in ids]
        fu = np.asarray(sorted(set(units))); perm = np.random.default_rng(FOLD_SEED).permutation(len(fu))
        return {str(fu[p]): i % 4 for i, p in enumerate(perm)}

    # ---------------- hdtf30 / person 两支
    from gtlib.hdtf import r30h_data as HDX                                                                # noqa: E402  (pure module)
    HINFO = None; HDTF_PKL = None
    EXCL = set(x for x in A.exclude_persons.split(',') if x); EXCL_FOUND = []
    if A.data == 'hdtf30':
        H2SET = H9.install_hdtf(HDX, A.paths, A.hdtf_shards, A.h2set, redir)
        H9.wrap_hdtf_attr(HDX, A.hdtf_attr, redir)
        UF = unit_folds(DS); _k = [s['j'] for s in DS.spans if s['nseg'] >= M.CTX + 1 and s['split'] in P3.FIT]; va_ids = [i for i in _k if UF[DS.spans[i]['unit']] == 3]
        _h2 = json.load(open(H2SET)); _sp, _inf, _man = HDX.load_hdtf('AB'); HDX.check_units_table(_h2, _man)
        _stab = _h2['s_table']['table']; EXCL_FOUND = sorted({x['person'] for x in _sp if x['role'] == 'tr' and x['rec'] in _stab and x['person'] in EXCL})
        HS = {f'H{k}': x for k, x in enumerate(x for x in _sp if x['role'] == 'tr' and x['rec'] in _stab and x['person'] not in EXCL)}; tr_ids = list(HS)
        HINFO = dict(h2set=str(H2SET), h2set_md5=HDX.fmd5(H2SET), index_md5=_inf['index_md5'], n_spans=len(tr_ids), hours=round(sum(int(x['n']) for x in HS.values()) / 25 / 3600, 4))
        del _sp; keep = tr_ids + va_ids
        if EXCL: assert set(EXCL_FOUND) == EXCL, f'--exclude_persons not all found in the training pool: {sorted(EXCL - set(EXCL_FOUND))}'
    else:                                                                                   # r37 FTJ / r40: one person's ft_tr / ft_va spans only (test never loaded)
        HDTF_PKL = Path(A.person_pkl); HD = pickle.load(open(HDTF_PKL, 'rb')); assert HD['person'] == A.person
        HS = [s for s in HD['spans'] if s['role'] in ('ft_tr', 'ft_va')]; assert all(s['role'] != 'test' for s in HS); del HD
        H9.replace_person_attr(HS, A.person, A.person_attr, redir)
        keep = [i for i, s in enumerate(HS) if s['nseg'] >= M.CTX + 1]
        tr_ids = [i for i in keep if HS[i]['role'] == 'ft_tr']; va_ids = [i for i in keep if HS[i]['role'] == 'ft_va']; assert tr_ids and va_ids
    any4 = A.dual_path
    p_null = A.p_null if A.p_null is not None else (0.30 if A.dual_path else 0.15)
    compat = False
    assert A.backbone == 'tf' or ':' in A.backbone
    cfg = dict(ncls=K, emb=True, sem=True, poe=False, null_x3=True, backbone=A.backbone, emb_tau=A.tau, p_null=p_null, p_sem=A.p_sem, d_proj=A.d_proj,
               st_hidden=A.st_hidden)
    if any4: cfg.update(intent_first=False, extra_attrs=False, dual_path=A.dual_path, ehat_detach=True, ss_ramp=A.ss_ramp,
                        att_k=A.att_k, aux_emb_w=A.aux_emb_w, aux_att_w=A.aux_att_w)
    if A.mode == 'cl':                                                                     # CL rebuilds exactly the OL model (flags from the OL json; here: the json next to --init)
        _olj = json.load(open(init_pt.with_suffix('.json'))); cfg = dict(_olj.get('cfg4') or _olj['cfg3']); compat = bool(_olj['compat']); A.emb_w = float(_olj['emb_w'])
        if _olj.get('attr'): A.attr_dir = _olj['attr']['src']
    SEM_ON = cfg['sem']
    AT = P4C.load_attr(A.attr_dir) if (cfg.get('extra_attrs') or cfg.get('dual_path')) else None
    if A.data == 'hdtf30':
        fr = {i: (HDX.hdtf_frames(HS[i]) if i in HS else C.frames(i, es=True)) for i in keep}
        if SEM_ON:
            for i in va_ids: fr[i]['sem'] = P3.sem_span(i, 'true')
        sg = {i: ({k: HS[i]['segs'][k] for k in ('s', 'dur', 'dir', 'bk', 'blink', 'brel', 'fine')} if i in HS else DS.segs(i)) for i in keep}
    else:
        fr = {}
        for i in keep:
            s = HS[i]; f = dict(s['frames']); f['off'] = s['off']; f['unit'] = s['unit']; f['a'] = s['a']; fr[i] = f
        sg = {i: {k: HS[i]['segs'][k] for k in ('s', 'dur', 'dir', 'bk', 'blink', 'brel', 'fine')} for i in keep}
    SEMZ = dict(train=H9.assert_sem_zero([fr[i] for i in tr_ids], A, 'HDTF training spans' if A.data == 'hdtf30' else 'person ft_tr spans'))
    if A.data == 'person': SEMZ['val'] = H9.assert_sem_zero([fr[i] for i in va_ids], A, 'person ft_va spans')
    if A.smoke:
        n_ep = sum(max(0, len(sg[i]['s']) - M.CTX + 1) for i in tr_ids) // A.bs
        A.max_steps, A.val_every, A.cl_steps = n_ep, max(1, n_ep // 2), 20
        if any4 and A.mode == 'ol': A.ss_ramp = max(1, n_ep // 2); cfg['ss_ramp'] = A.ss_ramp
    lpos = [np.log(np.concatenate([sg[i]['fine'][:, 22 + k] for i in tr_ids])) for k in range(2)]
    lpos = [l[np.isfinite(l) & (l > np.log(V.ZTH))] for l in lpos]
    BM = (np.array([l.mean() for l in lpos], np.float32), np.array([l.std() for l in lpos], np.float32))
    STATS_SRC = None
    if A.stats_from:                                                                       # r34 FT: the pretrained model's normalisation
        _sj = json.load(open(A.stats_from)); BM = (np.asarray(_sj['brow_logmu'], np.float32), np.asarray(_sj['brow_logsd'], np.float32)); STATS_SRC = dict(file=A.stats_from, md5=C.fmd5(A.stats_from))
    BM_t = (torch.as_tensor(BM[0], device=DEV), torch.as_tensor(BM[1], device=DEV))
    devs = np.concatenate([fr[i]['pose'][sg[i]['s']] - fr[i]['L1'][sg[i]['s']] - fr[i]['off'] for i in tr_ids]); dev_sd = devs.std(0)
    if A.stats_from: dev_sd = np.asarray(_sj['dev_sd'], dev_sd.dtype)
    EMT = P3.emt() if cfg['emb'] else None

    def item_of(i):
        """generic per-span item (HDTF: the surrogate arrays; person: the shard arrays)"""
        if A.data == 'hdtf30': return HDX.hdtf_item(HS[i], fr[i], sg[i])
        s = HS[i]
        return dict(sg=sg[i], pose=fr[i]['pose'], cls=np.asarray(s['k4'], np.int64), em=np.asarray(s['em'], np.float32), attZ=np.asarray(s['attZ'], np.float64),
                    att_ok=np.asarray(s['att_ok'], bool))

    def build_generic(ids):
        """== p2b_model.build + p3_model.build3 (e_m rows) + p4_model.build4 (attribute rows), from explicit per-span items"""
        T = {k: [] for k in ['sid', 't', 'dir', 'bk', 'bl', 'fine', 'pdir', 'pbk', 'pbl', 'pfine', 'pose', 'dur', 'brel', 'browraw', 'apexraw']}
        its = [item_of(i) for i in ids]
        for j, it in enumerate(its):
            g = it['sg']; n = len(g['s']); fn = (g['fine'] - meta['fmu']) / meta['fsd']; cl = it['cls']
            T['sid'].append(np.full(n, j)); T['t'].append(g['s']); T['dir'].append(cl); T['bk'].append(g['bk']); T['bl'].append(g['blink'])
            T['fine'].append(fn); T['pdir'].append(np.r_[K, cl[:-1]]); T['pbk'].append(np.r_[M.NBK, g['bk'][:-1]])
            T['pbl'].append(np.r_[2, g['blink'][:-1]]); T['pfine'].append(np.r_[np.zeros((1, M.NF)), fn[:-1]]); T['pose'].append(it['pose'][g['s']])
            T['dur'].append(g['dur']); T['brel'].append(g['brel']); T['browraw'].append(g['fine'][:, 22:24]); T['apexraw'].append(g['fine'][:, 24])
        Tn = {k: np.concatenate(v) for k, v in T.items()}
        T = {k: torch.as_tensor(v, device=DEV) for k, v in Tn.items()}
        for k in ['fine', 'pfine', 'pose', 'brel', 'browraw', 'apexraw']: T[k] = T[k].float()
        for k in ['sid', 't', 'dir', 'bk', 'bl', 'pdir', 'pbk', 'pbl', 'dur']: T[k] = T[k].long()
        first = np.r_[0, np.cumsum([len(sg[i]['s']) for i in ids])[:-1]]; nseg = [len(sg[i]['s']) for i in ids]
        W = np.concatenate([f + np.arange(n - M.CTX + 1) for f, n in zip(first, nseg)])
        H = {k: C.amd5(v) for k, v in Tn.items()}
        if EMT is not None:
            E = np.concatenate([it['em'] for it in its]); T['em'] = torch.as_tensor(E, device=DEV).float(); H['em'] = C.amd5(E)
        if AT is not None:
            Z = np.concatenate([it['attZ'] for it in its]); ok = np.concatenate([it['att_ok'] for it in its])
            T['att'] = torch.as_tensor(Z, device=DEV).float(); T['att_ok'] = torch.as_tensor(ok, device=DEV); H['att'] = C.amd5(Z); H['att_ok'] = C.amd5(ok)
        return T, W, H

    if A.data == 'hdtf30':
        bank_tr = PM.BankSem([fr[i] for i in tr_ids], meta, dev_sd, es=True, sem=SEM_ON); Ttr, Wtr, Htr = build_generic(tr_ids)
        bank_va = PM.BankSem([fr[i] for i in va_ids], meta, dev_sd, es=True, sem=SEM_ON); Tva, Wva, Hva = P4M.build4(va_ids, sg, fr, c_slot, K, meta, EMT, AT)
    else:
        bank_tr = PM.BankSem([fr[i] for i in tr_ids], meta, dev_sd, es=True, sem=SEM_ON); Ttr, Wtr, Htr = build_generic(tr_ids)
        bank_va = PM.BankSem([fr[i] for i in va_ids], meta, dev_sd, es=True, sem=SEM_ON); Tva, Wva, Hva = build_generic(va_ids)
    model = P4M.make4(cfg).to(DEV); model.set_aux_seed(A.seed)                       # same position as p3_train (after the banks)
    NULL_P = model.p_null if not compat else 0.15; SEM_P = model.p_sem if SEM_ON else 0.0; EMB_W = A.emb_w if cfg['emb'] else 0.0
    sd_md5 = lambda m: hashlib.md5(b''.join(p.detach().cpu().numpy().tobytes() for p in m.state_dict().values())).hexdigest()
    init_info = None
    init_md5 = sd_md5(model)
    if A.mode == 'ol' and A.init: init_info = P4M.load_partial4(model, A.init)
    if A.init_full: assert A.mode == 'ol' and init_info is not None and not init_info.get('missing') and not init_info.get('shape_mismatch'), init_info

    # ---------------- BEAT 完整接法
    BF = None
    if A.beat != 'none':
        assert cfg.get('dual_path')
        _seeds = [int(x) for x in (A.beat_seeds_cl if A.mode == 'cl' else A.beat_seeds_s2).split(',')]; assert len(_seeds) == 3
        _bd = pickle.load(open(A.beat, 'rb')); _bs = _bd['spans']
        SEMZ['beat'] = H9.assert_sem_zero([s['frames'] for s in _bs], A, 'BEAT spans')
        bank_bf = PM.BankSem([HDX.hdtf_frames(s) for s in _bs], meta, dev_sd, es=True, sem=SEM_ON)
        Tbf, _, Hbf = HDX.build_generic([HDX.hdtf_item(s) for s in _bs], meta, K, M, C.amd5, DEV, EMT_on=EMT is not None, AT_on=AT is not None)
        _kind = np.concatenate([s['kind'] for s in _bs]).astype(np.int64); _w = np.concatenate([s['w'] for s in _bs]).astype(np.float64); _lk = np.concatenate([np.arange(s['nseg']) for s in _bs])
        _spk = np.concatenate([np.full(int(s['nseg']), s['person'], dtype=object) for s in _bs])
        HOLD = [] if A.beat_holdout == 'none' else [x for x in A.beat_holdout.split(',') if x]
        _persons = sorted({s['person'] for s in _bs}); assert set(HOLD) <= set(_persons), (HOLD, _persons)
        _hold = np.isin(_spk, HOLD) if HOLD else np.zeros(len(_spk), bool)
        _elall = np.flatnonzero((_kind >= 0) & (_lk >= M.CTX - 1))
        _el = np.flatnonzero((_kind >= 0) & (_lk >= M.CTX - 1) & ~_hold); _pr = np.where(_kind[_el] == 1, A.beat_aff_mult * _w[_el], 1.0); _pr = _pr / _pr.sum()
        _eh = np.flatnonzero((_kind >= 0) & (_lk >= M.CTX - 1) & _hold)
        BF = dict(starts=_el - (M.CTX - 1), kind=_kind[_el], p=_pr, n=len(_el), rng=np.random.default_rng(_seeds[0]), srng=np.random.default_rng(_seeds[1]),
                  gen=torch.Generator(device=DEV).manual_seed(_seeds[2]), w=A.beat_w, md5=C.fmd5(A.beat), log=[], dropped_lt15=int(((_kind >= 0) & (_lk < M.CTX - 1)).sum()),
                  n_aff=int((_kind[_el] == 1).sum()), n_normal=int((_kind[_el] == 0).sum()), aff_share=float(_pr[_kind[_el] == 1].sum()), Tbf_md5=Hbf,
                  starts_all=_elall - (M.CTX - 1), kind_all=_kind[_elall], hold=HOLD, hold_starts=_eh - (M.CTX - 1), hold_kind=_kind[_eh],
                  hsrng=np.random.default_rng(int(A.beat_seed_hold) + (100 if A.mode == 'cl' else 0)), hlog=[], aff_mult=A.beat_aff_mult, seeds=_seeds,
                  hold_spk=_spk[_eh])
        _ev = np.random.default_rng(79004); BF['ev'] = {k: np.sort(_ev.choice(np.flatnonzero(BF['kind'] == k), size=min(1024, int((BF['kind'] == k).sum())), replace=False)) for k in (0, 1)}
        del _bd
        print('[s9 beat] BEATFULL', A.beat, BF['md5'], 'windows', BF['n'], 'aff', BF['n_aff'], 'normal', BF['n_normal'], 'dropped(<15)', BF['dropped_lt15'], 'aff share %.3f' % BF['aff_share'],
              'w', BF['w'], 'aff_mult', A.beat_aff_mult, 'holdout', HOLD, 'held-out windows', len(_eh), flush=True)

    def bf_forward(st, train, p_ss, srng=None):
        """full teacher-forced forward of BEAT windows (starts st); private RNG for every draw (global torch RNG forked, model aux generator swapped)"""
        srng = BF['srng'] if srng is None else srng
        with torch.random.fork_rng(devices=([torch.cuda.current_device()] if str(DEV).startswith('cuda') else [])):
            torch.manual_seed(int(srng.integers(2 ** 31 - 1))); g0 = model._gen; model._gen = BF['gen']
            try:
                B = len(st); nw = sw = None
                if train and NULL_P > 0: nw = torch.rand(B, device=DEV) < NULL_P
                if train and SEM_P > 0: sw = torch.rand(B, device=DEV, generator=BF['gen']) < SEM_P
                Bd = P4M.batch4(model, bank_bf, Tbf, st, nw, sw); o, _, _, ex = model.forward_tf4(Bd, BM_t, p_ss)
            finally:
                model._gen = g0
        return o, ex, Bd

    def bf_term(p_ss):
        ix = BF['rng'].choice(BF['n'], size=A.beat_bs, replace=True, p=BF['p'])
        o, ex, _ = bf_forward(BF['starts'][ix], True, p_ss)
        return BF['w'] * (o['att'][:, -1].mean() + model.aux_att_w * ex['aux_att'][:, -1].mean())

    @torch.no_grad()
    def bf_eval_rows(rows, starts=None, srng=None):
        starts = BF['starts'] if starts is None else starts
        was = model.training; model.eval(); A_, D_, X_, Y_, T_ = [], [], [], [], []
        for i in range(0, len(rows), 512):
            o, ex, Bd = bf_forward(starts[rows[i:i + 512]], False, 1.0, srng); L = Bd['L']
            z = model.sem_z(Bd['semwin'].reshape(Bd['Bn'], L, *Bd['semwin'].shape[1:])[:, -1]); _, ym, _ = model.aux_out(z)
            A_.append(o['att'][:, -1].cpu().numpy()); D_.append(ex['att_dims'][:, -1].cpu().numpy()); X_.append(ex['aux_att'][:, -1].cpu().numpy()); Y_.append(ym.cpu().numpy())
            T_.append(Tbf['att'][torch.as_tensor(starts[rows[i:i + 512]] + M.CTX - 1, device=DEV)].cpu().numpy())
        model.train(was); return np.concatenate(A_), np.concatenate(D_), np.concatenate(X_), np.concatenate(Y_), np.concatenate(T_)

    def bf_eval(step):
        r = dict(step=int(step))
        for k, nm in ((1, 'aff'), (0, 'normal')):
            a, d, x, y, _ = bf_eval_rows(BF['ev'][k]); r[nm + '_att'] = float(a.mean()); r[nm + '_att_dims'] = d.mean(0).tolist(); r[nm + '_aux'] = float(x.mean()); r[nm + '_aux_mu'] = y.mean(0).tolist()
        BF['log'].append(r); print('[s9 beat] beat', r, flush=True)
        if BF['hold']: hold_eval(step)

    def hold_eval(step, with_train=False):
        """留出人（合计与按人，肯定 / 普通分开）；私有种子流 hsrng，eval 模式，不碰训练流。
        with_train：第 0 步基线另记训练说话人的同一组固定窗口（BF['ev']），同样走 hsrng。"""
        h = dict(step=int(step))
        groups = [('all', np.ones(len(BF['hold_kind']), bool))] + [(p, BF['hold_spk'] == p) for p in BF['hold']]
        for gname, gm in groups:
            for k, nm in ((1, 'aff'), (0, 'normal')):
                rows = np.flatnonzero(gm & (BF['hold_kind'] == k)); key = nm if gname == 'all' else f'{gname}:{nm}'
                if not len(rows): h[key + '_n'] = 0; continue
                a, d, x, y, t = bf_eval_rows(rows, BF['hold_starts'], BF['hsrng'])
                h.update({key + '_n': int(len(rows)), key + '_att': float(a.mean()), key + '_att_dims': d.mean(0).tolist(), key + '_aux': float(x.mean()), key + '_aux_mu': y.mean(0).tolist(),
                          key + '_y_true': t.mean(0).tolist()})
        if with_train:
            for k, nm in ((1, 'aff'), (0, 'normal')):
                a, d, x, y, _ = bf_eval_rows(BF['ev'][k], None, BF['hsrng']); h['train_' + nm + '_att'] = float(a.mean()); h['train_' + nm + '_aux_mu'] = y.mean(0).tolist()
        BF['hlog'].append(h); print('[s9 beat] held-out', h, flush=True)

    def apply_freeze():
        """returns the parameter iterable for the optimiser (model.parameters() when --freeze none, exactly as p4_train)"""
        if A.freeze == 'none': return model.parameters()
        if A.freeze == 'stage2':
            for n, p in model.named_parameters():
                if not n.startswith(TRAIN2_PREFIX): p.requires_grad_(False)
            return [p for p in model.parameters() if p.requires_grad]
        for n, p in model.named_parameters():
            if n.startswith(FROZEN_PREFIX): p.requires_grad_(False)
        if A.freeze_attr_path:
            for n, p in model.named_parameters():
                if n.startswith(ATTR_PATH_PREFIX): p.requires_grad_(False)
        return [p for p in model.parameters() if p.requires_grad]

    def mmd(x, y, bws=(0.5, 1.0, 2.0)):
        def k(a, b):
            d2 = torch.cdist(a, b) ** 2; return sum(torch.exp(-d2 / (2 * w * w)) for w in bws)
        return k(x, x).mean() + k(y, y).mean() - 2 * k(x, y).mean()

    def step_opt(opt, loss, gn):
        opt.zero_grad(set_to_none=True); loss.backward()
        g = float(torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)); gn.append(g); opt.step()

    def val():
        r, _, _ = P4M.val_nll4(model, bank_va, Tva, Wva, BM_t, emb_w=EMB_W, p_ss=1.0); return r

    def drop_obj(o, nce, ext):
        """r82 --drop_attr_losses: tf_loss4's objective without o['att'] and without the two aux-branch terms (same summation order as p4_model.tf_loss4)"""
        obj = sum(v.mean() for k, v in o.items() if k != 'att')
        return obj + EMB_W * nce.mean()

    def dropped_grad(o, ext, kept):
        """r82: gradient norm of each dropped term (and of the kept objective) w.r.t. the trainable parameters, per top-level group; no RNG use"""
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]; out = {}
        terms = (('att', o['att'].mean()), ('aux_att', model.aux_att_w * ext['aux_att'].mean()), ('nce_aux', model.aux_emb_w * ext['nce_aux'].mean()), ('kept', kept))
        for nm, v in terms:
            if not v.requires_grad: out[nm] = dict(norm=0.0, graph=False, groups={}); continue
            gs = torch.autograd.grad(v, [p for _, p in named], retain_graph=True, allow_unused=True); grp = {}
            for (n, _), g in zip(named, gs):
                if g is not None: grp[n.split('.')[0]] = grp.get(n.split('.')[0], 0.0) + float((g.float() ** 2).sum())
            out[nm] = dict(norm=float(math.sqrt(sum(grp.values()))), graph=True, groups={k: math.sqrt(x) for k, x in sorted(grp.items()) if x > 0})
        return out

    R82 = dict(freeze_attr_path=A.freeze_attr_path, drop_attr_losses=A.drop_attr_losses, attr_path_prefix=list(ATTR_PATH_PREFIX), dropped_grad={}, plan='r82_ftfreeze/PLAN_zh.md 6a647e6b')
    VAL_IDS_MD5 = hashlib.md5(','.join(str(int(x)) for x in sorted(va_ids)).encode()).hexdigest()
    R34 = dict(data=A.data, units_file=None, units_key=None, n_train_units=None, sem_null_all=False, stats_from=STATS_SRC,
               init_full=A.init_full, init=(A.init if A.mode == 'ol' else None), hdtf=HINFO, script=str(Path(__file__).resolve()), script_md5=C.fmd5(__file__), plan='r34_lowdata/PLAN_zh.md 187e17a5')
    R35 = dict(lr_scale=1.0, lr_ol=A.lr * 1.0, lr_cl=A.lr_cl * 1.0, freeze=A.freeze, plan='r35_ftsem/PLAN_zh.md f68dfe76',
               hdtf_train_has_text_frames=(int(sum(int((np.asarray(fr[i]['sem'])[:, 39] > 0.5).sum()) for i in tr_ids)) if A.data == 'hdtf30' and all('sem' in fr[i] for i in tr_ids) else None))
    R35['r37'] = dict(exclude_persons=sorted(EXCL), persons_excluded_found=EXCL_FOUND, jeff_pkl=None, n_train_spans=len(tr_ids), n_val_spans=len(va_ids), plan='r37_hdtfid/PLAN_zh.md e2ccc8ad')
    R35['r40'] = dict(person=(A.person or None), person_pkl=(A.person_pkl or None), plan='r40_multiid/PLAN_zh.md 8a01e50e')
    R35['r79'] = dict(beat=None, beat_md5=None, beat_bs=None, beat_w=None, beat_n=None, plan='r79_beataff/PLAN_zh.md')
    R35['r79a1'] = (dict(beatfull=A.beat, md5=BF['md5'], bf_bs=A.beat_bs, bf_w=BF['w'], windows=BF['n'], n_aff=BF['n_aff'], n_normal=BF['n_normal'], aff_share=BF['aff_share'], dropped_lt15=BF['dropped_lt15'], Tbf_md5=BF['Tbf_md5'], add1='r79_beataff/ADD1_zh.md') if BF else None)
    R35['r75'] = dict(freeze=A.freeze, train2_prefix=list(TRAIN2_PREFIX), trainable_groups=(sorted({n.split('.')[0] for n, _ in model.named_parameters() if n.startswith(TRAIN2_PREFIX)}) if A.freeze == 'stage2' else None), plan='r75_axisattr/ADD2_zh.md')
    R66 = dict(plan='r66_recipefix/PLAN_zh.md', base='r40_train.py 0070c4539476607fc6f0e40368caaef5', mode=A.mode, cl_eval=A.cl_eval, cl_mask_check=A.cl_mask_check,
               ss_ramp_arg=A.ss_ramp, ss_ramp_model=(model.ss_ramp if model.any4 else None), dev=str(DEV), torch=str(torch.__version__),
               script=str(Path(__file__).resolve()), script_md5=C.fmd5(__file__))
    S9 = dict(stage=A.stage, init_file=(str(init_pt) if init_pt else None), init_file_md5=(C.fmd5(init_pt) if init_pt else None), hdtf_attr=redir.get('hdtf_attr'),
              person_attr=redir.get('person_attr'), beat=(dict(file=A.beat, md5=BF['md5'], bs=A.beat_bs, w=A.beat_w, aff_mult=A.beat_aff_mult, holdout=BF['hold'], seeds=BF['seeds'],
                                                              n_holdout_windows=int(len(BF['hold_starts'])), n_train_windows=BF['n']) if BF else None),
              record_batches=A.record_batches, plan='r80.S8.PLAN 90723d58 S9.1 / 6.1; ADD5')

    def save_step_ckpt(step):
        """CL intermediate checkpoint with its own json (load4 fields + md5s)"""
        p = RUNS / f'{tag}_step{step}.pt'; save_ckpt(p)
        jj = {k: res[k] for k in ('cfg3', 'cfg4', 'compat', 'K', 'null_p', 'sem_p', 'emb_w', 'attr', 'fmu', 'fsd', 'dev_sd', 'brow_logmu', 'brow_logsd', 'seed', 'arm', 'n_train_spans', 'n_val_spans', 'r16', 'r34', 'r35')}
        jj.update(tag=f'{tag}_step{step}', step=int(step), parent=tag, intermediate=True, ckpt_md5=C.fmd5(p), state_md5=sd_md5(model), r30=res['r30'])
        json.dump(jj, open(p.with_suffix('.json'), 'w'), indent=1, default=float); return dict(step=int(step), file=str(p), md5=jj['ckpt_md5'], state_md5=jj['state_md5'])

    def grad_reach():
        out = {}
        for grp in ('sem_enc', 'Sc', 'Sf', 'Se', 'eh_', 'cb_', 'bb', 'Ce', 'Fe', 'a_in', 'Pe', 'Sa', 'h_att', 'saux', 'Wa', 'Wg', 'Pa', 'Wg2'):
            ps = [p for n, p in model.named_parameters() if (n.startswith(grp + '.') if grp not in ('eh_', 'cb_') else n.startswith(grp))]
            if ps: out[grp] = float(np.mean([float(p.grad is not None and bool(p.grad.abs().sum() > 0)) for p in ps]))
        return out

    def save_ckpt(path):
        torch.save(model.state_dict(), path)

    BH = hashlib.md5(); BH_LOG = []                                                         # --record_batches（G-BEATISO）

    def rec_batch(*arrs):
        if A.record_batches:
            for a in arrs: BH.update(np.ascontiguousarray(np.asarray(a, np.int64)).tobytes())

    res = dict(tag=tag, arm=A.arm, cfg3=model.cfg3, cfg4=model.cfg4 if model.any4 else None, compat=compat, K=K, classes=str(P3.CLASSES), classes_md5=C.fmd5(P3.CLASSES),
               mode=A.mode, seed=A.seed, beta=A.beta if A.mode == 'cl' else None, clip=CLIP, smoke=A.smoke, null_p=NULL_P, sem_p=SEM_P, emb_w=EMB_W,
               n_params=PM.n_params(model), n_params_backbone=PM.n_params(model.bb), n_params_v5_backbone=PM.v5_backbone_params(), init_md5=init_md5,
               n_params_new=int(sum(p.numel() for n, p in model.named_parameters() if n.startswith(P4M.NEW_PREFIX))),
               init=init_info, expert=None, n_train_spans=len(tr_ids), n_val_spans=len(va_ids), n_train_windows=int(len(Wtr)), n_val_windows=int(len(Wva)),
               fit_splits=list(P3.FIT), val_split=P3.SEL, dev_sd=dev_sd.tolist(), brow_logmu=BM[0].tolist(), brow_logsd=BM[1].tolist(), criteria=C.CRIT,
               criterion4_md5=P4C.CRIT_MD5, plan_md5=P4C.PLAN_MD5, p3sem_md5=(P3.ps_md5() if SEM_ON else None),
               sem_frames_md5=(RD.sem_md5(P3) if SEM_ON else None), es_frames_md5_head=C.fmd5(C.ES_FILE)[:8],
               emt_md5=(C.fmd5(P3.EMT_FILE) if cfg['emb'] else None), attr=(P4C.attr_tag(AT) if AT is not None else None),
               fmu=np.asarray(meta['fmu']).tolist(), fsd=np.asarray(meta['fsd']).tolist(), Ttr_md5=Htr, Tva_md5=Hva,
               hp=dict(max_steps=A.max_steps, cl_steps=A.cl_steps, bs=A.bs, val_every=A.val_every, patience=A.patience, stop_after=A.stop_after,
                       ss_ramp=(model.ss_ramp if model.any4 else None), detach=(model.ehat_detach if model.any4 else None)),
               r16=dict(data=A.data, freeze=A.freeze, sem_null_all=False, script=str(Path(__file__).resolve()), script_md5=C.fmd5(__file__),
                        hdtf_pkl_md5=(C.fmd5(HDTF_PKL) if A.data == 'person' else None), criterion='R16_CRITERION.md ea9fa289'),
               r34=R34, r35=R35,
               r30=dict(subset='ALL', val=('fold3' if A.data == 'hdtf30' else 'fold3'), fixed_ol_steps=0, val_ids_sorted_md5=VAL_IDS_MD5, n_train_units=0,
                        script=str(Path(__file__).resolve()), script_md5=C.fmd5(__file__), criterion='b7f606a2b74731d707e8cbf10bf3cef9'))
    res['r66'] = R66; res['s9'] = S9
    t0 = time.time(); gn = []; gstat = []
    if A.gate_fwd:                                                                          # r79 G-FWD (no training)；BEAT 普通窗口取全部说话人
        assert A.mode == 'ol' and A.init_full and BF is not None
        model.eval(); r0 = val(); ref = float(r0['att_joint_valid'])
        _rows_n = np.flatnonzero(BF['kind_all'] == 0); _rows_a = np.flatnonzero(BF['kind_all'] == 1)
        an, dn, _, _, _ = bf_eval_rows(_rows_n, BF['starts_all']); aa, da, _, _, _ = bf_eval_rows(_rows_a, BF['starts_all'])
        _hr = np.random.default_rng(79005).choice(len(Wtr), size=min(4096, len(Wtr)), replace=False); HA = []
        with torch.no_grad():
            for i in range(0, len(_hr), 512):
                o, _, _, _, _, _, _, ex = P4M.tf_loss4(model, bank_tr, Ttr, Wtr[_hr[i:i + 512]], BM_t, p_ss=1.0); ok = ex['att_ok'][:, -1]; HA.append(o['att'][:, -1][ok].cpu().numpy())
        HA = np.concatenate(HA)
        gf = dict(gate='G-FWD', init=A.init, init_md5=C.fmd5(A.init), beatfull_md5=BF['md5'], val_att_joint_valid=ref, val_objective=r0['objective'],
                  beat_normal_att=float(an.mean()), beat_normal_att_dims=dn.mean(0).tolist(), n_normal=int(len(an)), beat_aff_att=float(aa.mean()), beat_aff_att_dims=da.mean(0).tolist(), n_aff=int(len(aa)),
                  hdtf_train_att=float(HA.mean()), n_hdtf=int(len(HA)), ratio_normal_to_val=float(an.mean() / ref) if ref > 0 else None,
                  rule='r79 ADD1 sec. 3: eval-mode last-position att NLL on all BEAT NORMAL windows <= 2 x validation att_joint_valid of the same checkpoint', windows_from='all speakers (training + held-out)')
        gf['PASS'] = bool(ref > 0 and an.mean() <= 2.0 * ref)
        json.dump(gf, open(A.gate_fwd, 'w'), indent=1, default=float); print('[s9] G-FWD', gf, flush=True); sys.exit(0 if gf['PASS'] else 3)
    if BF is not None and BF['hold'] and A.mode == 'ol': hold_eval(0, with_train=True)    # 第 0 步基线（训练开始前，私有种子流）
    if A.mode == 'ol':
        params = apply_freeze(); res['r16']['lora'] = None
        res['r16']['n_trainable'] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        opt = torch.optim.AdamW(params, lr=A.lr, weight_decay=0.01)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / A.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, A.max_steps) / A.max_steps)))
        best, bad, step, curve, best_step = 1e9, 0, 0, [], 0; rs = np.random.RandomState(A.seed); stop = False
        ramp = model.ss_ramp if model.any4 else 0; ss_trace = []; ss_at_val = []
        R66_SS = [None]; ss0_trace = []
        if A.data == 'person' and model.any4 and ramp == 0:                                # r66 T1 record: e_in == detached e_hat at every position? (no RNG use)
            _f4 = model.forward_tf4

            def _f4rec(Bd, bm, p_ss=1.0, kin_zero=False, pc_none=False):
                r = _f4(Bd, bm, p_ss, kin_zero, pc_none); R66_SS[0] = (float(p_ss), float((r[3]['e_in'] == r[2].detach()).all(-1).float().mean())); return r
            model.forward_tf4 = _f4rec
        while step < A.max_steps and bad < A.patience and not stop:
            perm = rs.permutation(len(Wtr))
            for i in range(0, len(perm) - A.bs + 1, A.bs):
                p_ss = min(1.0, step / ramp) if ramp > 0 else 1.0
                rec_batch(perm[i:i + A.bs])
                o_, loss, _, _, nce_, _, _, ext = P4M.tf_loss4(model, bank_tr, Ttr, Wtr[perm[i:i + A.bs]], BM_t, null_p=NULL_P, sem_p=SEM_P, emb_w=EMB_W, p_ss=p_ss)
                if A.drop_attr_losses:
                    loss = drop_obj(o_, nce_, ext)
                    if step == 0: R82['dropped_grad']['ol_step1'] = dropped_grad(o_, ext, loss)
                if BF is not None: loss = loss + bf_term(p_ss)
                step_opt(opt, loss, gn); sch.step(); step += 1
                if model.any4 and ext.get('use_pred') is not None and (step % 25 == 1): ss_trace.append((step, p_ss, float(ext['use_pred'].float().mean())))
                if A.data == 'person' and ramp == 0 and R66_SS[0] is not None and (step % 25 == 1): ss0_trace.append((step, p_ss) + R66_SS[0])   # r66 T1 record
                if step == 1: res['grad_reach_step1'] = grad_reach()
                if step % A.val_every == 0:
                    v = val(); g = np.array(gn[-A.val_every:]); gstat.append((step, float(np.median(g)), float((g > CLIP).mean()))); curve.append((step, v))
                    if BF is not None: bf_eval(step)
                    if A.record_batches: BH_LOG.append((step, BH.hexdigest()))
                    if A.snap_dir: Path(A.snap_dir).mkdir(parents=True, exist_ok=True); save_ckpt(Path(A.snap_dir) / f'{tag}_snap{step}.pt')
                    if model.any4: ss_at_val.append((step, p_ss, step >= ramp))
                    print(step, 'p_ss %.3f' % p_ss, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()}, flush=True)
                    eligible = step >= ramp
                    if eligible and v['objective'] < best - 1e-4: best, bad, best_step = v['objective'], 0, step; save_ckpt(RUNS / f'{tag}.pt')
                    elif eligible: bad += 1
                    if bad >= A.patience or step >= A.max_steps: break
                if A.stop_after and step >= A.stop_after: stop = True; break
        if A.stop_after and not (RUNS / f'{tag}.pt').exists() or (A.stop_after and best_step == 0): save_ckpt(RUNS / f'{tag}.pt')
        res['grad_reach_last'] = grad_reach(); res['ss_trace'] = ss_trace; res['ss_at_val'] = ss_at_val if model.any4 else None   # (step, p_ss of the last batch, eligible)
        res.update(val_best=best, best_step=best_step, steps=step, curve=curve, val_at_best=([c[1] for c in curve if c[0] == best_step] or [None])[0] if curve and best_step else None)
        if A.data == 'person': R66['ss0_trace'] = ss0_trace
    else:
        ol = init_pt; model.load_state_dict(torch.load(ol, map_location=DEV)); res['ol_ckpt_md5'] = C.fmd5(ol)
        olj = json.load(open(ol.with_suffix('.json'))); assert (olj.get('cfg4') or olj['cfg3']) == (model.cfg4 if model.any4 else model.cfg3), 'CL config differs from OL'
        res['init'] = olj.get('init')
        if BF is not None and BF['hold']: hold_eval(0, with_train=True)                    # 闭环起点的第 0 步基线
        params = apply_freeze(); res['r16']['lora'] = None
        res['r16']['n_trainable'] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        opt = torch.optim.AdamW(params, lr=A.lr_cl, weight_decay=0.01)
        rs = np.random.RandomState(A.seed + 100); real_dev = torch.as_tensor(devs / dev_sd, device=DEV).float()
        real_amp = torch.as_tensor(np.linalg.norm(np.concatenate([sg[i]['fine'][:, :3] for i in tr_ids]), axis=1), device=DEV).float(); amp_sd = float(real_amp.std())
        curve = []; masked = []; step_ckpts = []
        LB66 = None; TR66 = dict(n=0, pre_train=0, in_calls=0, in_train=0, post_train=0)
        if A.cl_eval:                                                                      # r66 T2: the inference legality bias (0 legal / -inf illegal)
            assert model.any4 and P3.FIT == C.FIT, 'r66: legality reference'
            LB66 = P3.legal_bias(np.load(P3.LEGAL_REF), DEV)
            R66.update(legal_ref=str(P3.LEGAL_REF), legal_ref_md5=C.fmd5(P3.LEGAL_REF), lbias_shape=list(LB66.shape), lbias_n_legal=int(torch.isfinite(LB66).sum()),
                       lbias_md5=hashlib.md5(LB66.detach().cpu().numpy().tobytes()).hexdigest(), rollout=dict(cfg=1.0, gsem=1.0, temp=1.0, reparam=True))
            if A.cl_mask_check:                                                            # gates only: the inference statements (rt_gencore.setup L108, gen_ld L124)
                _cs, _Kc = P3.load_classes(); _lib, _li = P3.library(_cs, _Kc, de=np.load(C.DUR_EDGES)); _lg, _cnt = P3.legal(_lib); _lbi = P3.legal_bias(_lg, DEV)
                R66['mask_check'] = dict(equal=bool(torch.equal(_lbi, LB66)), dtype=str(_lbi.dtype), shape=list(_lbi.shape), n_legal=int(torch.isfinite(_lbi).sum())); del _lib, _li

        def _hook66(k, d):
            TR66['in_calls'] += 1; TR66['in_train'] += int(model.training)
        for step in range(1, A.cl_steps + 1):
            _bi = rs.randint(0, len(Wtr), A.bs); rec_batch(_bi)
            o_c, ltf, _, _, nce_c, _, _, ext_c = P4M.tf_loss4(model, bank_tr, Ttr, Wtr[_bi], BM_t, null_p=NULL_P, sem_p=SEM_P, emb_w=EMB_W, p_ss=1.0)
            if A.drop_attr_losses:
                ltf = drop_obj(o_c, nce_c, ext_c)
                if step == 1: R82['dropped_grad']['cl_step1'] = dropped_grad(o_c, ext_c, ltf)
            _gi = rs.randint(1, len(Ttr['sid']), 32); rec_batch(_gi)
            g = torch.as_tensor(_gi, device=DEV)
            same = Ttr['sid'][g] == Ttr['sid'][g - 1]; g = torch.where(same, g, g + 1)
            prev = (Ttr['dir'][g - 1], Ttr['bk'][g - 1], Ttr['bl'][g - 1], Ttr['fine'][g - 1])
            if A.cl_eval:                                                                  # r66 T2: free rollout in eval mode with the inference legality bias
                TR66['pre_train'] += int(model.training); model.eval()
                out = P4M.rollout4(model, bank_tr, Ttr['sid'][g], Ttr['t'][g], Ttr['pose'][g], 32, meta['fmu'], meta['fsd'], BM, reparam=True, prev=prev, want_att=False,
                                   lbias=LB66, step_hook=_hook66)
                model.train(); TR66['post_train'] += int(model.training); TR66['n'] += 1
            else:
                out = P4M.rollout4(model, bank_tr, Ttr['sid'][g], Ttr['t'][g], Ttr['pose'][g], 32, meta['fmu'], meta['fsd'], BM, reparam=True, prev=prev, want_att=False)
            alive = (out['t'] < (bank_tr.len[Ttr['sid'][g]] - 1)[:, None])
            masked.append(float(1 - alive.float().mean())); am = alive.reshape(-1)
            gd = out['dev'].reshape(-1, 8)[am]; ga = (out['fine'][..., :3].norm(dim=-1).reshape(-1, 1) / amp_sd)[am]
            rd = real_dev[torch.randint(0, len(real_dev), (1024,), device=DEV)]; ra = real_amp[torch.randint(0, len(real_amp), (1024,), device=DEV)][:, None] / amp_sd
            lm = mmd(gd, rd) + mmd(ga, ra)
            if A.cl_eval and step == 1:                                                    # r66 record: the rollout term alone reaches the trainable parameters (no RNG use)
                _tp = [p for p in model.parameters() if p.requires_grad]; _gg = [x for x in torch.autograd.grad(lm, _tp, retain_graph=True, allow_unused=True) if x is not None]
                R66['cl_step1'] = dict(lm=float(lm), ltf=float(ltf), lm_finite=bool(torch.isfinite(lm)), n_trainable_tensors=len(_tp), n_lm_grad_tensors=len(_gg),
                                       n_lm_grad_nonzero=int(sum(int(bool(x.abs().sum() > 0)) for x in _gg)), lm_grad_norm=float(torch.sqrt(sum((x.double() ** 2).sum() for x in _gg))),
                                       lm_grad_finite=bool(all(bool(torch.isfinite(x).all()) for x in _gg)), illegal_cells_in_rollout=int((~torch.isfinite(LB66[out['dir'], out['bk']])).sum()))
                del _gg
            loss = ltf + A.beta * lm
            if BF is not None: loss = loss + 0.0 + bf_term(1.0)                             # 原脚本的求和顺序（(ltf + β·lm) + 0.0 + bf）
            step_opt(opt, loss, gn)
            if step == 1: res['grad_reach_step1'] = grad_reach()
            if step % A.val_every == 0 or step == A.cl_steps:
                v = val(); g_ = np.array(gn[-A.val_every:]); gstat.append((step, float(np.median(g_)), float((g_ > CLIP).mean()))); curve.append((step, v, float(lm)))
                print(step, round(v['objective'], 3), round(float(lm), 4), 'masked %.3f' % np.mean(masked[-A.val_every:]), flush=True)
                if BF is not None: bf_eval(step)
                if A.record_batches: BH_LOG.append((step, BH.hexdigest()))
            if step % A.val_every == 0 or step == A.cl_steps: step_ckpts.append(save_step_ckpt(step))
            if A.stop_after and step >= A.stop_after: break
        R66['mode_trace'] = TR66
        save_ckpt(RUNS / f'{tag}.pt'); res.update(curve=curve, val_final=curve[-1][1] if curve else None, cl_masked_frac=float(np.mean(masked)), step_ckpts=step_ckpts)
    R82['n_trainable'] = int(sum(p.numel() for p in model.parameters() if p.requires_grad)); R82['script_md5'] = C.fmd5(__file__); res['r82'] = R82
    res['r79_beat_log'] = None
    res['r79a1_bf_log'] = BF['log'] if BF else None
    S9['beat_holdout_log'] = BF['hlog'] if BF else None
    S9['sem_zero_banks'] = SEMZ; S9['lr'] = dict(lr=A.lr, lr_cl=A.lr_cl, warmup=A.warmup); S9['seed'] = A.seed
    if A.record_batches: BH_LOG.append(('end', BH.hexdigest())); S9['batch_md5'] = BH_LOG
    from gauhead import runtime as RTX
    res.update(grad_stats=gstat, grad_median_all=float(np.median(gn)), clip_frac_all=float((np.array(gn) > CLIP).mean()), secs=time.time() - t0,
               ckpt_md5=C.fmd5(RUNS / f'{tag}.pt'), finite=bool(np.isfinite(gn).all()), state_md5=sd_md5(model), threads=RTX.thread_record(),
               redirect=redir, sentinel=RD.STATE['sentinel'])
    json.dump(res, open(RUNS / f'{tag}.json', 'w'), indent=1, default=float)
    write_cfg(RUNS / f'{tag}.cfg_args.json', A, dict(redirect=redir))
    print(json.dumps({k: v for k, v in res.items() if k not in ('curve', 'dev_sd', 'grad_stats', 'fmu', 'fsd', 'Ttr_md5', 'Tva_md5', 'code_md5', 'criteria', 'ss_trace', 'redirect')}, default=float))


if __name__ == '__main__':
    main()
