#!/usr/bin/env python3
"""拟合段 token 库 G4LIB 的新入口。

用途：冻结的 E3 闭环生成器（<e3_runs>/<arm>_<cl_tag>_s<seed>）在全部 697 个拟合段（split 0–6）上各生成 nd 次（解码 = 音频 CFG 1.5、g_sem 3、own0 扩展键、
      合法掩码、τ 1），记录每个 token 的类别 / bk / bl / fine / 姿态 / 形态量 z / 库行号，作为实现层 LD 的训练集。
输入：E3 检查点、片段库（类别表、em_seg、形态量表①）、合法掩码、参照说话人语义帧——经 --参数 与 gauhead/redirect.py。
输出：<out>/token_lib_s<seed>.npz（键与原文件相同）与 .json（kind 同原脚本，多 redirect / sentinel / cl_tag / threads）。已存在则拒绝。
语句与原脚本相同（逐句照抄），只改：输出目录来自 --out；
      检查点目录来自 --e3_runs、名中阶段来自 --cl_tag；不调 rt_common.check_in()（输入 md5 核对，已去掉）。生成与检索全部 import 冻结的 p4_model / p4_gen。
等价门：--paths original --max_spans 120 与原脚本 --max_spans 120（输出目录 RT/r10/lib 另行隔离）同机同线程逐位（G-EQ-OFF 第 9 项）。
"""
import sys, json, time, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from gauhead import runtime as _RT; sys.path.pop(0); _RT.early_env(__file__, sys.argv[1:]) if __name__ == '__main__' else None   # T2：import numpy 之前；不给新参数时只执行无副作用的空操作
import numpy as np
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
from gauhead import config as CF                                                           # noqa: E402
from gauhead.arguments import PathParams, AuditParams, write_cfg, PipelineParams, RootParams, apply_roots   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description='r80 S8.5 G4LIB（rt_lib_gen.py 的参数化入口）')
    pp = PathParams(ap, lib='p4l'); au = AuditParams(ap); PipelineParams(ap); RootParams(ap, model_path=False)
    g = ap.add_argument_group('本程序')
    g.add_argument('--seed', type=int, required=True, help='E3 种子（也定 chunk 随机数 LIB_SEED + 1000 seed + chunk）')
    g.add_argument('--e3_runs', required=True, help='E3 检查点目录'); g.add_argument('--arm', default='E3', help='检查点名前缀')
    g.add_argument('--cl_tag', default='cl', choices=['cl', 'cl1'], help='检查点名中的阶段（cl / 退回单阶段的 cl1）')
    g.add_argument('--chunk_spans', type=int, default=120, help='每块段数（按长度排序后切块）'); g.add_argument('--nd', type=int, default=2, help='每段生成次数')
    g.add_argument('--max_spans', type=int, default=0, help='>0 时只用前 N 个拟合段（门 / 冒烟）')
    g.add_argument('--out', required=True, help='输出目录（token_lib_s<seed>.npz / .json）')
    A = ap.parse_args()
    _RT.check_parsed(A, __file__); _RT.apply_device(A, CF.J); apply_roots(ap, A)                      # T2：设备（载入冻结库之前）与数据根；不给新参数时只执行无副作用的空操作
    from gtlib.rt import rt_common as K                                                                   # noqa: E402  (原脚本的 import 顺序；只取常量 CFG / GSEM / log / dump / fmd5)
    from gauhead import common as CM, redirect as RD, runtime as RTX
    mods = CM.load_lib(A.lib); P3, C, torch, PM, P4C, P4M = mods['P3'], mods['C'], mods['torch'], mods['PM'], mods['P4C'], mods['P4M']
    from gtlib.core import p4_gen as PG                                                                     # noqa: E402
    redir = RD.install(pp.extract(A), C, P3, P4C, mods['lib_dir'])
    DEV = PM.DEV; LIB_SEED = CF.LIB_SEED
    outd = Path(A.out); outd.mkdir(parents=True, exist_ok=True); out = outd / f"{CF.FN('token_lib_prefix')}{A.seed}.npz"
    CM.no_clobber([out, out.with_suffix('.json')], A.allow_overwrite)
    # ---------------- 原脚本语句（逐句）
    t0 = time.time(); PG.guard_emt()
    D = C.data(); meta = D.meta; de = np.load(C.DUR_EDGES)
    ids_all = [s['j'] for s in D.spans if s['split'] in P3.FIT]; assert len(ids_all) == 697 and not {D.spans[j]['split'] for j in ids_all} & {7, 8, 9}
    if A.max_spans: ids_all = ids_all[:A.max_spans]
    c_slot, Kc = P3.load_classes(); lib, linfo = P3.library(c_slot, Kc, de=de); lg, cnt = P3.legal(lib); at = P4C.load_attr(None); lib4 = P4C.library4(lib, linfo, at)
    runs = Path(A.e3_runs); js = json.load(open(runs / f'{A.arm}_{A.cl_tag}_s{A.seed}.json'))
    model, dev_sd, bm, fmu, fsd, ck = P4M.load4(runs / f'{A.arm}_{A.cl_tag}_s{A.seed}.pt', runs / f'{A.arm}_{A.cl_tag}_s{A.seed}.json')[:6]
    assert model.extra_attrs and not P4M.flags_off(model)
    lb = P3.legal_bias(lg, DEV)
    order = sorted(ids_all, key=lambda j: (D.spans[j]['n'], j)); chunks = [order[i:i + A.chunk_spans] for i in range(0, len(order), A.chunk_spans)]
    TK = {k: [] for k in ('span', 'stream', 'draw', 't', 'dur', 'cls', 'bk', 'bl', 'fine', 'pose', 'att', 'ix')}; ST_ = {k: [] for k in ('span', 'draw', 'n', 'cover')}
    nq = 0; nfb = 0; sid_off = 0
    for ci, ids in enumerate(chunks):
        nsp = len(ids); nd = A.nd; T = np.array([D.spans[j]['n'] for j in ids]); NU = int(max(T) // 6 + C.NU_PAD)
        frs = [C.frames(j, es=True) for j in ids]; fuse = PM.add_sem(frs, ids, 'true')
        bank0 = PM.BankSem([f for f in frs for _ in range(nd)], meta, dev_sd, es=False, sem=False); pose0 = bank0.L1[bank0.start] + bank0.OFF[bank0.start]
        bank = PM.BankSem([f for f in fuse for _ in range(nd)], meta, dev_sd, es=True, sem=model.sem_on)
        Bn = nsp * nd; sid = torch.arange(Bn, device=DEV); t0_ = torch.zeros(Bn, dtype=torch.long, device=DEV)
        torch.manual_seed(LIB_SEED + 1000 * A.seed + ci)
        with torch.no_grad():
            o = P4M.rollout4(model, bank, sid, t0_, pose0, NU, fmu, fsd, bm, temp=C.TAU, cfg=K.CFG, gsem=K.GSEM, lbias=lb, want_ehat=model.emb_on)
        tt = o['t'].cpu().numpy(); du = o['dur'].cpu().numpy(); Tb = np.repeat(T, nd); valid = tt < Tb[:, None]
        cover = ((tt[:, -1] + du[:, -1]) >= Tb)
        Fi = o['fine'].detach().cpu().numpy(); dr = o['dir'].cpu().numpy(); bk = o['bk'].cpu().numpy(); bl = o['bl'].cpu().numpy(); P0 = o['pose'].cpu().numpy()
        Zq = o['att'].cpu().numpy().astype(np.float64)
        q0, f0 = lib4.n_query, lib4.n_fallback
        co, ix = PG.retrieve(model, lib, lib4, Fi, dr, bk, valid, ('own', 0.0), None, None, Zq)
        nq += lib4.n_query - q0; nfb += lib4.n_fallback - f0
        for b in range(Bn):
            vb = valid[b]; i = b // nd; d = b % nd; nv = int(vb.sum()); s_ = sid_off + b
            TK['span'].append(np.full(nv, ids[i], np.int32)); TK['stream'].append(np.full(nv, s_, np.int32)); TK['draw'].append(np.full(nv, d, np.int8))
            for kk, arr in (('t', tt), ('dur', du), ('cls', dr), ('bk', bk), ('bl', bl)): TK[kk].append(arr[b][vb].astype(np.int32))
            TK['fine'].append(Fi[b][vb].astype(np.float32)); TK['pose'].append(P0[b][vb].astype(np.float32)); TK['att'].append(Zq[b][vb].astype(np.float32))
            TK['ix'].append(ix[b][vb].astype(np.int32))
            ST_['span'].append(ids[i]); ST_['draw'].append(d); ST_['n'].append(int(T[i])); ST_['cover'].append(bool(cover[b]))
        sid_off += Bn
        K.log('seed', A.seed, 'chunk', ci, '/', len(chunks), 'spans', nsp, 'NU', NU, 'cover', float(cover.mean()), 'fallbacks', nfb, round(time.time() - t0, 1), 's')
        del bank, bank0, o
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    tok = {k: np.concatenate(v) for k, v in TK.items()}; strm = {k: np.asarray(v) for k, v in ST_.items()}
    ill = ~lg[tok['cls'], tok['bk']]
    np.savez(out, **{f'tok_{k}': v for k, v in tok.items()}, **{f'str_{k}': v for k, v in strm.items()}, lib_n=np.int64(len(lib.LF)), legal=lg)
    info = dict(kind='r10_fit_token_library', seed=A.seed, ckpt=ck, ckpt_json_cl=js.get('ckpt_md5'), nd=A.nd, n_spans=len(ids_all), n_streams=int(len(strm['span'])),
                n_tokens=int(len(tok['t'])), cover_share=float(strm['cover'].mean()), queries=int(nq), fallbacks=int(nfb), illegal=int(ill.sum()), lib_n=int(len(lib.LF)),
                lib_splits=list(P3.FIT), chunk_spans=A.chunk_spans, chunk_seed=f'{LIB_SEED} + 1000 seed + chunk', cfg=K.CFG, gsem=K.GSEM, tau=C.TAU, decode='own0 (ExtLib.paths_x)',
                out=str(out), out_md5=K.fmd5(out), criterion=K.CRIT_MD5, code=dict(build_token_lib_py=K.fmd5(Path(__file__).resolve())),
                secs=round(time.time() - t0, 1), cl_tag=A.cl_tag, e3_runs=str(runs), max_spans=A.max_spans, redirect=redir, sentinel=RD.STATE['sentinel'],
                threads=RTX.thread_record())
    K.dump(info, out.with_suffix('.json')); K.log('wrote', out, info['out_md5'], json.dumps({k: info[k] for k in ('n_streams', 'n_tokens', 'cover_share', 'fallbacks', 'illegal', 'secs')}))
    write_cfg(out.with_suffix('.cfg_args.json'), A)                                         # T1：token_lib_s<seed>.cfg_args.json（产物写完之后）


if __name__ == '__main__':
    main()
