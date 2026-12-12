#!/usr/bin/env python3
"""逐人形态量③与门 G-ATTR80。

子命令
  persons  生产进程。对 r40 的 22 人新分片（--shards，步骤 7 产物），每段由姿态重算三轴运动量 A = log(低通角速度均方根 + 1)（俯仰 / 横向 / 侧倾），
           再按此人 ft_tr 段的均值 / 标准差标准化：Z = where(ok, (A − mu_p) / sd_p, 0)。输出 --out（npz：keys = person|unit|a、off、A、Z、ok、role，
           persons、mu_p、sd_p、n_p）与同名 .json。不写任何分片。
           语句出处：A 与 ok = r75_axisattr/scripts/r75_attr.py new_span / axis_attrs（import 原模块调用，不复制）；mu_p / sd_p / Z 同 r75_attr.py persons
           第 29–33 行的语句。
           【与原设计的差别】③ 写“在新分片上用 r75_attr.py persons 的同一语句重算”。但核对发现新分片（与旧 r40 分片相同）里的
           attA 是旧 P4-ATTR 量（YD、log(ns+1)、logpeak），不是 r75 的三轴运动量；r75_attr.py persons 读的是 r75 第一版分片 D75/b4 的 attA（由
           r75_attr.py persons 从姿态重算）。只套 r75_attr.py persons 的语句会把错的量标准化。本程序因此先照 r75_attr.new_span 从姿态重算 A，再照它标准化；
           旧 YD 复算对分片 attA[:, 0] 的最大差记进 json（r75 同一门）。
  verify   门进程：①两文件 md5 = r75.ATTR 清单（C75/out/R75_ATTR.md5）；② md5 = r75.V2.ATTRFIX 清单（C75/out/R75_V2_ATTR_fix.md5）
           里的值；新 AB 分片（--ab_index）按键 person|unit|a 全部能在②里找到且 att_ok 逐位相同；③（--persons_attr）与 D75/b4v2/<P>.pkl 的 attZ / attA /
           att_ok 逐段逐位相同（只有本门进程打开 b4v2）。不过 rc 3。"""
import sys, json, time, pickle, argparse, hashlib
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
from gauhead import config as CF                                                           # noqa: E402

fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()


def persons_list(split_json):
    return sorted(json.load(open(split_json))['persons'])


def cmd_persons(A):
    out = Path(A.out); out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or out.with_suffix('.json').exists(): raise SystemExit(f'refusing to overwrite {out}')
    from gtlib.sg import r75_attr as R75                      # noqa: E401  (axis_attrs / new_span / _pat，只读 import)
    pat = R75._pat(); st = json.load(open(Path(A.attr_dir) / 'out' / CF.FN('attr_stats'))); MU, SD = np.asarray(st['MU'], np.float64), np.asarray(st['SD'], np.float64)
    keys, role, AA, ZZ, OK, off = [], [], [], [], [], [0]; P = persons_list(A.split_json); mu_p, sd_p, n_p = [], [], []; g = dict(old_yd_maxdiff=0.0, ok_changed=0, n_spans=0)
    t0 = time.time()
    for p in P:
        d = pickle.load(open(Path(A.shards) / f'{p}.pkl', 'rb')); assert d['person'] == p
        rows = []
        for s in d['spans']:
            Anew, _, ok, dd, ch = R75.new_span(s, MU, SD, pat.lowpass)                       # r75_attr.py:63-68（参照说话人单位的 Z 不用）
            g['old_yd_maxdiff'] = max(g['old_yd_maxdiff'], dd); g['ok_changed'] += ch; g['n_spans'] += 1; rows.append((s, Anew, ok))
        tr = [(a, o) for s, a, o in rows if s['role'] == 'ft_tr']; assert tr, p
        Atr = np.concatenate([a for a, _ in tr]); oktr = np.concatenate([o for _, o in tr])
        mu = Atr[oktr].mean(0); sd = Atr[oktr].std(0); assert oktr.sum() >= 30 and (sd > 1e-6).all(), (p, int(oktr.sum()), sd)
        for s, a, o in rows:
            z = np.where(o[:, None], (np.nan_to_num(a) - mu) / sd, 0.0).astype(np.float64)
            keys.append(f"{p}|{s['unit']}|{int(s['a'])}"); role.append(s['role']); AA.append(a); ZZ.append(z); OK.append(o); off.append(off[-1] + len(a))
        mu_p.append(mu); sd_p.append(sd); n_p.append(int(oktr.sum()))
    assert len(set(keys)) == len(keys)
    np.savez(out, keys=np.asarray(keys), role=np.asarray(role), off=np.asarray(off), A=np.concatenate(AA), Z=np.concatenate(ZZ), ok=np.concatenate(OK),
             persons=np.asarray(P), mu_p=np.asarray(mu_p), sd_p=np.asarray(sd_p), n_p=np.asarray(n_p))
    info = dict(kind='r80_persons_attr_v2', out=str(out), out_md5=fmd5(out), persons=len(P), n_spans=len(keys), shards=str(A.shards), attr_stats=str(Path(A.attr_dir) / 'out' / CF.FN('attr_stats')),
                gate_r75=dict(g, PASS=bool(g['old_yd_maxdiff'] <= 1e-9 and g['ok_changed'] == 0)), statements='r75_attr.new_span (A, ok from pose) + r75_attr2.cmd_persons (mu_p / sd_p over ft_tr, Z)',
                script_md5=fmd5(Path(__file__).resolve()), r75_attr_md5=fmd5(R75.__file__), secs=round(time.time() - t0, 1))
    json.dump(info, open(out.with_suffix('.json'), 'w'), indent=1); print(json.dumps(info, indent=1), flush=True)
    if not info['gate_r75']['PASS']: sys.exit(3)


def manifest_md5(path, name):
    for ln in open(path):
        parts = ln.split()
        if len(parts) >= 2 and parts[1].endswith(name): return parts[0]
    return None


def cmd_verify(A):
    if Path(A.out).exists(): raise SystemExit(f'{A.out} exists')
    t0 = time.time(); R = {}
    seg, sts = Path(A.attr_dir) / 'out/attr_seg.npz', Path(A.attr_dir) / 'out' / CF.FN('attr_stats')
    m1 = {n: manifest_md5(A.r75_attr_manifest, n) for n in ('attr/out/attr_seg.npz', 'attr/out/' + CF.FN('attr_stats'))}
    R['one'] = dict(attr_seg=fmd5(seg), attr_stats=fmd5(sts), manifest=m1, PASS=bool(fmd5(seg) == m1['attr/out/attr_seg.npz'] and fmd5(sts) == m1['attr/out/' + CF.FN('attr_stats')]))
    m2 = manifest_md5(A.r75_v2_manifest, 'hdtf_attr_v2.npz'); h2 = fmd5(A.hdtf_attr)
    tab = np.load(A.hdtf_attr); idx = {str(k): i for i, k in enumerate(tab['keys'])}; toff = tab['off']; tok = tab['ok']
    ix = json.load(open(A.ab_index)); n_sp = 0; miss = []; okdiff = []
    for p in sorted(ix['persons']):
        d = pickle.load(open(Path(A.ab_shards) / Path(ix['persons'][p]['file']).name, 'rb'))
        for s in d['spans']:
            k = f"{p}|{s['unit']}|{int(s['a'])}"; n_sp += 1
            if k not in idx: miss.append(k); continue
            i = idx[k]
            if not np.array_equal(tok[int(toff[i]):int(toff[i + 1])], np.asarray(s['att_ok'], bool)): okdiff.append(k)
    R['two'] = dict(md5=h2, manifest=m2, prefix_a45124ee=h2.startswith('a45124ee'), n_ab_spans=n_sp, missing=miss[:10], n_missing=len(miss), att_ok_differ=okdiff[:10],
                    n_att_ok_differ=len(okdiff), PASS=bool(h2 == m2 and h2.startswith('a45124ee') and not miss and not okdiff and n_sp > 0))
    t3 = np.load(A.persons_attr); i3 = {str(k): i for i, k in enumerate(t3['keys'])}; o3 = t3['off']; bad = []; n3 = 0
    for p in persons_list(A.split_json):
        d = pickle.load(open(Path(A.b4v2) / f'{p}.pkl', 'rb'))
        for s in d['spans']:
            k = f"{p}|{s['unit']}|{int(s['a'])}"; n3 += 1
            if k not in i3: bad.append((k, 'missing')); continue
            sl = slice(int(o3[i3[k]]), int(o3[i3[k] + 1]))
            for f, col in (('attZ', 'Z'), ('attA', 'A'), ('att_ok', 'ok')):
                x = np.asarray(s[f]); y = t3[col][sl]
                same = np.array_equal(x, y, equal_nan=True) if x.dtype.kind == 'f' else np.array_equal(x.astype(bool), y.astype(bool))
                if not same or x.shape != y.shape: bad.append((k, f))
    R['three'] = dict(persons_attr=A.persons_attr, persons_attr_md5=fmd5(A.persons_attr), n_spans_b4v2=n3, n_keys_persons_attr=len(i3), differ=bad[:10], n_differ=len(bad),
                      PASS=bool(not bad and n3 == len(i3)))
    R['PASS'] = bool(R['one']['PASS'] and R['two']['PASS'] and R['three']['PASS']); R['secs'] = round(time.time() - t0, 1); R['gate'] = 'G-ATTR80'
    json.dump(R, open(A.out, 'w'), indent=1); print(json.dumps({k: (v['PASS'] if isinstance(v, dict) else v) for k, v in R.items()}), flush=True)
    if not R['PASS']: sys.exit(3)


def main():
    ap = argparse.ArgumentParser(description='r80 逐人形态量③（persons）与 G-ATTR80（verify）')
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('persons', help='生产：由新 r40 分片的姿态重算三轴运动量并按此人 ft_tr 标准化')
    a.add_argument('--shards', default=str(CF.NEW['person_shards']), help='r40 新分片目录（<P>.pkl）')
    a.add_argument('--split_json', default=str(CF.J / 'r40_multiid/out/SPLIT_R40.json'), help='22 人名单')
    a.add_argument('--attr_dir', default=str(CF.NEW['attr_dir']), help='①所在目录（只读其 attr_norm.json 的 MU / SD，给 new_span 的参照说话人单位 Z 用，结果不存）')
    a.add_argument('--out', default=str(CF.NEW['person_attr']), help='输出 npz（旁边写 .json）')
    v = sub.add_parser('verify', help='门 G-ATTR80')
    v.add_argument('--attr_dir', default=str(CF.NEW['attr_dir']), help='①'); v.add_argument('--r75_attr_manifest', default=str(CF.C75 / 'out/R75_ATTR.md5'), help='r75 属性文件的 md5 清单')
    v.add_argument('--hdtf_attr', default=str(CF.NEW['hdtf_attr']), help='②'); v.add_argument('--r75_v2_manifest', default=str(CF.C75 / 'out/R75_V2_ATTR_fix.md5'), help='r75 v2 修正后属性文件的 md5 清单')
    v.add_argument('--ab_index', default=str(CF.D80 / 'b4' / CF.FN('ab_index')), help='新 AB 分片索引'); v.add_argument('--ab_shards', default=str(CF.NEW['hdtf_shards']), help='新 AB 分片目录')
    v.add_argument('--persons_attr', required=True, help='③（persons 子命令的产物）'); v.add_argument('--b4v2', default=str(CF.D75 / 'b4v2'), help='r75 第二版逐人分片（只在本门进程里打开）')
    v.add_argument('--split_json', default=str(CF.J / 'r40_multiid/out/SPLIT_R40.json'), help='22 人名单'); v.add_argument('--out', required=True, help='门结果 json')
    A = ap.parse_args()
    from gtlib import paths as _gtp; _gtp.set_split_file(A.split_json)                      # library functions read the same split file
    {'persons': cmd_persons, 'verify': cmd_verify}[A.cmd](A)
    from gauhead.arguments import write_cfg                                                 # noqa: E402  T4：配置记录（两个子命令都写，在 --out 旁边）
    write_cfg(Path(A.out).with_suffix('.cfg_args.json'), A)


if __name__ == '__main__':
    main()
