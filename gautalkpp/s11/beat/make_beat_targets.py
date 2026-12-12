#!/usr/bin/env python3
"""留出 BEAT 说话人的生成目标片段文件。处理器、门 / 读数进程。

用途：把第 9 步写出的 BEAT 完整输入分片
      里留出说话人的整段录音，写成 synthesize_motion.py 的 targets()（= r40_gen.py:57-61）能读的人物分片 <out>/<P>.pkl：
        person = P；spans = 该人的每段录音，role 'test'（帧、segs、nseg、unit、a、n、off 原样）；另有同一批片段以 role 'ft_tr' 复写一次（只为 targets() 取
        “ft_tr 片段按帧加权的平均 off”：BEAT 没有单独的微调段，这里 = 该人全部录音 off 的按帧加权平均；偏离 HDTF 的 NOLEAK 取法，照实写）。
      另写 <out>/SPLIT_BEAT.json（{persons: {P: {group: 0}}}，生成入口的分组文件；组 0 = 不属于 HDTF 三组）与 <out>/persons_beat.npz
      （persons、mu_p、sd_p：BEAT_TAB.npz 的 spk_mu / spk_sd，即 BEAT 分片里三轴形态量按说话人标准化用的同一组数，prepare_beat.py:261；
      --query_attr_units ref 时生成入口用它把形态量换回参照说话人单位）。
输入只读；输出已存在则拒绝。语义帧 17:39 在新链分片里必须全 0（断言；旧链冒烟分片不核）。"""
import sys, json, argparse, pickle, hashlib, copy
from pathlib import Path
import numpy as np
_REPO = str(Path(__file__).resolve().parents[2])
if _REPO not in sys.path: sys.path.append(_REPO)
import gtlib, gtlib.paths                                                                  # noqa: E402,F401  (gtlib.runtime：设备开关；根目录参数)
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
HOLD = ('2_scott', '21_ayana', '7_sophie')


def main():
    ap = argparse.ArgumentParser(description='留出 BEAT 说话人的生成目标片段文件')
    ap.add_argument('--beatfull', required=True, help='BEAT 完整输入分片 pkl（新链 BEATFULL80.pkl；旧链冒烟用 r79 beat_full.pkl 副本）')
    ap.add_argument('--beat_tab', default=gtlib.paths.src('RT/r80_noqwen/s9/beat_src/beat/BEAT_TAB.npz'), help='BEAT_TAB.npz（spk_mu / spk_sd）')
    ap.add_argument('--persons', default=','.join(HOLD), help='留出说话人，逗号分隔')
    ap.add_argument('--check_sem_zero', action='store_true', help='断言语义帧 17:39 全 0（新链分片必须给）')
    ap.add_argument('--out', required=True, help='输出目录')
    A = ap.parse_args(); out = Path(A.out)
    if out.exists() and any(out.iterdir()): raise SystemExit(f'{out} exists and is not empty')
    out.mkdir(parents=True, exist_ok=True); P = [p for p in A.persons.split(',') if p]
    d = pickle.load(open(A.beatfull, 'rb')); tab = np.load(A.beat_tab); spk = [str(x) for x in tab['spk_names']]; rec = dict(beatfull=A.beatfull, beatfull_md5=fmd5(A.beatfull),
                                                                                                               beat_tab=A.beat_tab, beat_tab_md5=fmd5(A.beat_tab), persons={})
    for p in P:
        sp = [s for s in d['spans'] if s['person'] == p]; assert sp, p
        if A.check_sem_zero: assert all(float(np.abs(np.asarray(s['frames']['sem'])[:, 17:39]).max()) == 0.0 for s in sp), (p, 'sem 17:39 not zero')
        test = []; ft = []
        for s in sp:
            t = {k: v for k, v in s.items()}; t['role'] = 'test'; test.append(t)
            f = {k: v for k, v in s.items()}; f['role'] = 'ft_tr'; ft.append(f)
        assert all(int(s['nseg']) >= 17 for s in test)
        pickle.dump(dict(person=p, spans=test + ft, source=rec['beatfull'], source_md5=rec['beatfull_md5'],
                         note='留出 BEAT 说话人目标片段（s11/beat/make_beat_targets.py）；ft_tr = 同一批录音，只为 targets() 取平均 off'), open(out / f'{p}.pkl', 'wb'))
        rec['persons'][p] = dict(recordings=[s['unit'] for s in sp], n_frames=[int(s['n']) for s in sp], n_aff_windows=int(sum((np.asarray(s['kind']) == 1).sum() for s in sp if 'kind' in s)),
                                 file=str(out / f'{p}.pkl'), md5=fmd5(out / f'{p}.pkl'))
    json.dump(dict(persons={p: dict(group=0) for p in P}, note='留出 BEAT 说话人；组 0 = 不属于 HDTF 三组'), open(out / 'SPLIT_BEAT.json', 'w'), indent=1)
    idx = [spk.index(p) for p in P]
    np.savez(out / 'persons_beat.npz', persons=np.asarray(P), mu_p=np.asarray(tab['spk_mu'])[idx].astype(np.float64), sd_p=np.asarray(tab['spk_sd'])[idx].astype(np.float64))
    rec.update(split=str(out / 'SPLIT_BEAT.json'), split_md5=fmd5(out / 'SPLIT_BEAT.json'), persons_attr=str(out / 'persons_beat.npz'), persons_attr_md5=fmd5(out / 'persons_beat.npz'))
    json.dump(rec, open(out / 'TARGETS_BEAT.json', 'w'), indent=1); print(json.dumps({p: v['n_aff_windows'] for p, v in rec['persons'].items()}), flush=True)


if __name__ == '__main__':
    main()
