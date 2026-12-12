#!/usr/bin/env python3
"""S8.0 参照说话人语义帧去大语言模型表（处理器）。

用途：由不含 Qwen 数值的三个 part 文件重组参照说话人语义帧，列 17:39（原 Qwen 词向量 PCA16 与句级概率）恒为 0。
输入：--part_dir 下的 part_L.npy（uint8 [1253655, 17]）、part_hw.npy（uint8 [1253655]）、part_sent.npy（int32 [1253655]，≥ 0 = 在 ASR 句内）；
      --spans（ob_base_r1/cache/spans.json：先按 split 选 span，再只对 split 0–7 的帧区间切片读取，split 8 行从不读）。
输出：--out（float16 [1253655, 41]）：0:17 = part_L、39 = (part_sent ≥ 0)、40 = part_hw、17:39 = 0；split 8 行全 0。
      旁边写 <out>.json：输出 md5、各 part 文件 split 0–7 行切片的数组 md5（不对含 split 8 行的源文件做整文件哈希）、行数。已存在则拒绝。
语句（X[:, 0:17] = L；has = SI >= 0；X[:, 39] = has；X[:, 40] = HW；有限性断言），
      去掉 X[:, 17:33] = Dd 与 X[has, 33:39] = P[SI[has]] 两项；行范围按 spans.json 只取 split 0–7（r80_common.frame_ranges 的写法）。
门：G-SEM80（门进程）核对 split 0–7 全部行上 0:17、39、40 与 semantic_frames.npy 逐位相同，17:39 全 0，split 8 行全 0。"""
import sys, json, time, argparse, hashlib
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
from gauhead import config as CF                                                           # noqa: E402

fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()


def frame_ranges(spans, splits):
    """[(a, b)] 帧区间：只含 split ∈ splits 的 span（spans.json 的 fstart / n / split，索引标签，不读数据列）"""
    return [(int(f), int(f + n)) for f, n, s in zip(spans['fstart'], spans['n'], spans['split']) if int(s) in splits]


def main():
    ap = argparse.ArgumentParser(description='r80 S8.0 参照说话人语义帧去大语言模型表（sem_assemble.py 去掉 D、P 两项）')
    ap.add_argument('--part_dir', default=str(CF.J / 'sg/p3/sem/feats'), help='part_L.npy / part_hw.npy / part_sent.npy 所在目录（这三个文件不含 Qwen 数值）')
    ap.add_argument('--spans', default=str(CF.J / 'ob_base_r1/cache/spans.json'), help='参照说话人 span 表（split 标签、帧起点、帧数）')
    ap.add_argument('--splits', default='0-7', help='写入的 split 范围（其余行保持 0；split 8 / 9 不许出现在这里）')
    ap.add_argument('--out', default=str(CF.R8 / 'sem/sem_noq.npy'), help='输出 float16 [1253655, 41]')
    A = ap.parse_args()
    a, b = (int(x) for x in A.splits.split('-')); splits = tuple(range(a, b + 1)); assert not set(splits) & {8, 9}, 'split 8 / 9 never written'
    out = Path(A.out); out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or out.with_suffix('.json').exists(): raise SystemExit(f'refusing to overwrite {out}')
    t0 = time.time(); sp = json.load(open(A.spans)); N = int(sum(sp['n'])); assert N == CF.NF_ALL and not (np.asarray(sp['split']) == 9).any()
    pd = Path(A.part_dir)
    L = np.load(pd / 'part_L.npy', mmap_mode='r'); HW = np.load(pd / 'part_hw.npy', mmap_mode='r'); SI = np.load(pd / 'part_sent.npy', mmap_mode='r')
    assert L.shape == (N, 17) and HW.shape == (N,) and SI.shape == (N,)
    X = np.zeros((N, 41), np.float16); R = frame_ranges(sp, splits); h = {k: hashlib.md5() for k in ('part_L', 'part_hw', 'part_sent')}
    for fa, fb in R:                                                                        # 只在 split 0–7 帧区间上
        l = np.asarray(L[fa:fb]); hw = np.asarray(HW[fa:fb]); si = np.asarray(SI[fa:fb])
        X[fa:fb, 0:17] = l; has = si >= 0; X[fa:fb, 39] = has; X[fa:fb, 40] = hw
        h['part_L'].update(np.ascontiguousarray(l).tobytes()); h['part_hw'].update(np.ascontiguousarray(hw).tobytes()); h['part_sent'].update(np.ascontiguousarray(si).tobytes())
    assert np.isfinite(X.astype(np.float32)).all()
    np.save(out, X)
    fs = np.asarray(sp['split'])[np.repeat(np.arange(len(sp['n'])), sp['n'])]
    info = dict(kind='r80_s8_sem_noq', out=str(out), out_md5=fmd5(out), shape=list(X.shape), dtype='float16', splits_written=list(splits),
                n_rows_written=int(sum(fb - fa for fa, fb in R)), n_spans_written=len(R), n_rows_split8=int((fs == 8).sum()),
                cols=dict(L='0:17 = part_L', zero='17:39 = 0 (Qwen word PCA16 + sentence P removed)', has_text='39 = part_sent >= 0', has_word='40 = part_hw'),
                source_slice_md5={k: v.hexdigest() for k, v in h.items()}, source_slice_rule='md5 of the concatenated split 0-7 frame slices (span order); no whole-file hash of files with split-8 rows',
                part_dir=str(pd), spans=str(A.spans), script_md5=fmd5(Path(__file__).resolve()), secs=round(time.time() - t0, 1),
                statement='sg/p3/sem/scripts/sem_assemble.py:41-43 without X[:,17:33]=Dd and X[has,33:39]=P[SI[has]]')
    json.dump(info, open(out.with_suffix('.json'), 'w'), indent=1)
    from gauhead.arguments import write_cfg                                                 # noqa: E402  T4：配置记录
    write_cfg(out.with_suffix('.cfg_args.json'), A)
    print(json.dumps(info, indent=1), flush=True)


if __name__ == '__main__':
    main()
