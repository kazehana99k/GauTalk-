#!/usr/bin/env python3
"""HDTF 一侧的重定向与形态量替换。
不改第 8 步的 gauhead/redirect.py；第 9–10 步入口在调用它之后再调本模块。import 时不读盘、不断言、不装钩子。

install_hdtf(HDX, paths, hdtf_shards, h2set, rec)：
    --paths redirect 时把 r30h_data 的模块全局量 D 改成 hdtf_shards 的上两级（r30h_data.index_file(tag) = D/b4/index_<tag>.json，r30h_data.py:95），
    断言 <D>/b4/AB == --hdtf_shards，并在 load_hdtf 之后核对索引里每个分片文件都在 --hdtf_shards 之下；返回本进程要用的 H2SET 路径
    （redirect = --h2set；original 用原脚本的常量）。改写记进 rec['items']。
wrap_hdtf_attr(HDX, table, rec)：
    语句原样复制：包住 r30h_data.load_hdtf，载入后把每个 HDTF 片段的 attZ / attA 换成
    表（键 person|unit|a）里的值，断言形状相同、att_ok 逐位相同。table = 'none' 时不包。
replace_person_attr(spans, person, table, rec)：
    逐人分片（--data person）的同一替换语句（键 person|unit|a；表 = S8 的 persons_v2.npz，格式与 hdtf_attr_v2.npz 相同：keys / off / A / Z / ok）；
    只替换传入的片段（ft_tr、ft_va），table = 'none' 时不换。"""
import os, hashlib
from pathlib import Path
from gtlib import paths as _gtpaths

ORIG_H2SET = _gtpaths.src('RT/r30_hdtf_H/h2set/' + _gtpaths.fname('h2set'))
def fmd5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()




def install_hdtf(HDX, paths, hdtf_shards, h2set, rec):
    if paths == 'original':
        rec.setdefault('hdtf', {})['mode'] = 'original: r30h_data.D and the H2SET constant unchanged'
        return Path(ORIG_H2SET)
    sh = Path(hdtf_shards); D_new = sh.parents[1]
    assert sh.name == 'AB' and sh.parent.name == 'b4', f'--hdtf_shards must be <root>/b4/AB, got {sh}'
    old = HDX.D; HDX.D = D_new
    rec['items'].append(dict(target='r30h_data.D', old=str(old), new=str(D_new)))
    assert Path(HDX.index_file('AB')).parent / 'AB' == sh, (HDX.index_file('AB'), sh)
    orig = HDX.load_hdtf

    def _load_checked(tag, *a, **k):
        spans, info, man = orig(tag, *a, **k)
        root = os.path.realpath(str(sh))
        bad = sorted({s['shard'] for s in spans if not os.path.realpath(s['shard']).startswith(root + '/')})
        assert not bad, f'index {info["index"]} points outside --hdtf_shards: {bad[:3]}'
        return spans, info, man
    HDX.load_hdtf = _load_checked
    rec['items'].append(dict(target='r30h_data.load_hdtf', old='r30h_data.load_hdtf', new='same + check: every shard file under --hdtf_shards'))
    rec['items'].append(dict(target='H2SET', old=ORIG_H2SET, new=str(h2set)))
    rec.setdefault('hdtf', {})['mode'] = 'redirect'
    return Path(h2set)


def _table(path):
    import numpy as np
    tab = np.load(path); idx = {str(k): i for i, k in enumerate(tab['keys'])}
    return tab, idx, tab['off'], tab['A'], tab['Z'], tab['ok']


def wrap_hdtf_attr(HDX, table, rec, tag='s9'):
    """替换语句（原样）；只改打印前缀"""
    if table in ('', 'none', None):
        rec['hdtf_attr'] = None; return None
    import numpy as np
    _tab, _idx, _off, _A, _Z, _OK = _table(table); _orig = HDX.load_hdtf
    _md5 = fmd5(table)

    def _load_hdtf(tag_, *a, **k):
        spans, info, man = _orig(tag_, *a, **k)
        for s in spans:
            i = _idx[f"{s['person']}|{s['unit']}|{int(s['a'])}"]; sl = slice(int(_off[i]), int(_off[i + 1])); assert _Z[sl].shape == np.asarray(s['attZ']).shape, s['unit']
            assert np.array_equal(_OK[sl], np.asarray(s['att_ok'], bool)); s['attZ'] = np.asarray(_Z[sl], np.float64); s['attA'] = np.asarray(_A[sl], np.float64)
        info = dict(info, r75_attr=dict(table=table, md5=_md5, n_spans=len(spans))); print(f'[{tag}] HDTF attributes replaced for {len(spans)} spans (table {_md5[:8]})', flush=True)
        return spans, info, man
    HDX.load_hdtf = _load_hdtf
    rec['hdtf_attr'] = dict(table=str(table), md5=_md5, statements='r75_run.py:20-31')
    return _md5


def replace_person_attr(spans, person, table, rec):
    """--data person：同一替换语句作用于此人的 ft_tr / ft_va 片段（就地改 s['attZ'] / s['attA']）"""
    if table in ('', 'none', None):
        rec['person_attr'] = None; return 0
    import numpy as np
    _tab, _idx, _off, _A, _Z, _OK = _table(table); n = 0
    for s in spans:
        i = _idx[f"{person}|{s['unit']}|{int(s['a'])}"]; sl = slice(int(_off[i]), int(_off[i + 1])); assert _Z[sl].shape == np.asarray(s['attZ']).shape, s['unit']
        assert np.array_equal(_OK[sl], np.asarray(s['att_ok'], bool)); s['attZ'] = np.asarray(_Z[sl], np.float64); s['attA'] = np.asarray(_A[sl], np.float64); n += 1
    rec['person_attr'] = dict(table=str(table), md5=fmd5(table), n_spans=n, statements='r75_run.py:20-31 (key person|unit|a) on the person shard spans')
    print(f'[s9] person attributes replaced for {n} spans of {person} (table {rec["person_attr"]["md5"][:8]})', flush=True)
    return n


def assert_sem_zero(frames_list, A, what):
    """HDTF / BEAT / 逐人片段的语义帧指定列全 0。
    只在 --paths redirect 且 --sem_zero 不是 none 时核（G-EQ 指回旧文件时旧分片含大语言模型列，按设计不核，结果里记 checked False）。"""
    import numpy as np
    if getattr(A, 'paths', 'redirect') != 'redirect' or getattr(A, 'sem_zero', '17:39') in ('', 'none', None):
        return dict(what=what, checked=False)
    a, b = (int(x) for x in A.sem_zero.split(':')); nz = 0; n = 0
    for f in frames_list:
        x = np.asarray(f['sem'])[:, a:b]; nz += int(np.count_nonzero(x)); n += len(x)
    assert nz == 0, f'{what}: semantic columns {A.sem_zero} not all zero ({nz} non-zero values)'
    return dict(what=what, checked=True, cols=A.sem_zero, n_frames=n, nonzero=nz)
