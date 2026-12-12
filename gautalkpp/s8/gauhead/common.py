#!/usr/bin/env python3
"""新入口程序共用的小工具：载入冻结库、拒绝覆盖、json 写出。import 时不读盘。

load_lib(lib)：从 gtlib.core 载入 p3_common / p2b_common / p3_model（/ p4_common / p4_model），返回模块表
               （p4lib 与 p3lib 里这几个文件逐字节相同，只收了一份）。
no_clobber(paths, allow)：输出已存在即退出（G-NOCLOBBER 的程序内一层；门的临时目录可 --allow_overwrite）。"""
import os, sys, json, hashlib
from pathlib import Path
import numpy as np
from gauhead import config as CF

fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()


def load_lib(lib, extra_paths=()):
    d = CF.P4L if lib == 'p4l' else CF.P3L                                                  # 两份库逐字节相同，已合成 gtlib.core 一份；d 只作记录
    from gtlib.core import p3_common as P3                                                                  # noqa: E402
    C = P3.C
    import torch                                                                            # noqa: E402
    from gtlib.core import p3_model as PM                                                                   # noqa: E402
    mods = dict(P3=P3, C=C, torch=torch, PM=PM, lib_dir=d)
    if lib == 'p4l':
        from gtlib.core import p4_common as P4C                                                             # noqa: E402
        from gtlib.core import p4_model as P4M                                                              # noqa: E402
        mods.update(P4C=P4C, P4M=P4M)
    return mods




def no_clobber(paths, allow=False):
    ex = [str(p) for p in paths if Path(p).exists()]
    if ex and not allow: raise SystemExit(f'refusing to overwrite existing outputs: {ex}')
    return ex


def dump(obj, p):
    p = Path(p); tmp = p.with_name(p.name + '.tmp')
    json.dump(obj, open(tmp, 'w'), indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, 'tolist') else (float(o) if np.isscalar(o) else str(o)))
    os.replace(tmp, p)
