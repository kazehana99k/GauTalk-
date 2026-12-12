#!/usr/bin/env python3
"""设备与线程的唯一设置处。只用标准库，import 时不读盘、不改环境。

新参数默认都是“不设置、沿用现状”（None）。不给时只执行无副作用的空操作：early_env 扫描参数、记下程序名后返回，check_parsed / apply_device 立即返回，不改任何环境变量。
  --device cpu   落到 CUDA_VISIBLE_DEVICES=-1 加 RT_CPU=1（项目里“不碰显卡”的写法；空的 CUDA_VISIBLE_DEVICES 会被冻结库 p2b_common 改回 '0'）。
                 之后第一次 import gtlib 时 gtlib/runtime.py 把 CUDA_VISIBLE_DEVICES 设成 '99' 并断言 torch 看不到显卡；载入 s3r4_model 时它的 DEV 改成 'cpu'。
                 apply_device 在解析后补一次（rt_cpu），已生效时不重复。
  --device cuda  不改任何环境；环境里显卡被关掉（RT_CPU=1 或 CUDA_VISIBLE_DEVICES=-1）时退出；解析后 apply_device 再核实际看得到显卡，看不到就退出，
                 不许不声不响落到处理器。
  --threads N    OMP_NUM_THREADS=N（与登记运行的写法相同，只设这一个变量）。必须在 import numpy / torch 之前生效：
                 由入口文件在 import numpy 之前调 early_env。
                 参数与环境变量都给且不同时，参数优先（覆盖环境变量）。
只对 ENTRIES 里的程序生效（按被启动程序的文件名判断）；prepare_beat 自己有一个含义不同、默认 cuda 的 --device（编码器前向的设备），不在其中。
early_env 只认完整选项名（--device / --device=… / --threads / --threads=…）；解析之后 check_parsed 核对 argparse 的结果与 early_env 看到的一致，
用了前缀缩写（argparse 认、early_env 不认）就退出，免得设备或线程悄悄没生效。
关着失败：入口里调 early_env 的模块级语句只在 `__name__ == '__main__'`（本文件就是被启动的程序）时执行；
early_env 记下实际被启动的程序名。check_parsed(A, 本文件) 发现 --device / --threads 解析到了、而被启动的程序不是本文件
（例如经 synthesize_beat 转交给 synthesize_motion，或被别的入口当模块载入）时带说明退出，不许晚生效而放行。
不给新参数时只执行无副作用的空操作：import 本模块、early_env 扫描参数并记下程序名后返回、check_parsed / apply_device 立即返回。
  --gpu N        用哪块显卡：在 import 数值库之前设 CUDA_VISIBLE_DEVICES=N（与 --device / --threads 同一处、同一时机）；不给 = 环境里的
                 CUDA_VISIBLE_DEVICES，没有则 0（gtlib/runtime.py）。关着失败：与 --device cpu 同给、环境里 RT_CPU=1、环境里已有不同的 CUDA_VISIBLE_DEVICES、N 不是非负整数，
                 都退出；经包装入口转交、前缀缩写，在 check_parsed 处与 --device / --threads 同样退出。显卡上的实际运行这一阶段没有核对。
  check_parsed 加反方向一条：提前扫描看到了（--device / --threads / --gpu）而解析结果里没有，退出（不许“环境已设、参数却没被认出”）。"""
import os, sys

ENTRIES = ('train_motion.py', 'train_mlm.py', 'synthesize_motion.py', 'calibrate.py', 'build_token_lib.py', 'train_realiser.py', 'read_s11.py')
SEEN = {}


def scan(argv):
    out = {}; i = 0
    while i < len(argv):
        a = argv[i]
        for k in ('device', 'threads', 'gpu'):
            if a == f'--{k}' and i + 1 < len(argv): out[k] = argv[i + 1]
            elif a.startswith(f'--{k}='): out[k] = a.split('=', 1)[1]
        i += 1
    return out


def early_env(prog, argv):
    """按程序参数设环境变量（只在被启动的程序在清单里、且给了 --device / --threads 时）；返回看到的值。总是记下被启动的程序名"""
    name = os.path.basename(str(prog)); SEEN.clear(); SEEN['_prog'] = name
    if name not in ENTRIES: return None
    o = scan(list(argv)); SEEN.update(o)
    if not o: return None
    dev = o.get('device')
    if o.get('gpu') is not None:                                                            # T4：--gpu（先于 --device cpu 的设置检查矛盾）
        try: g = int(o['gpu'])
        except ValueError: raise SystemExit(f'--gpu must be a non-negative integer, got {o["gpu"]!r}')
        if g < 0 or str(g) != o['gpu']: raise SystemExit(f'--gpu must be a non-negative integer written plainly, got {o["gpu"]!r}')
        if dev == 'cpu' or os.environ.get('RT_CPU') == '1':
            raise SystemExit(f'--gpu {g} conflicts with {"--device cpu" if dev == "cpu" else "RT_CPU=1 in the environment"}: the GPU is switched off')
        cvd = os.environ.get('CUDA_VISIBLE_DEVICES')
        if cvd is not None and cvd != str(g): raise SystemExit(f'--gpu {g} conflicts with CUDA_VISIBLE_DEVICES={cvd!r} already set in the environment')
        os.environ['CUDA_VISIBLE_DEVICES'] = str(g)
    if dev is not None:
        if dev not in ('cuda', 'cpu'): raise SystemExit(f'--device must be cuda or cpu, got {dev!r}')
        if dev == 'cpu': os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ['RT_CPU'] = '1'
        elif os.environ.get('RT_CPU') == '1' or os.environ.get('CUDA_VISIBLE_DEVICES') == '-1':
            raise SystemExit(f'--device cuda conflicts with the environment (RT_CPU={os.environ.get("RT_CPU")!r}, CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}): the GPU is switched off')
    if o.get('threads') is not None:
        try: n = int(o['threads'])
        except ValueError: raise SystemExit(f'--threads must be an integer, got {o["threads"]!r}')
        if n < 1: raise SystemExit(f'--threads must be >= 1, got {n}')
        os.environ['OMP_NUM_THREADS'] = str(n)
    return o


def check_parsed(A, prog):
    """argparse 的结果与 early_env 看到的一致：被启动的程序须是本文件（防经包装入口转交而晚生效），且没有用前缀缩写"""
    given = [k for k in ('device', 'threads', 'gpu') if getattr(A, k, None) is not None]
    seen_only = [k for k in ('device', 'threads', 'gpu') if k in SEEN and getattr(A, k, None) is None]   # T4：反方向
    if seen_only: raise SystemExit(f'{"/".join("--" + k for k in seen_only)} seen on the command line before import (environment already set) but not in the parsed arguments')
    if not given: return
    me = os.path.basename(str(prog))
    if SEEN.get('_prog') != me:
        raise SystemExit(f'{"/".join("--" + k for k in given)}: {me} was not launched as the program itself (launched: {SEEN.get("_prog")!r}), so these options '
                         f'cannot take effect before the numeric libraries are loaded; use the environment variables (CUDA_VISIBLE_DEVICES=-1 RT_CPU=1 / '
                         f'OMP_NUM_THREADS=N / CUDA_VISIBLE_DEVICES=N) or launch one of {", ".join(ENTRIES)} directly')
    for k in given:
        v = getattr(A, k)
        if k not in SEEN or str(SEEN[k]) != str(v): raise SystemExit(f'--{k} must be given with its full name (got {v!r}; seen before import: {SEEN.get(k)!r})')


def apply_device(A, J):
    """--device cpu 且 rt_cpu 还没生效（CUDA_VISIBLE_DEVICES 不是 99 或 s3r4_model.DEV 不是 cpu）时执行它。
    --device cuda：核实际看得到显卡（torch.cuda.is_available()），看不到就退出"""
    if getattr(A, 'device', None) == 'cuda':
        import torch
        if not torch.cuda.is_available(): raise SystemExit('--device cuda but no GPU is visible to torch (CUDA_VISIBLE_DEVICES=' + repr(os.environ.get('CUDA_VISIBLE_DEVICES')) + '); refusing to fall back to the CPU')
        return False
    if getattr(A, 'device', None) != 'cpu': return False
    m = sys.modules.get('gtlib.s3.s3r4_model')
    if os.environ.get('CUDA_VISIBLE_DEVICES') == '99' and m is not None and getattr(m, 'DEV', None) == 'cpu': return False
    rt_cpu(); return True


def rt_cpu():
    """CPU switch (rt_common.py:68-70): CUDA_VISIBLE_DEVICES='99', s3r4_model.DEV='cpu'; torch must not see a GPU"""
    os.environ['CUDA_VISIBLE_DEVICES'] = '99'
    from gtlib.s3 import s3r4_model as _M
    _M.DEV = 'cpu'
    import torch
    assert not torch.cuda.is_available(), 'RT_CPU=1 but CUDA is visible'
    return 'cpu'


def thread_record():
    """threads actually in use (environment, threadpoolctl, torch) -- written into run records"""
    out = dict(OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS'), OPENBLAS_NUM_THREADS=os.environ.get('OPENBLAS_NUM_THREADS'),
               MKL_NUM_THREADS=os.environ.get('MKL_NUM_THREADS'))
    from gtlib import paths as _gtp; out['roots'] = _gtp.used()                         # roots / file names given on the command line
    try:
        from threadpoolctl import threadpool_info
        out['threadpools'] = [dict(api=d.get('user_api'), internal=d.get('internal_api'), num_threads=d.get('num_threads')) for d in threadpool_info()]
    except Exception as e:
        out['threadpools_err'] = str(e)
    try:
        import torch
        out['torch_num_threads'] = torch.get_num_threads(); out['torch_interop'] = torch.get_num_interop_threads()
        out['cuda'] = bool(torch.cuda.is_available()); out['device_name'] = torch.cuda.get_device_name(0) if out['cuda'] else 'cpu'
    except Exception as e:
        out['torch_err'] = str(e)
    return out
