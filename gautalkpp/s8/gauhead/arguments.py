#!/usr/bin/env python3
"""参数组已搬到仓库根的 arguments/__init__.py；本文件只做再导出，`from gauhead.arguments import ...` 照常可用。
import 时把仓库根临时放到 sys.path 第 0 位 import arguments，随即去掉：sys.path 的内容与顺序与改动前相同（模块快照核对）。
import 时不读盘。"""
import sys
from pathlib import Path
_ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, _ROOT)
try:
    import arguments as _A                                                                  # noqa: F401
finally:
    sys.path.remove(_ROOT)
from arguments import (GroupParams, ParamGroup, PathParams, OptimParams, ModelParams, StageParams, AuditParams,   # noqa: E402,F401
                       HdtfParams, StageParams9, BeatParams, GenParams, write_cfg, check_exclude, explicit_keys, get_combined_args, GEN_CFG_WHITELIST,
                       PipelineParams, RootParams, apply_roots)
