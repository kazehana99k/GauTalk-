#!/usr/bin/env python3
"""HdtfParams / StageParams9 / BeatParams 已搬到仓库根的 arguments/__init__.py；本文件只做再导出，`from gauhead9.args9 import ...` 照常可用。
import 时不读盘。"""
from gauhead.arguments import ParamGroup, HdtfParams, StageParams9, BeatParams              # noqa: F401
from gauhead import config as CF

D80 = CF.D80
