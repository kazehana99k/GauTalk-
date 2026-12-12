"""s11lib：r80 第 11 步（生成、读数）新代码的公共模块。import 时不读盘、不断言、不装钩子。
s8/gauhead 只读引用（不改 s8 下任何文件）；这里只放第 11 步新增的公共功能。"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # 仓库根（gtlib 所在）
if _ROOT not in _sys.path: _sys.path.append(_ROOT)                                    # 过渡：入口还在 s8/s9/s11 下，追加到末尾，不遮挡原有搜索顺序
