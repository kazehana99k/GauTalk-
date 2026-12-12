"""gauhead9: r80 第 9–10 步（多人预训练、逐人微调、BEAT 臂）新增的公共模块（C80/s9/gauhead9）。第 8 步的 gauhead 包（C80/s8/gauhead）只读引用、不改。
import 时不读盘、不断言、不装钩子。"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # 仓库根（gtlib 所在）
if _ROOT not in _sys.path: _sys.path.append(_ROOT)                                    # 过渡：入口还在 s8/s9/s11 下，追加到末尾，不遮挡原有搜索顺序
