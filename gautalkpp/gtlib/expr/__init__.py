"""表情参数流（AU01/02/04/05/06/07/45）：本人表情片段库、按条件检索合成、读数。只用 numpy / scipy（建库另用 pandas），不训练。

  openface   OpenFace csv 的读法（不合格帧线性插值）、眨眼起点与持续帧数
  library    由逐人分片的训练片段（ft_tr）与 OpenFace csv 建本人库：眉与眨眼一份、AU04–07 一份
  realise    从头部生成流的 token（段时长、首尾眉部水平、眨眼标志与位置）检索本人库一行并合成整段表情
  metrics    读数用的量（分布距离、窗口内起伏、速度、眉与 AU04–07 的联动、眨眼率、区间）

入口程序在仓库的 expr/ 下（build_expr_lib.py、synthesize_expr.py、read_expr.py）。"""
from pathlib import Path

MIN_SEGMENTS = 17            # 只用段数 >= 17 的片段（与头部生成的目标片段相同）
OK_CONFIDENCE = 0.8          # OpenFace 帧合格：success == 1 且 confidence >= 0.8
AU4 = ['AU04', 'AU05', 'AU06', 'AU07']
AU7 = ['AU01', 'AU02', 'AU04', 'AU05', 'AU06', 'AU07', 'AU45']
RENDER_AU = ['AU01', 'AU04', 'AU05', 'AU06', 'AU07', 'AU45']   # 渲染器读的六个量（--export_render 的顺序）


class GroupParams:
    pass


class ParamGroup:
    """TalkingGaussian 式参数组：构造时把 vars(self) 的每个属性注册为 --属性名（HELP 里须有说明，缺省值写进 -h）"""
    HELP = {}; CHOICES = {}; TYPES = {}; NARGS = {}

    def __init__(self, parser, name):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            h = self.HELP.get(key); assert h, f'{type(self).__name__}.{key}: missing help text'
            kw = dict(default=value, help=f'{h}（默认 {value!r}）')
            if key in self.CHOICES: kw['choices'] = self.CHOICES[key]
            if key in self.NARGS: kw['nargs'] = self.NARGS[key]
            if isinstance(value, bool): group.add_argument('--' + key, action='store_true', **{k: v for k, v in kw.items() if k != 'choices'})
            else: group.add_argument('--' + key, type=self.TYPES.get(key, type(value) if value is not None else str), **kw)

    def extract(self, args):
        g = GroupParams()
        for k, v in vars(args).items():
            if k in vars(self): setattr(g, k, v)
        return g


def resolve(p):
    """缺省路径里的 <runtime_root> / <data_root> 换成 gtlib.paths 的根目录（只在用到时取，所以 -h 不需要根目录）"""
    from gtlib import paths
    s = str(p)
    if '<runtime_root>' in s: s = s.replace('<runtime_root>', str(paths.root('RT')))
    if '<data_root>' in s: s = s.replace('<data_root>', str(paths.root('J')))
    return Path(s)


def split_persons(split_file):
    """分组文件里的全体人物（排序后）。对照臂的随机种子与跨人供体按这个顺序的序号定义"""
    import json
    return sorted(json.load(open(split_file))['persons'])


def person_list(spec, all_persons):
    """--persons：逗号分隔；空 = 分组文件里的全体人物"""
    if not spec: return list(all_persons)
    ps = [x for x in spec.split(',') if x]; bad = [p for p in ps if p not in all_persons]
    if bad: raise SystemExit(f'--persons: not in the split file: {bad}')
    return ps
