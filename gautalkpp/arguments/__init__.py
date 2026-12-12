#!/usr/bin/env python3
"""命令行参数组的唯一所在（TalkingGaussian 的 arguments/__init__.py 写法：ParamGroup / extract / write_cfg / get_combined_args）。

来源（T1 只搬位置，类名、参数名、默认值、类型、取值范围、说明一字不改）：
  GroupParams、ParamGroup、PathParams、OptimParams、ModelParams、StageParams、AuditParams、write_cfg  <- s8/gauhead/arguments.py
  HdtfParams、StageParams9、BeatParams                                                              <- s9/gauhead9/args9.py
  GenParams                                                                                         <- s11/synthesize_motion.py（新增 --load_cfg，默认空 = 关）
原两处（gauhead/arguments.py、gauhead9/args9.py）改成从这里再导出，原 import 路径照常可用。
注意：
  * StageParams（第 8 步，stage ∈ ol/s2/cl）与 StageParams9（第 9–10 步，另有 ft_ol/ft_cl、freeze 等）是两个类，不合并（取值范围不同）。
  * PathParams 的 lib 默认值由各入口构造时给（PathParams(ap, lib=...)），不设统一默认。
  * redirect.install 用 pp.extract(A) 取 paths 等参数，它们留在 PathParams 组里。
  * p_null 默认 None，类型靠 TYPES=float 声明。
  * 设计的 8 组重新分组没有做：分组一变，extract 的结果就变，所以保留现有分组。
get_combined_args：不照 TalkingGaussian 整包合并（本代码库默认值几乎都不是 None，命令行默认值会盖掉训练时的值；None 与空串本身表示“没给”；
  训练与生成有同名不同义的键），改成：只读白名单里的键；命令行上显式给出的键不读回（显式与否用 explicit_keys 判断：把默认值临时换成
  SUPPRESS 再解析一遍，不改正常解析的结果）；cfg 里为 None 或空串的不读回；读回值按该参数的 type 转换，类型须与当前值相同。
import 时不读盘。"""
import json, os, sys, argparse, hashlib
from argparse import ArgumentParser, Namespace
from gauhead import config as CF

D80 = CF.D80


class GroupParams:
    pass


class ParamGroup:
    """TalkingGaussian 式参数组：vars(self) 里每个属性注册为 --属性名"""
    HELP = {}; CHOICES = {}; TYPES = {}; NARGS = {}; SHORT = {}                               # T2：SHORT = 短选项（如 -s / -m）

    def __init__(self, parser: ArgumentParser, name: str):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            h = self.HELP.get(key)
            assert h, f'{type(self).__name__}.{key}: 每个参数都要有说明'
            kw = dict(default=value, help=f'{h}（默认 {value!r}）')
            if key in self.CHOICES: kw['choices'] = self.CHOICES[key]
            if key in self.NARGS: kw['nargs'] = self.NARGS[key]
            opts = ['--' + key] + ([self.SHORT[key]] if key in self.SHORT else [])
            if isinstance(value, bool):
                group.add_argument(*opts, action='store_true', **{k: v for k, v in kw.items() if k != 'choices'})
            else:
                t = self.TYPES.get(key, type(value) if value is not None else str)
                group.add_argument(*opts, type=t, **kw)

    def extract(self, args):
        g = GroupParams()
        for k, v in vars(args).items():
            if k in vars(self): setattr(g, k, v)
        return g


class PathParams(ParamGroup):
    """输入文件与重定向"""
    HELP = dict(
        lib='冻结库：p4l = sg/p4/build/p4lib（E3 / CAL4 / G4LIB / LD），p3l = sg/p3/base/p3lib（参照说话人 MLM，mlm_pretrain.py:17）',
        paths='redirect = 按下列参数改写冻结库的模块全局量；original = 一个都不改，等于原脚本（G-EQ-OFF 用）',
        feats_dir='含 speech_frames.npy、motion_emb.npy 的目录（改写 p2b_common.FE / ES_FILE / EM_FILE）',
        classes='动作类别表 k4_classes.npy（改写 p3_common.CLASSES / CLASSES_MD5，load_slot 换成 load_slot_r80）',
        emt='motion_target.npy（其 _rows.npy 在同目录；改写 p3_common.EMT_FILE / EMT_ROWS）',
        legal_mask='合法掩码 k4_legal.npy（改写 p3_common.LEGAL_REF / LEGAL_REF_MD5）',
        ref_sem='参照说话人语义帧表 [1253655, 41]（预置 p3_common._SEM，不调 p3sem.load_sem）',
        sem_zero='语义帧必须恒为 0 的列区间，如 17:39；none = 不检查（G-EQ-ON 指回旧表时用）',
        attr_dir='形态量表目录（含 out/attr_seg.npz、out/attr_norm.json；改写 p4_common.ATTR_DIR）',
    )
    CHOICES = dict(lib=('p4l', 'p3l'), paths=('redirect', 'original'))

    def __init__(self, parser, lib='p4l'):
        self.lib = lib; self.paths = 'redirect'
        self.feats_dir = str(CF.NEW['feats_dir']); self.classes = str(CF.NEW['classes']); self.emt = str(CF.NEW['emt'])
        self.legal_mask = str(CF.NEW['legal_mask']); self.ref_sem = str(CF.NEW['ref_sem']); self.sem_zero = '17:39'
        self.attr_dir = str(CF.NEW['attr_dir'])
        super().__init__(parser, '路径与重定向')


class OptimParams(ParamGroup):
    """优化与早停（缺省值与实验时相同）"""
    HELP = dict(
        max_steps='第一 / 第二阶段：余弦日程的总步数与步数上限', cl_steps='闭环阶段步数', bs='批大小（窗口数）', val_every='每多少步验证一次',
        patience='连续多少次验证不降即停', stop_after='>0 时跑到该步即停并存点（门与冒烟用，p4_train.py:33）',
        emb_w='e_hat InfoNCE 权重', p_null=('语音置空概率；不给时 --dual_path 取 0.30，否则 0.15（p4_train.py:56）'), p_sem='语义置空概率',
        tau='InfoNCE 温度', beta='闭环 MMD 项权重（p4_train.py:29）',
    )
    TYPES = dict(p_null=float)

    def __init__(self, parser):
        self.max_steps = 6000; self.cl_steps = 1500; self.bs = 128; self.val_every = 250; self.patience = 8; self.stop_after = 0
        self.emb_w = 0.5; self.p_null = None; self.p_sem = 0.20; self.tau = 0.1; self.beta = 1.0
        super().__init__(parser, '优化与早停')


class ModelParams(ParamGroup):
    """GenModel4 的配置"""
    HELP = dict(
        dual_path='E3 配置（双通路，含形态头与辅助支路；隐含 extra_attrs）', d_proj='语义稠密列投影维数', st_hidden='状态 GRU 隐层',
        backbone='主干（tf = V5 Transformer）', ss_ramp='计划采样爬升步数', att_k='形态头混合成分数',
        aux_emb_w='辅助支路 InfoNCE 权重', aux_att_w='辅助支路形态 NLL 权重',
    )

    def __init__(self, parser):
        self.dual_path = False; self.d_proj = 4; self.st_hidden = 32; self.backbone = 'tf'; self.ss_ramp = 250; self.att_k = 4
        self.aux_emb_w = 0.25; self.aux_att_w = 0.5
        super().__init__(parser, '模型')


class StageParams(ParamGroup):
    """训练阶段"""
    HELP = dict(
        stage='ol = 第一阶段（p4_train --mode ol）；s2 = 第二阶段，只训 TRAIN2_PREFIX 14 组（r75_train2 --freeze stage2）；cl = 闭环（p4_train --mode cl）',
        init='初始化检查点：ol = MLM_s<s>.pt（部分载入）；s2 = 第一阶段最好点（--init_full 时须全部键载入）；cl = 第二阶段（或单阶段时第一阶段）最好点',
        init_full='第二阶段：断言 init 载入了模型的全部键（r75_train2.py:236）',
        arm='产物名前缀（E3 等）', seed='种子', runs='输出目录（不存在就建；同名产物已存在则拒绝覆盖）', out_tag='产物名中阶段部分（默认按 --stage：ol / s2 / cl）',
    )
    CHOICES = dict(stage=('ol', 's2', 'cl'))

    def __init__(self, parser):
        self.stage = 'ol'; self.init = ''; self.init_full = False; self.arm = 'E3'; self.seed = 0; self.runs = ''; self.out_tag = ''
        super().__init__(parser, '阶段')


class AuditParams(ParamGroup):
    """门与运行记录"""
    HELP = dict(
        manifest_out='写一份本进程读写文件与重定向记录的 json（门 / 冒烟用；空 = 不写）',
        allow_overwrite='允许覆盖已存在的输出（只给门的临时目录用）',
    )

    def __init__(self, parser):
        self.manifest_out = ''; self.allow_overwrite = False
        super().__init__(parser, '运行记录')


class HdtfParams(ParamGroup):
    """HDTF 与逐人数据"""
    HELP = dict(
        hdtf_shards='HDTF AB 分片目录（<根>/b4/AB；索引取 <根>/b4/shard_index.json，改写 r30h_data.D）；--paths original 时不用',
        h2set='train_units.json（训练录像单元表 s_table；--paths original 时用原常量 RT/r30_hdtf_H/h2set/train_units.json）',
        hdtf_attr='HDTF 三轴形态量表②（hdtf_attr_v2.npz；键 person|unit|a，载入时替换每个 HDTF 片段的 attZ / attA，语句 = r75_run.py:20-31）；none = 不替换',
        person_pkl='逐人分片（--data person；步骤 7 的 r40 新分片 <P>.pkl）', person='逐人微调的人名（与分片里的 person 一致）',
        person_attr='逐人三轴形态量表③（persons_v2.npz；同一替换语句作用于此人的 ft_tr / ft_va 片段）；none = 不替换',
        exclude_persons='--data hdtf30：从训练片段中排除的人（逗号分隔；组 G1–G3 各排除本组 7 人）；--data hdtf30 时与 --no_exclude 二者必给其一',
        no_exclude='--data hdtf30：不排除任何人（全体人物都进预训练，如 ALL 组）；与 --exclude_persons 互斥',
    )

    def __init__(self, parser):
        self.hdtf_shards = str(CF.NEW['hdtf_shards']); self.h2set = str(CF.NEW['h2set']); self.hdtf_attr = str(CF.NEW['hdtf_attr'])
        self.person_pkl = ''; self.person = ''; self.person_attr = str(CF.NEW['person_attr']); self.exclude_persons = ''; self.no_exclude = False
        super().__init__(parser, 'HDTF 与逐人数据')


class StageParams9(ParamGroup):
    """训练阶段"""
    HELP = dict(
        stage='ol = 第一阶段（ref: p4_train --mode ol；hdtf30: r40_train --mode ol）；s2 = 第二阶段，只训 TRAIN2_PREFIX 14 组（r75_train2 / r79_train4 --freeze stage2）；'
              'cl = 闭环（p4_train / r40_train / r79_train4 --mode cl，起点 = --init）；ft_ol / ft_cl = 逐人微调开环 / 闭环（r66_train --mode ol / cl）',
        freeze='auto = 按阶段（s2 -> stage2，ft_ol / ft_cl -> heads，其余 none）；也可显式给出，但须与 auto 一致（r40_train FROZEN_PREFIX / r75_train2 TRAIN2_PREFIX）',
        init='初始化检查点：ol = MLM_s<s>.pt（部分载入）；s2 = 第一阶段最好点；ft_ol = 预训练闭环终态（与 --init_full 同用）；cl / ft_cl = 进闭环前的检查点（旁边的 json 提供 cfg / emb_w / attr）',
        init_full='开环（s2 / ft_ol）：断言 --init 载入了模型的全部键（r75_train2.py:236 / r40_train.py:236）',
        stats_from='逐人微调：dev_sd 与眉的 log 均值 / 标准差取自这份预训练 json（r34 FT；开环与闭环都传）',
        snap_dir='开环每次验证另存一份状态（r66 微调用；torch.save 不用随机数）；空 = 不存',
        cl_eval='闭环：自由推演在 eval 模式下进行并加推理时的合法掩码偏置（r66 T2；逐人微调闭环用）',
        cl_mask_check='只给门用：另按推理语句建合法掩码偏置并与上面的比较（r66 --cl_mask_check）',
        freeze_attr_path='逐人微调：在 --freeze heads 之外再冻 9 组（h_att、a_in、Pe、Sa、saux、Wa、Wg、Pa、Wg2），开环与闭环都冻（r82_train.py:79,286-288）；默认关',
        drop_attr_losses='逐人微调：训练目标去掉形态头 att 与辅助支路 aux_att、nce_aux 三项，开环与闭环都去，验证目标不变（r82_train.py:310-331）；默认关',
        arm='产物名前缀（参照说话人旁链 E3；多人预训练 PT；逐人微调 FT；门里照原脚本的臂名）', seed='种子',
        runs='输出目录（不存在就建；同名产物已存在则拒绝覆盖）', out_tag='产物名中阶段部分（默认 = --stage；如 s2_A、cl_B）',
    )
    CHOICES = dict(stage=('ol', 's2', 'cl', 'ft_ol', 'ft_cl'), freeze=('auto', 'none', 'stage2', 'heads'))

    def __init__(self, parser):
        self.stage = 'ol'; self.freeze = 'auto'; self.init = ''; self.init_full = False; self.stats_from = ''; self.snap_dir = ''
        self.cl_eval = False; self.cl_mask_check = False; self.freeze_attr_path = False; self.drop_attr_losses = False
        self.arm = 'E3'; self.seed = 0; self.runs = ''; self.out_tag = ''
        super().__init__(parser, '阶段')


class BeatParams(ParamGroup):
    """BEAT 臂"""
    HELP = dict(
        beat='BEAT 完整输入分片（S9.0 的 BEATFULL80.pkl）；none = 不加 BEAT 项（臂 A）',
        beat_bs='每步 BEAT 窗口数（r79 --bf_bs）', beat_w='BEAT 项权重（r79 --bf_w；有效占比 15.8%%）',
        beat_aff_mult='肯定窗口的抽样权重倍数',
        beat_holdout='留出不训练的 BEAT 说话人，逗号分隔；none = 不留出；给了 --beat 而不给此项即报错',
        beat_seeds_s2='第二阶段 BEAT 私有随机数流：抽样 / fork_rng 种子流 / aux 生成器（r79：79202,79203,79204）',
        beat_seeds_cl='闭环 BEAT 私有随机数流（r79：79302,79303,79304）',
        beat_seed_hold='留出人记录用的私有种子流（第二阶段 / 闭环各加 0 / 100；与训练流分开，不影响训练抽样）',
        gate_fwd='G-FWD：给出输出 json 时只做前向核对、不训练（--stage ol --init <阶段 1 检查点> --init_full --beat ...）',
    )

    def __init__(self, parser):
        self.beat = 'none'; self.beat_bs = 128; self.beat_w = 0.1875; self.beat_aff_mult = 2.0; self.beat_holdout = ''
        self.beat_seeds_s2 = '79202,79203,79204'; self.beat_seeds_cl = '79302,79303,79304'; self.beat_seed_hold = 79205; self.gate_fwd = ''
        super().__init__(parser, 'BEAT 臂')


class PipelineParams(ParamGroup):
    """T2：设备与线程（落点见 gauhead/runtime.py）。默认 None = 不设置、沿用现状"""
    HELP = dict(
        device='cpu = CUDA_VISIBLE_DEVICES=-1 加 RT_CPU=1，并在载入冻结模型模块之前把它们的 DEV 改成 cpu（gtlib.runtime / runtime.rt_cpu）；cuda = 不改环境（显卡一侧未核）；不给 = 沿用环境',
        threads='OMP_NUM_THREADS（在 import numpy / torch 之前设）；不给 = 沿用环境',
        gpu='用哪块显卡：在 import 数值库之前设 CUDA_VISIBLE_DEVICES=N；不给 = 环境里的 CUDA_VISIBLE_DEVICES，没有则 0（gtlib.runtime）；与 --device cpu、RT_CPU=1 或环境里不同的 CUDA_VISIBLE_DEVICES 同时出现即退出',
    )
    CHOICES = dict(device=('cuda', 'cpu')); TYPES = dict(device=str, threads=int, gpu=int)

    def __init__(self, parser):
        self.device = None; self.threads = None; self.gpu = None
        super().__init__(parser, '设备与线程')


class RootParams(ParamGroup):
    """T2：数据根与产物根（TalkingGaussian 的 -s / -m）。默认值与现在写死的字符串逐字相同"""
    HELP = dict(
        source_path='数据根：默认 = config.D80（逐字）；给出且不同时，凡默认值在这个根下面、且没有在命令行显式给出、也没有被 --load_cfg 读回的路径参数，都换到新根下（apply_roots）',
        model_path='产物根：给出且 --runs / --out 没给时用它；默认空 = 沿用 --runs / --out',
    )
    SHORT = dict(source_path='-s', model_path='-m')

    def __init__(self, parser, model_path=True):
        self.source_path = str(CF.D80)
        if model_path: self.model_path = ''
        super().__init__(parser, '数据根与产物根')


class GenParams(ParamGroup):
    """生成参数"""
    HELP = dict(
        arm='臂名（输出文件名，如 RB_G30 / PTB_NULL / BASE / L_NEG）',
        persons='人物，逗号分隔',
        ckpt_tpl='检查点路径模板，占位符 {P} 人物、{s} 生成种子、{k} = s − ckpt_seed_offset、{G} 组名；须有同名 .json',
        ckpt_tpl_all='组号 0（ALL 组，如 PatrickLeahy）用的检查点模板；空 = 与 ckpt_tpl 相同',
        ckpt_tpl_seed='按生成种子换模板，s=模板，多个用 | 分隔（如 3=<ckpt_dir>/{P}_s3/FT_cl_s3_step250.pt）；只作用于组号非 0 的人（组号 0 且给了 ckpt_tpl_all 时仍用 ckpt_tpl_all）；空 = 不动作',
        ckpt_seed_offset='{k} = s − 本值（r66 仅预训练：3）',
        group_names='组号 → {G} 的名字，如 1=G1,2=G2,3=G3（第 9 步产物）或 0=ZS,1=ZSG1,2=ZSG2,3=ZSG3（旧链）；模板含 {G} 时必须给，无默认',
        split_file='人物分组文件（SPLIT_R40.json）',
        seeds='生成种子（torch.manual_seed(91000 + s)）；r66 part A = 3 4 5，中途检查 = 3，探针 = 0',
        nd='每个种子的路径数',
        gamma_s='语义引导强度 γ_s（rt_common.GSEM）',
        gamma_a='音频引导强度 γ_a（rt_common.CFG）',
        sem='on = 打开语义；null = 推理时语义置空（model.sem_z -> sem_null，r37_gen.loader_of）',
        bounds='采样上界：own = 逐人界、pop = 人群界、none = 不加界（r66_gen bound_spec）',
        bounds_pop='人群界文件 BOUNDS_R66.json（--bounds pop 时用）',
        bounds_person='逐人界文件 BOUNDS_R66_PERSON.json（--bounds own 时用）',
        bound_axes='加界的轴数（缺省 3：只对三个转动轴加界）',
        max_redraw_share='被重抽或截断的 token 占比上限：单个人超过记红旗（写进生成记录）',
        inject='none = 不注入；<类> = 在 r74 注入位置把该类的词表标签列置 1（r75_probe.py gen 的 L_<类>）',
        sites_dir='r74 注入位置目录（sites/<P>.json）；给出时也核对目标片段与注入表对齐（不注入时同样核）',
        query_attr_units='speaker = 不换；ref = 检索与实现层两处都换成参照说话人单位；ref_retrieval = 只换检索（S11.1b 对照臂）',
        person_attr='人物形态量表 persons_v2.npz（mu_p / sd_p；ref 两种取值时用）',
        person_shards='人物分片目录（<P>.pkl；目标片段与 ft_tr 片段 off）',
        ld_dir='实现层 LD 目录', ld_tpl='LD 文件名模板，{m} = 生成种子 %% 3',
        save_tr='t1 = 存 tr、tr_zero_res、tok_ix；none = 不存（只为与不存平移的原脚本流对比时用；生产必须 t1）',
        exlib='样例库 exlib.npz（T1 样例残差）', ref_fit='ref_fit.npz（M1 回归系数 beta）',
        out='输出目录（<out>/<P>/<arm>.npz）',
        smoke='试跑：生产角色下才有意义；允许来源记录里带 allow_add_new 的核对表，流 json 记 smoke = true。正式运行不得带',
        load_cfg='T1：给一份训练时写下的 cfg_args.json 时，按白名单 GEN_CFG_WHITELIST 读回数据配置（命令行显式给出的优先；cfg 里为空串或 None 的不读回）；空 = 不读回（默认，行为不变）',
    )
    CHOICES = dict(sem=('on', 'null'), bounds=('none', 'own', 'pop'), query_attr_units=('speaker', 'ref', 'ref_retrieval'), save_tr=('t1', 'none'))
    TYPES = dict(seeds=int); NARGS = dict(seeds='+')

    def __init__(self, parser):
        from s11lib import common11 as C11                                                      # T1：随类搬来；只在生成入口实例化（s11 目录在 sys.path 上）
        self.arm = ''; self.persons = ''; self.ckpt_tpl = ''; self.ckpt_tpl_all = ''; self.ckpt_seed_offset = 0; self.ckpt_tpl_seed = ''
        self.group_names = ''; self.split_file = str(C11.SPLIT40)
        self.seeds = [3, 4, 5]; self.nd = 4; self.gamma_s = 3.0; self.gamma_a = 1.5; self.sem = 'on'
        self.bounds = 'none'; self.bounds_pop = str(C11.B_POP); self.bounds_person = str(C11.B_PER); self.bound_axes = 3; self.max_redraw_share = 0.02
        self.inject = 'none'; self.sites_dir = ''; self.query_attr_units = 'speaker'; self.person_attr = str(C11.NEW_PERSON_ATTR)
        self.person_shards = str(C11.NEW_PERSON_SHARDS); self.ld_dir = str(C11.NEW_LD_DIR); self.ld_tpl = CF.FN('ld_prefix') + '{m}.npz'; self.save_tr = 't1'
        self.exlib = str(CF.J / 'sg/p3d/fix/out/exlib.npz'); self.ref_fit = str(CF.J / 'sg/p3d/diag/out/ref_fit.npz'); self.out = ''; self.smoke = False
        self.load_cfg = ''
        super().__init__(parser, '生成')


def check_exclude(A):
    """--data hdtf30 must say which persons the group leaves out (--exclude_persons) or say explicitly that none is (--no_exclude)"""
    excl = [x for x in (A.exclude_persons or '').split(',') if x]
    if A.no_exclude and excl: raise SystemExit('--exclude_persons and --no_exclude exclude each other')
    if A.no_exclude and A.data != 'hdtf30': raise SystemExit('--no_exclude applies to --data hdtf30 only')
    if A.data == 'hdtf30' and not excl and not A.no_exclude:
        raise SystemExit('--data hdtf30: give --exclude_persons P,P,... (the test persons this group leaves out) or --no_exclude (keep every person)')


def write_cfg(path, args, extra=None):
    """训练程序把完整参数（及输入 md5 等）写进 cfg_args json（TalkingGaussian 写 cfg_args 的做法）"""
    d = dict(argv=sys.argv, args=vars(args)); d.update(extra or {})
    json.dump(d, open(path, 'w'), indent=1, ensure_ascii=False, default=str)


# ------------------------------------------------------------------ 配置读回（T1）
GEN_CFG_WHITELIST = ('feats_dir', 'classes', 'emt', 'legal_mask', 'ref_sem', 'sem_zero', 'attr_dir')
"""生成可从训练 cfg_args 读回的键：PathParams 里决定模型输入数据的 7 个路径 / 设置，训练与生成同名同义。
不读回（同名不同义或属于本次运行）：lib、paths、person_attr（训练 = 逐人形态量替换；生成 = 单位换算用）、
arm、seed / seeds、runs / out、smoke、manifest_out、allow_overwrite 等。"""


def explicit_keys(parser, argv=None):
    """命令行上显式给出的参数（dest 集合）：默认值临时换成 argparse.SUPPRESS 再解析一遍，解析完复原（相当于 TalkingGaussian 的 fill_none，但不改默认值）"""
    keep = [(a, a.default) for a in parser._actions]
    try:
        for a, _ in keep: a.default = argparse.SUPPRESS
        ns, _ = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    finally:
        for a, d in keep: a.default = d
    return set(vars(ns))


def get_combined_args(parser, args, cfg_path, whitelist, argv=None):
    """按白名单把 cfg_args.json 里训练时的值读回 args（原地改），返回记录。规则见模块说明。"""
    raw = open(cfg_path, 'rb').read(); saved = json.loads(raw)['args']; given = explicit_keys(parser, argv)
    acts = {a.dest: a for a in parser._actions}
    rec = dict(cfg=str(cfg_path), md5=hashlib.md5(raw).hexdigest(), whitelist=list(whitelist), applied={}, kept_cmdline={}, not_in_cfg=[], empty_in_cfg=[])
    for k in whitelist:
        if k not in acts: raise SystemExit(f'get_combined_args: --{k} is not an argument of this program')
        if k not in saved: rec['not_in_cfg'].append(k); continue
        v = saved[k]
        if v is None or v == '': rec['empty_in_cfg'].append(k); continue
        cur = getattr(args, k)
        if k in given: rec['kept_cmdline'][k] = dict(cmdline=str(cur), saved=str(v), same=bool(str(cur) == str(v))); continue
        try: nv = acts[k].type(v) if acts[k].type else v
        except (TypeError, ValueError): raise SystemExit(f'get_combined_args: --{k}: read {v!r} from {cfg_path}, expected a value of type {type(cur).__name__}')   # T2：带说明的退出（原为 ValueError）
        if type(nv) is not type(cur): raise SystemExit(f'get_combined_args: --{k}: type {type(nv).__name__} from {cfg_path} != {type(cur).__name__}')
        rec['applied'][k] = dict(old=str(cur), new=str(nv), changed=bool(str(cur) != str(nv))); setattr(args, k, nv)
    return rec


def apply_roots(parser, args, argv=None, skip=()):
    """T2：--source_path 给出且与默认（config.D80，逐字）不同时，把默认值在旧根下面的路径参数换到新根下。
    优先顺序：命令行显式 > --load_cfg 读回（skip 传入读回改过的键）> 路径根推出 > 默认。不给 --source_path（或给的与默认相同）时什么都不做。返回记录。"""
    d0 = str(CF.D80); rec = dict(source_path=getattr(args, 'source_path', None), applied={})
    if getattr(args, 'source_path', d0) == d0: return rec
    given = explicit_keys(parser, argv)
    if 'source_path' not in given: return rec
    for a in parser._actions:
        k, d = a.dest, a.default
        if k == 'source_path' or k in given or k in skip: continue
        if isinstance(d, str) and (d == d0 or d.startswith(d0 + '/')):
            nv = args.source_path + d[len(d0):]; rec['applied'][k] = dict(old=d, new=nv); setattr(args, k, nv)
    return rec
