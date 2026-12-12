# GauTalk++ 参考文档：输入、程序与读数

[English](REFERENCE.md) | **中文**

本文件汇集 `gautalkpp/` 的细节。简要说明见 [README](../README_zh.md)。

> 本目录是仓库中生成参数流的部分；用 TalkingGaussian 把生成的参数流渲染成视频，见[顶层 README](../../README_zh.md) 与[渲染参考文档](../../renderer/docs/REFERENCE_zh.md)。

> 本仓库目前供方法实现对照，所需的多项预处理输入需自备（见第 2 节输入表），尚不能仅凭公开数据一键复现。

本仓库是 GauTalk++ 头部运动与表情参数部分的训练、生成与读数代码。方法根据语音及其词级文字，生成说话人头部六个自由度
（三轴转动、三轴平移）的运动参数流与面部动作单元（AU）强度的表情参数流，可交给 TalkingGaussian 一类渲染器出视频。本仓库的程序不直接读原始语音或视频：
输入是事先准备好的逐人分片与特征缓存（HuBERT 语音特征、带时间戳的 ASR 词、跟踪得到的逐帧头部姿态等，见第 2 节输入表），
仓库从这些缓存起步。方法分三层，表情接在后面：

1. **动作单元层**：把头部运动切成片段，按语音、词类标签（指定词，见下表）与说话状态逐段生成片段类别（K4 粗类）与离散码；
2. **实现层（realiser）**：把类别与码变成连续轨迹，片段细节从参照说话人的片段库里检索；
3. **个人化**：在 HDTF 多人数据上分组预训练，再对每个目标说话人做 250 步开环 + 250 步闭环微调；
4. **表情**：不另训练。以头部生成给出的每段条件在目标说话人自己的表情片段库里检索一行，眉的段内形状、眨眼与 AU04–07 曲线都取这一行（第 5 节“表情”）。

仓库含头部运动与表情参数流（AU01/02/04/05/06/07/45）的程序，不含渲染。仓库只含代码；数据、第三方工具与其权重需按下文自行准备。

### 文中与程序里的名词

| 名词 | 含义 |
|---|---|
| D80 | 本流程产物的根目录 `<runtime_root>/r80_noqwen/`（目录名沿用实验编号，见第 3 节） |
| 参照说话人 | 片段库与实现层所用的一位参照说话人（单人长视频）。程序里的取值固定为 `ref`（`--data ref`、`--query_attr_units ref` / `ref_retrieval`）；它的数据在数据树里用的名字由 `--file_names` 的 `ref_name` 给（缺省 `ref`，即运行目录 `s8/ref/`），转折点门限文件名由 `ref_hyst` 给（缺省 `h_ref.npy`） |
| 指定词（词类） | 词表定义的词类（类名见 `s11/s11lib/common11.py` 的 `CATS`）。词类标签是动作单元层的输入之一；语义读数在这些类的词处计算 |
| K4 | 片段的 4 个粗类（动作单元层先生成粗类，再生成离散码） |
| E3 | 参照说话人的动作单元层模型（`train_motion.py --arm E3`）；`r80_k4.py` 里另有同名的只报告对照（新旧 K4 粗类的一致度），两者无关 |
| E4 | `r80_k4.py` 的合法转移掩码检查（只报告） |
| CAL4 | 校准一步（`s8/calibrate.py`）写出的校准文件 `CAL4_<臂>_….json`，实现层训练（`train_realiser.py fit --cal4`）读它 |
| h2set | HDTF 训练录像单元表：哪些录像单元、哪些片段进入预训练（第 2 节输入表） |
| 臂 | 一组生成或训练设置的名字，如 `NEW_G30`（语义打开）、`NEW_NULL`（语义置空）、train.sh 的 `ARM=A / B` |
| RB | 较早一版主模型的生成流（reference baseline）。读数里作对照列；本仓库不生成它，可以不给 |
| 门、门记录 | 程序在关键步骤做的核对（名字形如 `G-XXX`），结果写成 json；不过时程序退出并说明原因 |

## 1. 环境

- Linux、NVIDIA GPU（训练与生成默认用显卡 0；读数全在 CPU）。
- Python 3.11，PyTorch 2.x（CUDA 12），numpy 1.26，scipy，scikit-learn，pandas，soundfile，threadpoolctl。
  我们测试过的版本：Python 3.11.15、torch 2.11.0+cu128、numpy 1.26.4、scipy 1.17.1、scikit-learn 1.9.0、pandas 3.0.3。
- 建议一律用 `python -I -B` 运行（不读用户 site-packages、不写 .pyc）。

```bash
conda create -n gautalk python=3.11
conda activate gautalk
pip install torch numpy==1.26.4 scipy scikit-learn pandas soundfile threadpoolctl
# 或按测试过的版本装：pip install -r requirements.txt（torch 的 CUDA 版本请按本机另装）
```

依赖清单 `requirements.txt` 只列仓库程序实际 import 的第三方 Python 包，版本取自我们测试用的环境。
不含第三方工具（EMICA / FLAME、OpenFace、HuBERT、WhisperX、TalkingGaussian，见第 2 节）：它们要按各自的说明另装，只有准备输入缓存时才用到。

显卡、线程与环境变量：
- 显卡编号：环境变量 `CUDA_VISIBLE_DEVICES`，或程序的 `--gpu N`；都不给时用 0。
- 只用 CPU：`CUDA_VISIBLE_DEVICES=-1 RT_CPU=1`（或程序的 `--device cpu`）。
- 线程数：`OMP_NUM_THREADS` 或程序的 `--threads N`。
- `GT_PYTHON`：库代码启动子进程时用的 python（缺省为当前解释器）；`GT_QWEN_PYTHON`：句向量特征一步所用环境的 python（只有那一步需要）。
- `GT_PATH_ALIASES='甲=乙;丙=丁'`：同一目录有两种写法时（如主机路径与容器挂载路径），读数比较记录里的路径前先把前缀甲换成乙（缺省不换）。

## 2. 第三方工具与数据（本仓库不收它们的代码与权重）

| 工具 | 下载什么 | 用来提取什么 |
|---|---|---|
| EMICA（含 FLAME 模型） | EMICA 代码与预训练权重、FLAME 2020 模型 | 每帧头部姿态（旋转 / 平移）、下颌、表情系数、形状码（npz） |
| OpenFace 2.x | `FeatureExtraction` 可执行文件与模型 | 每帧头部姿态与面部动作单元强度（csv），用于跟踪核对与表情（AU01–07、AU45 的 `_r` 与 `AU45_c`） |
| HuBERT | HuBERT 语音预训练模型 | 25 fps 对齐的语音特征（上下文的 hub 列） |
| WhisperX | WhisperX 及其对齐模型 | 带时间戳的词（ASR 词与词类标签的来源） |
| TalkingGaussian | 渲染器代码与场景 | 生成参数流出视频；部分读数读其场景文件（`--tg_root`） |

数据集：HDTF（多人预训练与逐人微调）、一位参照说话人的单人长视频（片段库与实现层）、BEAT（肯定词窗口；可选，见第 4 节 `USE_BEAT`）。
请按各数据集的许可自行下载。

**本仓库不含从原始视频到各缓存的程序。** 下表是各步要读的全部输入：“本仓库生成”的由前面的步骤写出，“外部提供”的必须事先放好
（缺省位置如表；每一项都可以用所列参数改到别处）。没有“外部提供”中标为必需的文件时，对应的步骤跑不通。

| 输入 | 缺省位置 | 来源 | 谁读、用哪个参数改 |
|---|---|---|---|
| 参照说话人片段缓存（`spans.json`、`meta.pkl`、`s_*.npy`、`f_*.npy`） | `<data_root>/ob_base_r1/cache/` | 外部提供（必需） | `scripts/r80_*.py` 的 `--ref_cache` |
| 参照说话人残差路径表（`rf.npy`、`rf_sd.npz`） | `<data_root>/sg/sgk2/resid/tables/` | 外部提供（必需） | `r80_sgk / r80_k4 / r80_es` 的 `--resid_tables`；`r80_b4g / r80_r40` 的 `--rf_sd` |
| HuBERT 特征的 PCA（`s3_hubpca.npz`） | `<data_root>/csv/` | 外部提供（必需） | `r80_b4g / r80_r40` 的 `--hub_pca` |
| 参照说话人标准化参照（`ob_ref` 文件名见 `FILE_NAMES`） | `<data_root>/r16_pretrain/out/` | 外部提供（必需） | `r80_b4g / r80_r40` 的 `--ob_ref` |
| 片段三项形态量的均值 / 标准差（`attr_stats`） | `gtlib/sg/p4attr.py` 的 `STATS_FILE`（数据树内） | 外部提供（必需） | `r80_b4g / r80_r40` 的 `--attr_stats` |
| 参照说话人语义分量 | `<data_root>/sg/p3/sem/feats/` | 外部提供（必需） | `s8/prepare_ref_sem.py --part_dir` |
| 参照说话人片段时长分档与片段库特征（`dur_edges.npy`、`h_ref.npy`，后者的文件名见 `FILE_NAMES` 的 `ref_hyst`） | `<data_root>/ob_base_r1/build/` | 外部提供（必需） | token 库、校准、实现层、生成、读数（库模块） |
| 实现层片段样例库（`exlib.npz`） | `<data_root>/sg/p3d/fix/out/` | 外部提供（必需） | `train_realiser.py stats / fit`、生成（库模块） |
| 平移回归系数（`ref_fit.npz`） | `<data_root>/sg/p3d/diag/out/` | 外部提供（必需） | 生成；`read_s11 prepare / axes` 的 `--ref_fit` |
| 早期单段 / 联合模型参数（`s1_model.npz`、`s2_joint_model.npz`） | `<data_root>/csv/` | 外部提供（必需） | `r80_b4g`、`r80_r40`（库模块） |
| 段级先验检查点（`deltaseg_main.pt`） | `<r91_root>/M2_PRIOR/ckpt/` | 外部提供（必需） | `r80_b4g`、`r80_r40`（库模块）；所以 prepare 要 `--r91_root` |
| FLAME 模型（两个文件） | `<work_root>/EmoTaG/asset/flame/` | 外部提供（必需） | `r80_b4g`、`r80_r40` |
| HuBERT 特征与 ASR 词缓存 | 参照说话人：`<work_root>/.scratch_r91/m13/` 下的 `hub_full/<录像>.npy`（25 fps HuBERT 特征）、`asr_snapped/<录像>.json`（带时间戳的词）、`wav/`；部分库模块另读 `<work_root>/.scratch_r91/m3/hub_m3.npz`。HDTF：`<runtime_root>/r30_hdtf/` 下的 `hub_full/`、`asr_snapped/`（见下一行） | 外部提供（必需） | 库模块读取；位置随 `--work_root`、`--runtime_root` 改 |
| HDTF 跟踪单元（`npz/`、`of/`、`scdet/`、`state/`、`wav/`、`events/`、`hub_full/`、`asr_snapped/`） | `<runtime_root>/r30_hdtf/`（另放一处时须同时设环境变量 `R30_D`、`R30_C`、`R30_TAGP`） | 外部提供（必需） | `r80_b4g`、`r80_r40`；`read_s11 accept` 也读 `asr_snapped/` |
| HDTF A/B 批的身份表 | `<data_root>/r30_hdtf/identity_B.json` | 外部提供（必需） | `r80_b4g --identity`（train.sh 的 `HDTF_IDENTITY`） |
| 人物分组文件（22 人的录像单元、片段角色 ft_tr / ft_va / test 与组号） | `<data_root>/r40_multiid/out/SPLIT_R40.json` | 外部提供（必需） | `r80_r40 --split`、`prepare_attr --split_json`、`synthesize_motion --split_file`、`read_s11` 各子命令的 `--split_file`（`--persons 22 / 21` 的人群也取自它；这些入口把它交给 `gtlib.paths.set_split_file`，库函数经 `gtlib.paths.split_file()` 读同一文件）；train.sh 的 `SPLIT_FILE` |
| HDTF 训练录像单元表（h2set） | `<runtime_root>/r80_noqwen/h2set/`（`s8/gauhead/config.py` 的 `NEW['h2set']`） | 外部提供（必需；本仓库不生成，虽然在 D80 下） | 训练程序 `--data hdtf30` 时的 `--h2set`、`prepare_beat --h2set`。训练时核对它与分片索引是同一批片段（逐片段比人物、录像、起点、长度、段数、分片文件名，不比分片 md5），所以重跑 prepare 后仍可用 |
| HDTF 三轴形态量表（`hdtf_attr_v2.npz`） | `<runtime_root>/r75_axisattr/attr/`（`config.py` 的 `NEW['hdtf_attr']`） | 外部提供（可给 `none` 不用） | 训练程序的 `--hdtf_attr` |
| 参照说话人形态量表目录 | `<data_root>/r75_axisattr/attr/` | 外部提供（必需） | 训练程序的 `--attr_dir` |
| 实现层参照（`<data_root>/r10/train/ref/`、`<runtime_root>/r10/round2/ref/`、`round3/ref/`） | 数据树 / 运行产物树 | 外部提供（必需） | 训练、生成程序（库模块） |
| 生成的采样界：人群界 `BOUNDS_R66.json`、逐人界 `BOUNDS_R66_PERSON.json` | `<data_root>/r66_recipefix/out/gen_bounds/` | 外部提供（`--bounds own / pop` 时必需；本仓库没有生成它们的程序） | `synthesize_motion --bounds_pop / --bounds_person`（train.sh 的 `BOUNDS_POP`、`BOUNDS_PERSON`）。`--bounds own` 要求每个人都在逐人界文件里（现有文件只有分组文件里的 22 人），不在就报错；别的人用 `BOUNDS=pop` 或 `none` |
| 读数的真人一侧逐人分片（`<P>.pkl`，取其 test 片段） | `<runtime_root>/r40_multiid/b4/`（`read_s11` 缺省） | 外部提供，或用本仓库 prepare 写的 `D80/r40/b4`（train.sh 缺省） | `read_s11` 各子命令的 `--real_shards`（train.sh 的 `REAL_SHARDS`）；缺某人的分片时 prepare 打印并不列，accept 报错 |
| 注入位置 `sites/<P>.json` | `<runtime_root>/r74_labelprobe/sites/` | 外部提供（只有 `axes`、`armsel` 用） | `read_s11 --sites_dir`；train.sh 只在给了 RB 流（跑 `axes`）时列它，缺某人的文件时打印并不列 |
| 读数门槛文件 `S8_THRESHOLDS.json` | `<data_root>/r80_noqwen/gates/`（`common11.py` 的 `THR`） | 外部提供（在较早一版模型的流上算出；本仓库不含生成它的程序） | 只在 `accept` 给了较早一版模型的流（RB）时与 `midchk` 读；`read_s11 prepare` 也只在这两种情况列它 |
| 较早一版流程的 K4 类别表、合法掩码 | `<data_root>/sg/p2b/coarse/codes/`、`sg/p2c_e/gates/` | 外部提供（可选） | `r80_k4 build` 的 `--old_classes`、`--old_legal_mask`：只用于只报告的对照 E3 / E4，没有就跳过并打印 |
| 较早一版流程的编码器、中心、句向量 PCA、旧分片索引 | `<data_root>/sg/sgk2/vq/runs` 等 | 外部提供（可选） | 只给 `r80_k4 repro`、`r80_b4g --repro`（与旧产物的复现核对）用；正常的 prepare 不读 |
| BEAT 数据 | 见 `s9/prepare_beat.py -h` | 外部提供（`USE_BEAT=1` 时） | `s9/prepare_beat.py` |
| OpenFace csv（每个录像单元一个 `<录像单元>.csv`；用到 `confidence`、`success`、`AU01_r`–`AU07_r`、`AU45_r`、`AU45_c` 列） | `<runtime_root>/r30_hdtf/of/` | 外部提供（expr 与表情读数必需） | `expr/*.py` 的 `--of_dir`（train.sh 的 `OF_DIR`） |
| 上下文表与标准化参照、编码器、K4 粗类 / 中心 / 合法掩码、动作与语音嵌入、HDTF 与逐人分片、语义帧、逐人形态量 | D80 下（第 3 节） | 本仓库生成（prepare） | 后续各步 |

prepare 不要求任何“与旧产物复现一致”的记录；`r80_b4g / r80_r40` 只有给了 `--check_repro` 时才要求 `--repro` 写的复现记录已通过。

## 3. 目录与根目录参数

所有程序都用同一组根目录参数（由 `gtlib/paths.py` 在程序解析自己的参数之前取走，放在命令任何位置都可以；
每个程序 `-h` 的末尾都列出这一组）：

| 参数 | 含义 |
|---|---|
| `--data_root DIR` | 实验数据树：参照说话人缓存、语义分量、冻结库数据、形态量表（见第 2 节） |
| `--runtime_root DIR` | 运行产物树：本流程的输出在 `<runtime_root>/r80_noqwen/` 下（下称 D80）；HDTF 跟踪单元在 `<runtime_root>/r30_hdtf/`。例外：`r80_k4 / r80_es / r80_r40` 的核对记录缺省写到 `<data_root>/r80_noqwen/gates/`，用 `--gate_dir` 改（train.sh 传 `GATE_DIR`，缺省 `D80/gates`） |
| `--work_root DIR` | 工作树：特征缓存（HuBERT、ASR 等）与第三方资产 |
| `--tg_root DIR` | TalkingGaussian 目录（部分读数用；`r80_b4g`、`r80_r40` 载入的库模块也要它） |
| `--r91_root` / `--r90_root` | 较早的实验树。`r80_b4g`、`r80_r40`（prepare）必须给：它们载入的库模块用这两个根拼路径，其中只真正读 `<r91_root>/M2_PRIOR/ckpt/deltaseg_main.pt`；train.sh 的 prepare 一步要求 `TG_ROOT`、`R91_ROOT`、`R90_ROOT` 都给 |
| `--hdtf_run_root` / `--hdtf_out_root` | HDTF 分阶段代码的运行 / 输出根（只有用到 `gtlib/hdtf/r30h_lib` 的程序需要） |
| `--file_names k=名字,...` 或 `--file_names names.json` | 中间文件的文件名（缺省是中性名，见 `gtlib/paths.py` 的 `FILE_NAMES`；其中 `ref_name` 是参照说话人数据在数据树里的名字，`ref_hyst` 是它的转折点门限文件）。只有数据树是用别的名字生成的时才需要给 |

某个程序用到了一个没给的根目录时，立即退出并指出缺哪个参数；只有单独给出 `-h` / `--help` 时不需要任何根目录。
同一个根目录参数给两次、值为空、`--file_names` 指向不存在的 json，都会退出。

D80 下的主要产物（由第 4 节各步写出；`h2set/` 不是，见第 2 节）：

```
<runtime_root>/r80_noqwen/
  tables/            上下文表（142 列，不含大语言模型输入）、标准化参照
  sgk2/runs/         动作 / 语音编码器（C_s0–8、VQ_c1_K8_s0–8）
  coarse/            K4 粗类、中心、合法转移掩码
  feats/             逐帧语音嵌入、逐段动作嵌入、动作目标
  b4/AB/             HDTF 分片（及上一级的分片索引）
  r40/b4/<P>.pkl     逐人分片（微调与生成用）
  s8/sem/            参照说话人语义帧
  s8/attr/           逐人三轴形态量
  s8/ref/            参照说话人模型（mlm/、e3/）、校准（calib/）、token 库（lib/）、实现层（ld/、ref/）（train.sh 的 REF_OUT；目录名 = --file_names 的 ref_name，缺省 ref）
  s9/beat/           BEAT 输入分片（USE_BEAT=1）
  s9/pt/<G>_s<k>/    HDTF 分组预训练模型
  s10/ft250/<臂>/<P>_s<s>/   逐人微调模型
  s11/gen/<臂>/<P>/  生成的参数流（npz + json；语义打开 NEW_G30、语义关闭 NEW_NULL）
  expr/lib/<P>.npz、<P>_au4.npz   逐人表情片段库（眉与眨眼；AU04–07）
  s11/expr/<臂>/<P>/ 表情参数流 EXPR_NEW_G30.npz 与渲染器用的 EXPR_NEW_G30_au.npy
  s11/read/          读数 json
```

## 4. 流程脚本 `train.sh`

`train.sh` 把第 5 节的程序按 prepare → pretrain → finetune → generate → expr → read 串起来；每一步都可单独跑。
它不是从原始视频开始的一键流程：prepare 的输入见第 2 节。

```bash
bash train.sh --step pretrain DATA_ROOT=/path/data RUNTIME_ROOT=/path/runtime WORK_ROOT=/path/work \
     EXCLUDE_G1=P1,P2 EXCLUDE_G2=P3,P4 EXCLUDE_G3=P5,P6
bash train.sh --step finetune ... PERSONS=P1,P3 PERSON_GROUP=P1=G1,P3=G2
bash train.sh --dry_run --step all     # 只打印命令（没给的变量显示为 <变量名>）
bash train.sh --help                   # 列出全部变量、缺省值与说明
```

必须给的变量（缺了就报错退出）：
- `DATA_ROOT`、`RUNTIME_ROOT`、`WORK_ROOT`；
- prepare：`TG_ROOT`、`R91_ROOT`、`R90_ROOT`（见第 3 节）；
- pretrain：`PT_GROUPS`（缺省 `G1 G2 G3`）里每一组的 `EXCLUDE_<组>`（该组留出的测试人物，逗号分隔；交叉拟合的前提）。
  确实要让每组都用全部人物时显式给 `--no_exclude`；训练程序本身在 `--data hdtf30` 时也要求 `--exclude_persons` 与 `--no_exclude` 二者给其一；
- finetune：`PERSONS` 与 `PERSON_GROUP`（每个人从哪一组的预训练模型微调；该人必须在那一组的 `EXCLUDE_<组>` 里）；
- `USE_BEAT=1` 时：`BEAT_HOLDOUT`（留出的 BEAT 示例说话人；train.sh 也把它作为 `synthesize_beat / read_beat` 的 `--holdout` 传入，两个程序的缺省是论文用的三位）。

finetune 的种子 s 从预训练种子 k = s − 3 起步，k 不在 `SEEDS_PT` 里时报错退出。

| 步 | 做什么 | 输入 → 输出（变量） |
|---|---|---|
| prepare | 上下文表、编码器、K4 粗类、逐帧语音嵌入、HDTF 与逐人分片、参照说话人语义帧、逐人形态量；`USE_BEAT=1` 时另做 BEAT 分片与留出目标 | `DATA_ROOT`、`WORK_ROOT`、`HDTF_IDENTITY` → `D80`、`PREP_OUT`、`BEAT_OUT`、`BEAT_TARGETS` |
| pretrain | 参照说话人模型（MLM → 开环 ol → s2 → 闭环 cl）、校准、token 库、实现层；HDTF 分组预训练（每组留出 `EXCLUDE_<组>`） | `PREP_OUT`、`D80` → `REF_OUT`、`PT_OUT` |
| finetune | 逐人 250 步开环 + 250 步闭环微调（种子 s 用预训练种子 k = s − 3） | `PT_OUT`、`D80/r40/b4` → `FT_OUT/<ARM>` |
| generate | 生成参数流，语义打开（NEW_G30）与关闭（NEW_NULL）各一份；`USE_BEAT=1` 时另生成 BEAT 留出说话人 | `FT_OUT`、`REF_OUT/ld`、`SPLIT_FILE`、`BOUNDS_POP / BOUNDS_PERSON`（`BOUNDS`） → `GEN_OUT` |
| expr | 表情参数流（CPU，不训练）：建逐人表情库，再由语义打开的生成流 NEW_G30 合成表情 | `D80/r40/b4`、`OF_DIR`、`GEN_OUT`、`SPLIT_FILE` → `EXPR_LIB`、`EXPR_OUT` |
| read | 读数（CPU），见下 | `GEN_OUT`、`EXPR_OUT`、`REAL_SHARDS`、`OF_DIR`、`SPLIT_FILE` → `READ_OUT` |

`ARM=A` 为不加 BEAT 的主模型，`ARM=B` 在 s2 / cl 两阶段加入 BEAT 肯定词窗口（需要 `USE_BEAT=1`）。`USE_BEAT=0`（缺省）时所有 BEAT 步骤都跳过并打印说明。

read 一步用到的流：
- 本仓库生成的 `NEW_ON` / `NEW_OFF`（generate 写的 NEW_G30 / NEW_NULL）；
- 较早一版模型的语义打开 / 关闭两条流 `RB_ON_TPL` / `RB_OFF_TPL`（路径模板，`{P}` = 人物）。本仓库不生成它们；没给时 `accept` 照常读新模型自身的各项读数，跳过与较早一版模型的比较（输出 json 的 `8.3` 一项与各表的 RB 列，见第 6 节）并打印说明；`axes` 需要它们，没给就跳过；
- 公开方法的流 `METHODS_DIR/<P>/<方法>.npz`（方法名见 `METHODS`）。没给时 `accept` 加 `--no_methods`，跳过与公开方法的比较并在输出里写明；
  给了就必须 13 个方法都在；
- `accept` 读 `PERSONS` 里的人物（train.sh 传 `--persons "$PERSONS"`；单独运行时缺省 `--persons 22` = 分组文件里固定的 22 人）。
  真人一侧取 `REAL_SHARDS/<P>.pkl` 的 test 片段（缺省为 prepare 写的 `D80/r40/b4`），所以分组文件之外的人只要有逐人分片也能读；
  组内 21 人的描述读数只在 `--persons 22 / 21` 时做。输出 json 的 `8.5` 一项核对生成门记录是否齐全且通过；这些门记录由本仓库之外的核对工具写出，
  本仓库与 train.sh 都不生成它们，train.sh 也不给 `--gate_files` / `--train_gate_files`。两者都没给时 `8.5` 记为“未运行”
  （`status = not_run`、`PASS = null`）：意思是这一项没有做核对，不是核对不过；它不计入 `hard_stop`（此时 `hard_stop` 只汇总 `8.1`、`8.2`，并有 `hard_stop_note` 说明）。
  给了门记录时 `8.5` 照常核对，缺任何一份记不过；
- `USE_BEAT=1` 时另读 BEAT 留出说话人（`read_beat.py read`）；
- 表情参数流（`EXPR_OUT/<ARM>`）：`read_expr.py intensity`；`EXPR_CONTROLS=1`（缺省）时另有 `read_expr.py frag`（要 expr 一步写的三个对照臂）。

## 5. 各程序与主要参数

每个程序都可单独运行：`python -I -B <程序> -h` 看全部参数；根目录参数见第 3 节。

### 数据准备
| 程序 | 作用 | 主要参数 |
|---|---|---|
| `scripts/r80_ctx.py` | 上下文表（hub / pa / ev_z / lex4 / presence，142 列） | `--qwen off`（不用大语言模型列）、`--out`、`--ref_cache` |
| `scripts/r80_sgk.py` | 训练动作 / 语音编码器 | `--method C\|VQ`、`--cfg c1`、`--K 8`、`--seeds 0-8`、`--runs`（即 `--out`）、`--ctx`、`--device` |
| `scripts/r80_k4.py` | K4 粗类、中心、动作嵌入、合法掩码 | 位置参数 `build`（`repro` 为与旧表的复现核对）、`--runs`、`--out`、`--feats_out`、`--gate_dir`、`--old_classes`、`--old_legal_mask`（可选对照） |
| `scripts/r80_es.py` | 逐帧语音嵌入（GPU） | `--runs`、`--ctx`、`--feats`（k4 写的动作嵌入）、`--out`、`--gate_dir`、`--device`、`--feat_cos_min`（缺省 0.999）、`--emt_cos_min`（缺省 0.9999）。两项核对查嵌入表与编码器检查点是否出自同一次训练；编码器若在另一种设备上训练（显卡 bf16 训练、处理器上核对），余弦约 0.9998，用 `--emt_cos_min 0.999`（train.sh 的 `EMT_COS_MIN`） |
| `scripts/r80_b4g.py` | HDTF 分片 | `--batch AB --identity <json> --tag AB`、`--out`、输入（`--runs`、`--centroids`、`--ref142` 等，见上表）、`--device`、`--check_repro` |
| `scripts/r80_r40.py` | 逐人分片 | `--persons A,B` 或 `--all`、`--split`、`--out`、`--gate_dir`、与 `r80_b4g` 相同的输入参数、`--device`、`--check_repro` |
| `s8/prepare_ref_sem.py` | 参照说话人语义帧 | `--part_dir`、`--spans`、`--splits 0-7`、`--out` |
| `s8/prepare_attr.py` | 逐人三轴形态量 | 子命令 `persons --out`；`verify` 为核对 |
| `s9/prepare_beat.py` | BEAT 输入分片 | `--mode new`、`--out`、`--vq_runs`、`--centroids`、`--device` |
| `s11/beat/make_beat_targets.py` | BEAT 留出说话人的生成目标 | `--beatfull`、`--persons`、`--check_sem_zero`、`--out` |

`scripts/r80_*.py` 的 `--out` 等输出参数不给时写到 D80 下的缺省位置（上表目录结构）。六个程序都有 `--device`（`r80_ctx`、`r80_k4` 只在 CPU 上算，接受该参数只为命令统一）；train.sh 在 `GPU=-1` 时传 `--device cpu`。

### 训练
| 程序 | 作用 | 主要参数 |
|---|---|---|
| `s9/train_mlm.py` | 动作单元层的掩码预训练 | `--data ref\|hdtf30`、`--seed`、`--runs`、`--exclude_persons` / `--no_exclude`、`--lib`、`--ref_sem`、`--sem_zero` |
| `s9/train_motion.py` | 动作单元层各阶段 | `--stage ol\|s2\|cl\|ft_ol\|ft_cl`、`--arm E3\|PT\|FT`、`--init`、`--init_full`、`--dual_path`、`--ss_ramp`、`--beat ... --beat_holdout`、`--data person --person --person_pkl --person_attr --stats_from`、`--exclude_persons` / `--no_exclude`、`--freeze heads`、`--stop_after`、`--runs` |
| `s8/calibrate.py` | 参照说话人校准（CAL4） | `--arm E3`、`--runs`、`--cl_tag`、`--attrs`、`--out_dir` |
| `s8/build_token_lib.py` | 片段 token 库 | `--seed`、`--e3_runs`、`--cl_tag`、`--nd`、`--chunk_spans`、`--out` |
| `s8/train_realiser.py` | 实现层：`stats`（特征均值 / 标准差）与 `fit`（训练） | `stats --libs --out`；`fit --arm PA --seed --libs --cal4 --feat_stats --e3_runs --cl_tag --out` |

`--data` 与 `--query_attr_units` 的参照取值固定为 `ref`（`--query_attr_units ref_retrieval`：只换检索）；参照说话人数据在数据树里的名字由 `--file_names` 的 `ref_name` 给。

### 生成
| 程序 | 作用 | 主要参数 |
|---|---|---|
| `s11/synthesize_motion.py` | 生成参数流 | `--persons`、`--ckpt_tpl`（`{P}` 人物、`{s}` 种子、`{k}`、`{G}`）、`--seeds`、`--nd`、`--bounds own\|pop\|none`、`--bounds_pop`、`--bounds_person`、`--split_file`、`--query_attr_units`、`--ld_dir`、`--sem null`、`--inject <类>`、`--out`、`--device`、`--gpu` |
| `s11/beat/synthesize_beat.py` | BEAT 留出说话人的生成 | `--beat_split`、`--holdout`，`--` 之后是 synthesize_motion 的参数 |

### 读数（CPU）
| 程序 | 作用 | 主要参数 |
|---|---|---|
| `s11/read_s11.py` | 主读数：`prepare`（流清单与临时 npz）、`accept`、`axes`（六个自由度逐轴）、`units`、`midchk`、`armsel` | `--device cpu --threads N`（放在子命令前）；`prepare --arm NAME=模板 --persons --tmp_dir --samples_out --for`；`accept/axes --arms_file --new NEW --rb RB --expect_cfg --out`；`accept/axes --persons`；`accept --no_methods`；各子命令 `--split_file`、`--real_shards`。`accept` 需要 `NEW_ON / NEW_OFF`，`RB_ON / RB_OFF` 可缺（缺时跳过与较早一版模型的比较），另需 13 个公开方法或 `--no_methods`；`axes` 需要四个臂（见第 4 节） |
| `s11/read_more.py` | 补充读数：`style`、`met`（FD / FGD）、`cmp20`、`classpause`、`attr87` 等 | 见各子命令 `-h` |
| `s11/beat/read_beat.py` | BEAT 肯定词读数 | `read --targets --arm NAME=目录 --arm_role NAME=control\|beat --stream_name --persons --holdout --out` |
| `s8/read_sem80.py` | 语义读数的临时文件与移植核对 | `prepare`、`port` |

### 表情（CPU，不训练）

表情一步只读头部生成流与本人数据，不改头部生成，也没有可训练参数：

1. **本人库**（`build_expr_lib.py`）：每人只用自己的训练片段（ft_tr）。库的一行是一段：检索键为段首 / 段末的眉部水平（AU01、AU02）与段长，
   另存眉的段内残差（减去首尾连线）、段内眨眼的起点与持续帧数、AU45_r 波形，以及同一段的 AU04–07 整段曲线。
2. **检索与合成**（`synthesize_expr.py`）：以模型生成的每段时长、首尾眉部水平、眨眼标志与位置为条件，在本人库同一眨眼格（有 / 无眨眼）里取标准化距离最近的一行；
   眉 = 模型的首尾连线 + 该行残差，眨眼的第一次放在模型给的位置、其后按该行的间隔并贴该行的 AU45_r 波形，AU04–07 取同一行的曲线按段长伸缩、接缝处摊平。
   每段的行按条件选取，不是随机抽取。AU02 只用于检索，渲染器读的六个量（AU01、AU04、AU05、AU06、AU07、AU45）由 `--export_render` 另存一份。
3. **读数**（`read_expr.py`）：参数层比较，见第 6 节。`--controls` 写的三个对照臂（SHUF：同格同长的随机行；XID：别人的库；CONST：本人的中位数常数）只供 `frag` 读数，不是方法的输出。

| 程序 | 作用 | 主要参数 |
|---|---|---|
| `expr/build_expr_lib.py` | 逐人表情片段库 | `--shard_dir`、`--of_dir`、`--split_file`、`--persons`（空 = 分组文件全体）、`--out_dir` |
| `expr/synthesize_expr.py` | 由生成流合成表情参数流 | `--gen_dir`、`--stream NEW_G30`、`--lib_dir`、`--shard_dir`、`--split_file`、`--persons`、`--controls`、`--export_render`、`--out_dir` |
| `expr/read_expr.py` | 表情读数：`frag`、`intensity` | `--expr_dir`、`--stream`、`--shard_dir`、`--of_dir`、`--split_file`、`--persons`、`--nboot`、`--seed`、`--level`、`--out`；`frag --primary_level`；`intensity --arm 名=模板`；`--fake` 先走通读数路径（真人数值换成随机数） |

依赖：生成流的 `tok_pose[:, 6:8]` 与 `tok_fine[:, 22:24]` 分别是每段段首与段末的眉部水平（与逐人分片的布局相同）。
对照臂的随机种子与 XID 的供体按分组文件全体人物排序后的序号定义，所以 `--controls` 要全体人物的库；换一个人群时对照臂随之改变。

### 其它
- `gtlib/`：模型、数据与读数的库模块（不直接运行）。`gtlib/paths.py` 管根目录与文件名。

## 6. 读数 json 里有什么、怎么看

读数程序只写 json（缺省在 `D80/s11/read/`）。区间一律是按人或按录像重抽（bootstrap）得到的 95% 区间；`est` 为点估计，`ci` 为区间，
`PASS` 为该项判据是否成立（`null` = 该项跳过，`skipped` 写明原因）。
“词处反应” Δ = 某类词处的运动量（如偏航量 `yd`）减去匹配的普通词对照的均值；ρ = Δ(生成) / Δ(真人)，1 表示与真人同量。键名里的 `8.1`–`8.5` 是读数各项的编号，不是本文的节号。

`read_s11.py accept` 的输出（`kind = R80_S11_ACCEPT`）：

| 键 | 含义 |
|---|---|
| `streams` | 读了哪些流：每个臂、每个人的流文件、md5、所用检查点 |
| `new`、`rb`、`persons22`、`persons21_ingroup` | 新模型臂名、对照臂名（没给为 `null`）、读的人、组内人 |
| `8.1` | 语义开关的作用：语义打开（`NEW_ON`）与置空（`NEW_OFF`）两条流的词处反应之差 `T`（偏航量 `yd`）；`rule` 为判据文字 |
| `8.2` | 与公开方法比：各方法 `m` 的 ρ 之差 ρ(新) − ρ(m)（`yd` 等量），Bonferroni 校正区间；`population_ingroup21`、`contrast_secondary`、`symmetric_canon`、`secondary_V`、`all_methods` 是只描述的附加读数。`--no_methods` 时为 `skipped` |
| `8.3` | 与较早一版模型（RB）比：ρ 与 `T` 的差及其下界（门槛来自 `S8_THRESHOLDS.json`）；没给 RB 时为 `skipped` |
| `8.4` | 普通词处的运动水平（`ordinary_words`：新模型、RB、真人三列）与偏高 / 偏低红旗（`red_flags`，只在有 RB 时） |
| `8.5` | 生成门记录是否齐全且通过；没给门记录时为“未运行”（`status = not_run`、`PASS = null`，见第 4 节 read 一步的说明） |
| `hard_stop` | `8.1`、`8.2`、`8.5` 三项的 `PASS` 汇总；`8.5` 未运行时只汇总 `8.1`、`8.2`（另有 `hard_stop_note`） |

`read_expr.py` 的输出（参数层，生成与真人在同一批测试片段的帧上比较，不经渲染）：

| 文件 / 键 | 含义 |
|---|---|
| `EXPR_FRAG.json`（`kind = EXPR_FRAG`） | AU04–07 与眉的四个距离：`D_dist`（逐帧值分布的 Wasserstein 距离）、`D_dyn`（100 帧窗口内标准差之差）、`D_vel`（逐帧差分分布的距离）、`D_cpl`（眉与 AU04–07 窗口内相关之差）。`arm_means` 为四个臂的人均值；`primary.P1` = FRAG − XID 的 `D_dist`、`primary.P2` = FRAG − SHUF 的 `D_cpl`（按人重抽区间）；`descriptive` 为 FRAG 对三个对照的各项；`strata` 把 P1 分成测试与库来自不同录像 / 同一录像的人 |
| `EXPR_INT.json`（`kind = EXPR_INT`） | AU01/02/04/05/06/07 的 `D_dist`、`D_dyn`（每条生成流各自对真人再平均；`ours_pooled` 只描述）、眨眼率（`blink_rate_means`）；给了 `--arm` 时 `paired` 为“本流 − 该流”的按人重抽区间与配对 t 区间 |

`read_more.py` 各子命令的输出同样按“项 → `rule` / 区间 / `PASS` 或只描述”组织；`read_beat.py read` 给 BEAT 留出说话人在肯定词窗口处的点头读数。
各 json 另有运行记录字段（参数、线程、根目录、输入文件 md5），用于复查，不是读数。

## 7. 说明

- 程序写出的 json 记录里含运行参数、线程、所用根目录与文件名、输入文件信息，便于复查。
- 多数程序遇到已存在的输出文件会拒绝覆盖；重跑某一步请换输出目录或先移走旧产物（表情的三个程序例外：直接覆盖同名输出）。
- 表情读数只在参数层（AU 强度），不经渲染；表情库只取目标说话人的训练部分。

## 8. 许可

本仓库的代码按 `LICENSE` 发布：只许非商业的研究与教学使用；修改与再分发须保留许可声明；禁止商业使用；按原样提供，不作任何担保。
第三方组件（TalkingGaussian 与渲染器、FLAME、EMICA、OpenFace、HuBERT、WhisperX 等）与各数据集（HDTF、BEAT 等）不在本仓库内，各自的许可另行适用。
