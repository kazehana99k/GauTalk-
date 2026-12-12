# GauTalk++：头部运动与表情生成

[English](README.md) | **中文**

本目录训练 GauTalk++ 模型，生成头部运动与表情参数流。渲染成视频见[顶层 README](../README_zh.md)。

程序从预处理好的缓存起步：HuBERT 语音特征、逐词时间戳、EMICA 头部姿态、OpenFace AU 强度。从原始视频生成这些缓存的程序不在本仓库。全部输入、各程序参数与读数字段见 [docs/REFERENCE_zh.md](docs/REFERENCE_zh.md)。

## 安装

```bash
conda create -n gautalk python=3.11
conda activate gautalk
pip install torch                  # 按本机 CUDA 版本安装
pip install -r requirements.txt
```

程序用 `python -I -B` 运行。训练与生成缺省用显卡 0；换显卡设 `GPU=<n>`，只用 CPU 设 `GPU=-1`。

## 目录

```
train.sh      流程脚本
scripts/      数据准备：上下文表、编码器、粗类、分片
s8/           参照说话人的校准、片段库、实现层
s9/           动作单元模型的训练
s11/          生成与读数
expr/         表情库、表情合成与读数
gtlib/        库模块（gtlib/paths.py 管根目录与文件名）
arguments/    共用的命令行参数组
docs/         参考文档
```

模型以头部运动片段为单位。动作单元模型根据语音、词类标签（词表里的词，如否定词，打上的标记）和说话状态，为每段选一个类别和一个离散码。实现层（realiser）把它们变成连续轨迹，细节取自从参照说话人检索到的片段。表情不训练：每段按生成的段长、首尾眉部水平与眨眼，从本人的表情库里取一行。

## 流程

`train.sh` 依次执行下面各步。每一步都要 `DATA_ROOT`（输入缓存）、`RUNTIME_ROOT`（输出）和 `WORK_ROOT`（特征缓存与第三方资源）。

- `prepare`：建上下文表、编码器、粗类、语音嵌入，以及 HDTF 与逐人分片。另需 `TG_ROOT`、`R91_ROOT`、`R90_ROOT`。
- `pretrain`：训练参照说话人模型与实现层，再对 HDTF 各组做预训练。每组都要 `EXCLUDE_<G>`，或给 `--no_exclude`。
- `finetune`：对每个说话人做 250 步开环微调（输入真实的前文片段）和 250 步闭环微调（输入模型自己生成的片段）。需要 `PERSONS` 与 `PERSON_GROUP`。
- `generate`：写出词类标签打开（`NEW_G30`）与置空（`NEW_NULL`）的两份运动流。
- `expr`：建每个人的表情库，写出表情流（CPU，不训练）。
- `read`：比较生成流与真人数据，写出 json 读数（CPU）。

```bash
export DATA_ROOT=<data> RUNTIME_ROOT=<outputs> WORK_ROOT=<work>
bash train.sh --step prepare TG_ROOT=<TalkingGaussian> R91_ROOT=<r91> R90_ROOT=<r90>
bash train.sh --step pretrain EXCLUDE_G1=P1,P2 EXCLUDE_G2=P3,P4 EXCLUDE_G3=P5,P6
bash train.sh --step finetune PERSONS=P1,P3 PERSON_GROUP=P1=G1,P3=G2
bash train.sh --step generate PERSONS=P1,P3
bash train.sh --step expr PERSONS=P1,P3
bash train.sh --step read PERSONS=P1,P3
```

`--step all` 跑全部步骤。`--dry_run` 只打印命令，`--help` 列出全部变量与缺省值。

BEAT 是可选的。`USE_BEAT=1 BEAT_HOLDOUT=<说话人>` 准备 BEAT 数据，`ARM=B` 用它训练（缺省 `ARM=A`，不用 BEAT）。

## 输出

全部输出在 `<RUNTIME_ROOT>/r80_noqwen/` 下（程序帮助里称为 `D80`）：

```
s8/ref/                        参照说话人模型、校准、片段库、实现层
s9/pt/<G>_s<k>/                各组预训练模型
s10/ft250/<ARM>/<P>_s<s>/      微调后的模型
s11/gen/<ARM>/<P>/             运动流 NEW_G30.npz、NEW_NULL.npz（另有 json）
expr/lib/                      表情库
s11/expr/<ARM>/<P>/            表情流；渲染器读 EXPR_NEW_G30_au.npy
s11/read/                      读数 json
```

运动流含 `rot` 与 `tr`（`[样本, 帧, 3]`，25 fps）、`off`（片段边界）、`T`（各片段帧数）。渲染器用的表情文件是 `[样本, 帧, 6]`：AU01、AU04、AU05、AU06、AU07、AU45。

## 单独运行某个程序

每个程序都可以单独运行：

```bash
python -I -B s11/synthesize_motion.py -h
```

根目录参数（`--data_root`、`--runtime_root`、`--work_root` 等）对所有程序都一样，列在每个 `-h` 的末尾。

## 许可

只供非商业的研究与教学使用，见 [LICENSE](LICENSE)。第三方工具与数据集适用各自的许可。
