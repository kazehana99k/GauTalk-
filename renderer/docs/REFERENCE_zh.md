# GauTalk++ 渲染参考文档

[English](REFERENCE.md) | **中文**

本文件汇集 `renderer/` 的细节。简要说明见[顶层 README](../../README_zh.md)。

GauTalk++ 根据语音和逐词文字，为目标说话人生成头部运动参数流（六个自由度）和表情参数流（面部动作单元强度）。本仓库包括：

- 训练模型、生成参数流的 GauTalk++ 代码（`gautalkpp/`）；
- 给 [TalkingGaussian](https://github.com/Fictionarry/TalkingGaussian) 打的一小套补丁和驱动脚本，用说话人的三维高斯数字人把参数流渲染成视频（`renderer/`）。

本仓库**不包含** TalkingGaussian 本身：请从它自己的仓库下载指定提交，再打我们的补丁。
本仓库也不发布任何数字人检查点、标定文件、人物数据或视频。

## 1. 仓库组成

| 路径 | 内容 |
|---|---|
| `gautalkpp/` | GauTalk++ 的训练、生成与读数代码，说明见 [`gautalkpp/README_zh.md`](../../gautalkpp/README_zh.md) |
| `renderer/UPSTREAM` | 上游仓库地址、补丁所对应的提交号（以及两个子模块的提交号） |
| `renderer/apply_overlay.sh` | 核对上游提交后打补丁（`--tg_root DIR`、`--check`、`--help`） |
| `renderer/patches/` | 我们对上游文件的改动，以普通 diff 发布（不重发任何上游文件的全文） |
| `renderer/drive/` | 新写的脚本：`fit_pose_map.py`（逐个数字人的姿态标定）、`stream_to_tg.py`（参数流 + 语音 → mp4）、`tg_hubert.py`（TalkingGaussian 用的音频特征）、`common.py`（共用函数） |
| `renderer/requirements.txt` | 渲染一侧在上游环境之外还需要的包 |
| `LICENSE` | 本仓库代码的许可 |

补丁：

| 补丁 | 作用于 | 改了什么 |
|---|---|---|
| `0001-drive-inputs.patch` | `scene/dataset_readers.py`、`synthesize_fuse.py` | `transforms_val.json` 的每一帧可以另给 `aud_id`（`au.csv` 与音频特征的行号，缺省等于 `img_id`），与 `img_id`（躯干、遮罩、关键点）分开；可选的逐帧 `torso_path`；`TG_PRELOAD=0` 时逐帧读图，不一次全部读进内存；`--frames_only` 每帧写一张 PNG（`--save_alpha` 另写头部 alpha），不在内存里攒整段；新版 PyTorch 下用 `weights_only=False` 读检查点；“音频特征太短”的判断改为 `aud_id >= 长度`（上游是 `img_id > 长度`，差一） |
| `0002-neck-torso-on-the-fly.patch` | `utils/camera_utils.py` | 逐帧读图的路径也使用 `torso_path`。没有这一条，`TG_PRELOAD=0` 时会悄悄退回原来的躯干图，颈部衔接（4.2 节）根本到不了画面 |
| `0003-build-cxx17.patch` | `gridencoder/setup.py`、`gridencoder/backend.py` | `-std=c++17`（CUDA 12 / PyTorch 2.x 需要） |
| `0004-train-load-checkpoints.patch` | `train_face.py`、`train_mouth.py`、`train_fuse.py` | 用 `weights_only=False` 读检查点（PyTorch ≥ 2.6 否则拒绝读，`train_fuse.py` 读面部与嘴部检查点时停下）；旧版 PyTorch 退回原来的写法 |
| `0005-train-empty-hair-mask.patch` | `train_face.py` | 某帧没有任何头发像素时跳过面部损失里的两项头发遮罩项（对空集合取均值得 NaN，整个损失随之变成 NaN） |
| `0006-easyportrait-mmcv-without-ops.patch` | `data_utils/easyportrait/mmseg/models/losses/focal_loss.py` | mmcv 没有编译算子（`mmcv._ext`）时 EasyPortrait（牙齿遮罩）也能导入；被保护的这个损失在生成牙齿遮罩时用不到 |
| `sub-diff-gaussian-rasterization-cstdint.patch` | 子模块 `diff-gaussian-rasterization` | `#include <cstdint>`（新编译器需要） |
| `sub-simple-knn-cfloat.patch` | 子模块 `simple-knn` | `#include <cfloat>`（新编译器需要） |

`transforms_val.json` 不变、也不设 `TG_PRELOAD` 时，打过补丁的渲染器与上游行为相同，只差音频长度判断的那一处差一（0001）。补丁 0004–0006 只在上游会报错停下或得到 NaN 损失的地方改变行为。

## 2. 生成参数流（GauTalk++）

见 [`gautalkpp/docs/REFERENCE_zh.md`](../../gautalkpp/docs/REFERENCE_zh.md)：环境、第三方工具与输入缓存、流程脚本 `gautalkpp/train.sh` 和各个程序。渲染器读取每个说话人的两份输出：

- 头部运动 `s11/gen/<A|B>/<P>/NEW_G30.npz`（相对于 D80，即 `gautalkpp/docs/REFERENCE_zh.md` 定义的输出根目录；`A` / `B` 是 `gautalkpp/train.sh` 的 `ARM`，`NEW_G30` 是语义打开的那条流，`<P>` 是说话人）：`rot [路径, 帧, 3]`、`tr [路径, 帧, 3]`、`off`（片段边界，片段数 + 1 个）、`T`（各片段帧数），25 fps；
- 表情 `s11/expr/<A|B>/<P>/EXPR_NEW_G30_au.npy`：`[路径, 帧, 6]`，依次为 AU01、AU04、AU05、AU06、AU07、AU45（由 `expr/synthesize_expr.py --export_render` 从上面那条流写出）。

## 3. 渲染

下面的命令中 `GT=<本仓库>`，`TG=<你的 TalkingGaussian 目录>`。

**第 1 步：取得指定提交的 TalkingGaussian。**

```bash
git clone --recursive https://github.com/Fictionarry/TalkingGaussian.git "$TG"
git -C "$TG" checkout 9bd34f732e30cd94c0a9a087a125d2dda228e258
git -C "$TG" submodule update --init --recursive
```

**第 2 步：打补丁。**

```bash
bash "$GT/renderer/apply_overlay.sh" --tg_root "$TG"          # --check：只试不改；--help：参数说明
```

不是上述提交时拒绝打补丁（除非加 `--force`）；已经打过的补丁会报告“already applied”。

**第 3 步：环境与 CUDA 扩展。** 上游的 `environment.yml` 固定 Python 3.7、PyTorch 1.12、CUDA 11.3，并在建环境时就编译三个扩展；我们没有用它，补丁也没有在它上面测试过。我们在 Linux 上测试的是一个现成的环境（不是照这里的说明建出来的）：

| 组件 | 测试过的版本 |
|---|---|
| Python / PyTorch / CUDA | 3.11.15 / 2.11.0+cu128 / nvcc 12.8，主机编译器 gcc 9 |
| PyTorch3D（人脸跟踪） | 0.7.9 |
| face_alignment（关键点、颈部衔接） | 1.5.0 |
| mmcv（EasyPortrait 牙齿遮罩） | 1.7.1，没有编译算子的 `mmcv` 包（不是 `mmcv-full`）；需要补丁 0006 |
| TensorFlow（只用于 DeepSpeech 特征） | 2.21。`tg_hubert.py` 不让 transformers 导入 TensorFlow，并在处理器上不经 oneDNN 计算 HuBERT：两个库在同一进程里时，我们在机器繁忙时得到过错误的 HuBERT 特征 |
| transformers（HuBERT）/ lpips | 4.45.1 / 0.1.4 |

其余是上游 `environment.yml` 里不固定版本的 pip 包，再加上游 README 准备一节里的模型（人脸解析、BFM 3DMM、EasyPortrait）和生成 `au.csv` 用的 OpenFace。在打过补丁的目录里编译三个扩展（我们按自己的显卡设了 `TORCH_CUDA_ARCH_LIST`，并把 `CC` / `CXX` 设为 gcc 9 / g++ 9）：

```bash
cd "$TG"
pip install --no-build-isolation ./submodules/diff-gaussian-rasterization ./submodules/simple-knn ./gridencoder
pip install -r "$GT/renderer/requirements.txt"          # 驱动脚本另需的包；PATH 里要有 ffmpeg
```

**第 4 步：用 HuBERT 音频特征训练目标说话人的数字人。** 在打过补丁的目录里按上游 README 的预处理与训练流程做，把音频特征设为 `hubert`：

```bash
cd "$TG"
python data_utils/process.py data/<avatar>/<avatar>.mp4      # 25 fps 视频，每一帧都要有说话人
# 对同一段视频跑 OpenFace FeatureExtraction，把 csv 改名为 data/<avatar>/au.csv
export PYTHONPATH=./data_utils/easyportrait
python ./data_utils/easyportrait/create_teeth_mask.py ./data/<avatar>
python data_utils/hubert.py --wav data/<avatar>/aud.wav     # 写出 data/<avatar>/aud_hu.npy
# scripts/train_xx.sh：把 audio_extractor='deepspeech' 这一行改成 audio_extractor='hubert'
bash scripts/train_xx.sh data/<avatar> output/<avatar> <显卡编号>
```

`scripts/train_xx.sh` 把 `--audio_extractor $audio_extractor` 传给 `train_mouth.py`、`train_face.py`、`train_fuse.py` 和 `synthesize_fuse.py`，上游缺省是 `deepspeech`。数字人用的音频特征必须与 `stream_to_tg.py` 的 `--audio_extractor`（第 7 步，缺省 `hubert`）一致：数字人的音频网络接收 1024 维的 HuBERT、29 维的 DeepSpeech 或 44 维的 Esperanto 特征。`stream_to_tg.py` 从数字人的 `cfg_args` 读出 `audio_extractor`，不一致就停下。（`process.py` 缺省还会跑 DeepSpeech 特征提取，HuBERT 数字人用不到它的结果。若训练 DeepSpeech 数字人，注意它写出的是 `aud.npy`，而训练读的是 `aud_ds.npy`。）

我们的数字人是用我们自己改过的上游预处理与训练脚本训练的，不是用上面打过补丁的上游脚本；用打过补丁的上游脚本从头训练一个数字人，本仓库没有跑过。这些改动里，本仓库收了在测试环境里用户会碰到的三处：0004（PyTorch ≥ 2.6 下读检查点）、0005（没有头发像素的帧使面部损失变成 NaN）、0006（mmcv 没有编译算子时的 EasyPortrait）。没有收的：LPIPS 之前把小于 64 像素的嘴部裁切放大（只在视频远小于建议的 512 像素时需要）、容忍检测不到人脸的帧（上游要求每一帧都有说话人）、我们自己的背景图估计、人脸跟踪的固定焦距与快速模式、人脸跟踪里更大的 PyTorch3D 光栅化分箱、与本机有关的子进程启动方式，以及一个可选的残差运动模块（这里用到的数字人全部关闭）。后面几步读取数字人的数据目录（`$TG/data/<avatar>`）与输出目录（`$TG/output/<avatar>`），都不会改动它们。

**第 5 步：标定这个数字人的头部姿态。** `fit_pose_map.py` 需要准备 GauTalk++ 输入时用的 EMICA 跟踪器（见 `gautalkpp/docs/REFERENCE_zh.md` 第 2 节）在**同一段** 25 fps 训练视频上逐帧给出的头部姿态，存成一个 npz：

| 键 | 形状 | 含义 |
|---|---|---|
| `frame_ids` | `[n]`，整数 | 每个跟踪到的帧在 25 fps 视频里的序号（从 0 起，递增）；跟踪器丢掉的帧不在其中 |
| `R_t` | `[n, 3, 3]` | 跟踪器相机坐标系下的头部转动，PyTorch3D 的行向量约定（脚本把 `R_t[k].T` 当作通常的列向量转动矩阵） |
| `t_t` | `[n, 3]` | 同一相机坐标系下的头部平移 |
| `head_scale` | 0 维字符串 | 一个 JSON 对象；用到其中的 `interocular`（两眼间距，`tr` 除以的就是它） |

其余的键不读。丢掉的帧用前一个跟踪到的帧补上，不参与拟合。本仓库不包含在视频上运行 EMICA 并写出这个文件的程序。

```bash
python "$GT/renderer/drive/fit_pose_map.py" --tg_data "$TG/data/<avatar>" --emica <emica>/<video>.npz --out calib/<avatar>_pose_map.npz
```

它在训练帧上拟合从 GauTalk++ 转动到 TalkingGaussian 头部转动的线性映射，并在留出的末段核对（每轴相关 ≥ 0.8、运动最大的轴 ≥ 0.9、RMSE ≤ 2.5°、两个跟踪器之间无错帧；不满足时退出码 3）；记下头部平移的中位数，选出躯干基准帧（睁眼，头部转动和位置都最接近训练中位数），并记下六个 AU 输入的训练中位数。结果为 `<out>.npz` 和 `<out>.json`。

**第 6 步：生成参数流。** 用 `gautalkpp`（第 2 节；`gautalkpp/train.sh` 的 `generate` 与 `expr` 两步）为该说话人生成 `s11/gen/<A|B>/<P>/NEW_G30.npz` 与 `s11/expr/<A|B>/<P>/EXPR_NEW_G30_au.npy`。生成需要该说话人微调好的模型，并且只针对人物分组文件里列出的该说话人的测试片段。它的输入是 D80 下的逐人分片 `<P>.pkl`，由 `prepare` 一步从外部提供的各段录像的缓存建成：EMICA 跟踪（`npz/`）、OpenFace（`of/`）、镜头切换（`scdet/`）、音频（`wav/`）、25 fps 的 HuBERT 特征（`hub_full/`）、带时间戳的 ASR 词（`asr_snapped/`，词类标签的来源）和 `events/`（见 `gautalkpp/docs/REFERENCE_zh.md` 第 2 节的输入表）。本仓库没有从原始录像生成这些缓存的程序，所以发布的代码驱动不了这些测试片段以外的语音。

**第 7 步：渲染。**

```bash
python "$GT/renderer/drive/stream_to_tg.py" \
    --tg_root "$TG" --tg_data "$TG/data/<avatar>" --tg_model "$TG/output/<avatar>" \
    --pose_map calib/<avatar>_pose_map.npz --audio_extractor hubert \
    --motion <D80>/s11/gen/<A|B>/<P>/NEW_G30.npz --expr <D80>/s11/expr/<A|B>/<P>/EXPR_NEW_G30_au.npy \
    --wav <该片段所在的录像>.wav --wav_start <秒> --span 0 --start 0 --frames 250 \
    --out out/<P>_span0.mp4 --work work/<P>_span0
```

`--span` 选测试片段，`--path` 选生成的样本，`--start / --frames` 取片段的一部分；`--wav_start` 是片段第一帧在 `--wav` 里的时间。`generate` 在 `NEW_G30.npz` 旁边写出 `NEW_G30.json`，其中 `spans[<span>]` 给出该片段所在的录像 `unit` 和片段第一帧在这段录像里的帧号 `a`（25 fps）。以第 6 步缓存里这段录像的音频 `wav/<unit>.wav` 作 `--wav` 时，`--wav_start` 就是 `a / 25`（`--start` 由脚本自己加上）。所选的帧数不能超过数字人 `au.csv` 的行数（否则脚本停下）。脚本在 `--work` 下建沙箱（链接数字人的数据，另写 `transforms_val.json` 与 `au.csv`），按 `--audio_extractor` 算 TalkingGaussian 的音频特征（`hubert`：`tg_hubert.py`，缺省用处理器；`deepspeech`：用 `--tg_python` 跑上游的提取程序；`esperanto`：只接受算好的特征，`--audio_feat`），以 `TG_PRELOAD=0` 渲染，做颈部衔接，写出 mp4（H.264，CRF 18）和记录设置的 json。`--prepare_only` 在渲染之前停下（只用处理器），可用来检查输入。脚本在 `--work` 下只写自己的条目（以文件 `.stream_to_tg` 为标记；目录里已有同名、却不是它写的条目时拒绝使用），结束时除非给了 `--keep_work` 就把它们删掉；标定文件请放在别的目录。`--gpu`（缺省 0）为脚本本身和渲染器设置 `CUDA_VISIBLE_DEVICES`，所以颈部衔接的关键点检测也在同一块显卡上。`--gpu -1`（不用显卡）只能与 `--prepare_only` 一起用，因为渲染需要显卡。第一次使用时，`tg_hubert.py` 会从 Hugging Face 下载 HuBERT 模型（`--hubert_model` 是本地目录时除外），上游的 DeepSpeech 提取程序会把它的模型下载到 `~/.tensorflow/models`。

## 4. 选项与约定

### 4.1 单位与坐标系

| 量 | 含义 |
|---|---|
| `rot`（GauTalk++） | `R_rest^T R_t` 的旋转向量（转轴 × 转角），单位**度**。`R_t` 是跟踪器相机坐标系下的头部转动，`R_rest` 是该录像片段的平均转动；三个分量绕头部静息姿态自身的 x（左右）、y（上下）、z（前后）轴，大致是俯仰、偏航、侧倾 |
| `tr`（GauTalk++） | 跟踪器相机坐标（PyTorch3D 约定，即 EMICA 跟踪器的输出）下的头部平移，减去片段均值，再除以两眼间距（**无量纲**） |
| AU 输入 | OpenFace `_r` 强度（0–5）；AU45 由渲染器自己截到 [0, 2] |
| TalkingGaussian 相机 | `transforms_*.json` 里的 `transform_matrix`（4×4，由其人脸跟踪写出的相机到世界矩阵）。脚本使用等价的头部姿态 `R_head = M[:3,:3]^T`、`t_head = -R_head M[:3,3]` |
| 帧率 | 全部 25 fps |

`rot` 和 `tr` 都是相对片段的量；`stream_to_tg.py` 去掉参数流的均值，把这段放在数字人训练时的平均姿态上（转动：`r = (rot - 均值) @ L + r_mean`，`R_head = R0 · exp(r)`）。

### 4.2 颈部衔接（`--neck on|off`，缺省 on）

TalkingGaussian 把渲染出的头叠在一张取自某一训练帧的静止躯干图上。头转离那一帧的姿态时，下巴就对不上躯干图里的脖子（看得见接缝）。`--neck on` 时先渲染一遍，在渲染帧和躯干基准帧上检测 68 点关键点（face_alignment，不用人脸检测器：人脸框由关键点给出，迭代三次），然后逐帧对躯干图的脖子带做形变，让它的下颌线跟随渲染出的下颌（下颌点 4–12 的位移，5 帧中值，最多 15 像素；下颌线及其以上权重为 1，往下 70 像素线性降到 0；左右两端 20 像素渐变）。形变后的躯干图经 `torso_path` 传入，再渲染第二遍。参数：`--neck_median`、`--neck_clip`、`--neck_falloff`、`--neck_xfade`、`--fan_device`；`--save_pass1` 另把未修正的第一遍写成 `<out>_noneck.mp4`。第二遍需要补丁 0002，没有它形变后的躯干图会被悄悄忽略。形变只修小的残差，所以躯干基准帧按头部位置和转动都接近训练中位数来选（第 5 步），头部平移也应保持固定（4.4 节）。

### 4.3 音画偏移（`--av_offset K`，缺省 0）

数字人可能从训练录像里学到嘴部比声音固定提前。`K > 0` 时渲染器拿到的是早 K 帧的音频特征（输出第 j 帧用 `aud[j - K]`）；混入的音轨不移动，每一帧仍用自己的 AU 行。我们的数字人 K 为 1–3 帧；可在数字人原样回放的视频上用口型同步检测器（如 SyncNet 的偏移）测出。

### 4.4 头部平移（`--translation`）

- `median`（缺省）：头部停在数字人训练帧头部平移的中位数处，只有转动由参数流驱动。
- `base`：头部停在躯干基准帧的平移处（头的原点与躯干图严格对齐）。
- `generated`：参数流的 `tr`（和 `rot`）经由在高通后的训练信号上拟合的线性映射（`fit_pose_map.py`）换算。产生 `tr` 的跟踪器用跟随头部的裁切框，慢漂移看不到，这个映射只是近似；躯干静止，大的平移还会把接缝拉大到颈部衔接修不了的程度。

### 4.5 表情输入

`--expr` 给出每帧的六个 AU 输入。不给时六个量停在数字人的训练中位数（只有头动）。TalkingGaussian 按 `aud_id` 读每一帧的 AU 行；参数流用不到的 `au.csv` 行保持原样。

### 4.6 资源

在一块 RTX A6000 上，用现成的数字人渲 150 帧（6 秒，512×512）：一遍渲染含载入模型约 11–16 秒；颈部衔接另加关键点检测与形变（约 25 秒）和第二遍渲染，合计约 50 秒。显存峰值不到 1 GB。几秒语音的 HuBERT 特征在处理器上几秒即可算完；16 秒音频的 DeepSpeech 特征在处理器上约一分钟。

### 4.7 局限

- 躯干是一张静止的图，肩膀不动。
- 画质、口型和音画偏移取决于 TalkingGaussian 数字人本身。
- `tg_hubert.py` 用 librosa 解码音频，`stream_to_tg.py` 用 ffmpeg；两者得到的特征非常接近，但不逐位相同。

## 5. 许可

本仓库的代码按 [`LICENSE`](../../LICENSE) 发布（非商业的研究与教学用途）。TalkingGaussian 及其子模块（diff-gaussian-rasterization、simple-knn），以及其他一切第三方组件（FLAME、EMICA、OpenFace、HuBERT、WhisperX、face_alignment、EasyPortrait、BFM 等）和数据集都不属于本仓库，各自的许可与条款另行适用。`renderer/patches/` 中的补丁修改的是你从上游仓库取得的文件。
