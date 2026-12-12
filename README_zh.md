# GauTalk++

[English](README.md) | **中文**

GauTalk++ 由语音生成头部运动与上半脸表情参数，再用 [TalkingGaussian](https://github.com/Fictionarry/TalkingGaussian) 渲染成视频。

头部运动有六个自由度（三轴转动、三轴平移）。表情用面部动作单元（AU）强度表示，即 OpenFace 逐帧测出的面部肌肉动作强度。

- `gautalkpp/`：训练模型、生成参数流。见 [gautalkpp/README_zh.md](gautalkpp/README_zh.md)。
- `renderer/`：TalkingGaussian 的补丁与渲染参数流的脚本。见 [renderer/docs/REFERENCE_zh.md](renderer/docs/REFERENCE_zh.md)。

仓库不含任何数字人、标定文件、说话人数据或视频。

## 安装

测试环境：Linux，Python 3.11，PyTorch 2.11（CUDA 12.8），gcc 9。

```bash
git clone https://github.com/kazehana99k/GauTalk-.git GauTalkPP
GT=$(pwd)/GauTalkPP
```

GauTalk++ 的环境：

```bash
conda create -n gautalk python=3.11
conda activate gautalk
pip install torch                              # 按本机 CUDA 版本安装
pip install -r $GT/gautalkpp/requirements.txt
```

取得测试用提交的 TalkingGaussian，并打上补丁：

```bash
git clone --recursive https://github.com/Fictionarry/TalkingGaussian.git
TG=$(pwd)/TalkingGaussian
git -C $TG checkout 9bd34f732e30cd94c0a9a087a125d2dda228e258
git -C $TG submodule update --init --recursive
bash $GT/renderer/apply_overlay.sh --tg_root $TG     # --check：只试不改
```

按 TalkingGaussian 的 README 装好它的依赖（我们测试过的版本见 [renderer/docs/REFERENCE_zh.md](renderer/docs/REFERENCE_zh.md)），再在打过补丁的目录里编译 CUDA 扩展：

```bash
cd $TG
pip install --no-build-isolation ./submodules/diff-gaussian-rasterization ./submodules/simple-knn ./gridencoder
pip install -r $GT/renderer/requirements.txt          # PATH 里要有 ffmpeg
```

上游固定版本的 `environment.yml`（Python 3.7、PyTorch 1.12）没有和补丁一起测试过。TensorFlow 只在算 DeepSpeech 特征时需要；`renderer/drive/tg_hubert.py` 会设 `USE_TF=0`，不加载它。

## 准备

以下工具与数据请自行下载，并遵守各自的许可：

- [EMICA](https://github.com/radekd91/inferno) 及 [FLAME 2020](https://flame.is.tue.mpg.de/) 模型：逐帧头部姿态。
- [OpenFace 2.x](https://github.com/TadasBaltrusaitis/OpenFace) 的 `FeatureExtraction`：AU 强度。
- [HuBERT](https://huggingface.co/facebook/hubert-large-ls960-ft)：25 fps 的语音特征。
- [WhisperX](https://github.com/m-bain/whisperX)：逐词时间戳。
- [HDTF](https://github.com/MRzzm/HDTF)：多人预训练与逐人微调。
- 一段单人长录像：参照说话人，模型从中检索运动片段。
- [BEAT](https://github.com/PantoMatrix/PantoMatrix)（可选）：肯定词处的额外训练窗口。
- TalkingGaussian 预处理用的模型（人脸解析、BFM 2009、EasyPortrait）：见 TalkingGaussian README 的 Preparation 一节。

本仓库不含从原始视频生成输入缓存（HuBERT 特征、逐词时间戳、EMICA 姿态、OpenFace AU）的程序。全部输入文件及其缺省位置见 [gautalkpp/docs/REFERENCE_zh.md](gautalkpp/docs/REFERENCE_zh.md)。

## 使用

### 训练数字人

在 `$TG` 里按 TalkingGaussian 的预处理来做。25 fps 的训练视频放在 `data/<ID>/<ID>.mp4`。

```bash
cd $TG
python data_utils/process.py data/<ID>/<ID>.mp4
# 对同一段视频跑 OpenFace FeatureExtraction，csv 改名为 data/<ID>/au.csv
export PYTHONPATH=./data_utils/easyportrait
python ./data_utils/easyportrait/create_teeth_mask.py ./data/<ID>
python data_utils/hubert.py --wav data/<ID>/aud.wav   # 写出 data/<ID>/aud_hu.npy
```

音频特征用 HuBERT：把 `scripts/train_xx.sh` 里的 `audio_extractor='deepspeech'` 改成 `audio_extractor='hubert'`，然后训练：

```bash
bash scripts/train_xx.sh data/<ID> output/<ID> <GPU_ID>
```

### 训练 GauTalk++

按步运行 `gautalkpp/train.sh`。`DATA_ROOT` 放输入缓存，`RUNTIME_ROOT` 接收输出，`WORK_ROOT` 放特征缓存与第三方资源。

```bash
cd $GT/gautalkpp
export DATA_ROOT=<data> RUNTIME_ROOT=<outputs> WORK_ROOT=<work>
bash train.sh --step prepare TG_ROOT=$TG R91_ROOT=<r91> R90_ROOT=<r90>
bash train.sh --step pretrain EXCLUDE_G1=P1,P2 EXCLUDE_G2=P3,P4 EXCLUDE_G3=P5,P6
bash train.sh --step finetune PERSONS=P1,P3 PERSON_GROUP=P1=G1,P3=G2
```

`prepare` 从 `R91_ROOT` 只读一个检查点（`M2_PRIOR/ckpt/deltaseg_main.pt`）；`R90_ROOT` 只用来拼模块路径。`EXCLUDE_<G>` 是预训练组 `G` 留出的测试说话人，`PERSON_GROUP` 指定每个说话人从哪一组微调。`bash train.sh --help` 列出全部变量，`--dry_run` 只打印命令不运行。

### 生成头部运动与表情

```bash
bash train.sh --step generate PERSONS=P1,P3
bash train.sh --step expr PERSONS=P1,P3
```

生成针对分组文件里每个说话人的测试片段。渲染要用的输出是：

- 头部运动：`$RUNTIME_ROOT/r80_noqwen/s11/gen/A/<P>/NEW_G30.npz`
- 表情：`$RUNTIME_ROOT/r80_noqwen/s11/expr/A/<P>/EXPR_NEW_G30_au.npy`（AU01、AU04、AU05、AU06、AU07、AU45）

### 标定姿态

把 GauTalk++ 的头部姿态换算到数字人的相机上。需要数字人训练视频的 EMICA 姿态，存成一个 npz（格式见 [renderer/docs/REFERENCE_zh.md](renderer/docs/REFERENCE_zh.md)）。

```bash
python $GT/renderer/drive/fit_pose_map.py --tg_data $TG/data/<ID> --emica <emica>/<ID>.npz --out calib/<ID>_pose_map.npz
```

### 渲染

```bash
python $GT/renderer/drive/stream_to_tg.py \
    --tg_root $TG --tg_data $TG/data/<ID> --tg_model $TG/output/<ID> \
    --pose_map calib/<ID>_pose_map.npz \
    --motion $RUNTIME_ROOT/r80_noqwen/s11/gen/A/<P>/NEW_G30.npz \
    --expr $RUNTIME_ROOT/r80_noqwen/s11/expr/A/<P>/EXPR_NEW_G30_au.npy \
    --wav <录像>.wav --wav_start <秒> --span 0 \
    --out out/<P>_span0.mp4
```

`--wav_start` 是片段第一帧在 `--wav` 里的时间，等于 `a / 25`，`a` 取自 `NEW_G30.json` 的 `spans[<span>]`。颈部衔接（`--neck on`，缺省）让静止躯干图上的脖子跟着渲染出的下颌走。`--translation median`（缺省）让头停在数字人的中位位置；`generated` 用生成的平移。

### 读数（可选）

```bash
bash train.sh --step read PERSONS=P1,P3
```

比较生成流与真人数据，json 写到 `$RUNTIME_ROOT/r80_noqwen/s11/read/`。各字段的含义见 [gautalkpp/docs/REFERENCE_zh.md](gautalkpp/docs/REFERENCE_zh.md)。

## 重要说明

- 本代码只供非商业的研究与教学使用，见 [LICENSE](LICENSE)。
- TalkingGaussian 及其子模块、第三方工具与数据集都不属于本仓库，各自的许可另行适用。
- 不要用本代码制作误导他人的真人视频。

## 致谢

渲染用 [TalkingGaussian](https://github.com/Fictionarry/TalkingGaussian)，它基于 [gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)。头部姿态来自 [EMICA](https://github.com/radekd91/inferno) 与 [FLAME](https://flame.is.tue.mpg.de/)，AU 来自 [OpenFace](https://github.com/TadasBaltrusaitis/OpenFace)，语音特征来自 [HuBERT](https://github.com/facebookresearch/fairseq/tree/main/examples/hubert)，逐词时间戳来自 [WhisperX](https://github.com/m-bain/whisperX)，牙齿遮罩来自 [EasyPortrait](https://github.com/hukenovs/easyportrait)，颈部关键点来自 [face_alignment](https://github.com/1adrianb/face-alignment)。训练数据来自 [HDTF](https://github.com/MRzzm/HDTF) 与 [BEAT](https://github.com/PantoMatrix/PantoMatrix)。感谢这些项目！
