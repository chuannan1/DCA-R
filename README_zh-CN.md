# DCA-R

[English](README.md) | [简体中文](README_zh-CN.md)

DCA-R 用于少样本动作识别，以共享的 TaskAdapter 编码器提取视频特征，结合漂移修正的帧级最优传输、帧差证据和时间响应证据进行匹配。编码器冻结 CLIP ViT-B/16 主体参数，训练原有 Adapter 和时间嵌入。时间响应由正常视图与受控视图比较得到；受控视图将指定层的时间注意力矩阵替换为单位矩阵。

本仓库提供主模型、实验配置、帧数据加载、训练和固定读出测试代码。数据集及模型权重需单独准备。

| 你的目标 | 使用入口 |
|---|---|
| 自行训练并测试 | [安装环境](#安装环境) → [准备数据](#数据集与预训练权重) → [选择配置](#实验配置) → [训练与测试](#训练与测试) |
| 测试下载的 DCA-R 权重 | [安装环境](#安装环境) → [准备测试数据](#数据集与预训练权重) → [直接测试](#测试下载的-dca-r-权重) |
| 查看结果或分享模型 | [输出与结果汇总](#输出与结果汇总) · [导出权重](#导出自己训练的模型) |

下列示例面向 Linux，要求**恰好三张 CUDA GPU**。训练 seed 与测试采样 seed 独立设置，默认均为 **42**。自行训练的流程为 `preflight → smoke → train → test`。当前验证范围见[验证状态](#验证状态)，第三方来源及许可证状态见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## 安装环境

克隆仓库，或通过 GitHub 的 **Code → Download ZIP** 下载后解压：

```bash
git clone https://github.com/chuannan1/DCA-R.git
cd DCA-R

conda create -n dcar python=3.10 -y
conda activate dcar
```

需要 Python 3.10 或更高版本，也可以使用已有的兼容环境。先按 [PyTorch 官方说明](https://pytorch.org/get-started/locally/)安装与服务器 CUDA 环境匹配的 `torch` 和 `torchvision`，再运行：

```bash
pip install -r requirements.txt
python tools/fetch_taskadapter.py
```

获取脚本下载固定版本的 TaskAdapter 运行依赖，并逐文件核对哈希。已有该版本源码时也可以离线导入：

```bash
python tools/fetch_taskadapter.py --source-dir /path/to/Task-Adapter
```

既有训练记录使用 Python 3.10.20、PyTorch 2.8.0+cu129、NumPy 2.2.6 和三张 RTX 3090。依赖文件中的最低版本用于描述当前实现的要求，不代表其他版本组合已经复现完整基准结果。较早的 PyTorch 安装包可能需要 NumPy 1.x，应使用兼容的版本组合。

## 数据集与预训练权重

按 [Task-Adapter](https://github.com/bedman367/Task-Adapter#data-preparation)、[FSL-Video](https://github.com/MCG-NJU/FSL-Video) 和 [TAM](https://github.com/liu-zhy/temporal-adaptive-module) 中对应基准的说明准备少样本划分。

输入为提取后的 RGB 帧及原始 train/val/test 视频划分。Task-Adapter 提供抽帧脚本；使用时选择 JPG 输出，与默认文件名 `img_{:05d}.jpg` 一致。数据下载、视频抽帧和初始划分文件生成需按上游说明完成，本仓库未自动执行这些步骤。

| 数据集 | 训练类别数 | 验证类别数 | 测试类别数 |
|---|---:|---:|---:|
| SSv2-CMN | 64 | 12 | 24 |
| SSv2-OTAM | 64 | 12 | 24 |
| UCF101 | 70 | 10 | 21 |
| Kinetics-100 | 64 | 12 | 24 |
| HMDB51 | 31 | 10 | 10 |

使用对应基准的类别和视频划分。自行训练需准备三个 split；测试下载的权重时，只需 `test.txt`、其中的视频帧目录以及完整类别映射。

```text
dataset_root/
  frames/
    class_name/video_001/img_00001.jpg
    class_name/video_001/img_00002.jpg
    ...
  annotations/
    train.txt
    val.txt
    test.txt
```

标注文件中，每行对应一个视频，包含帧目录、帧数、全局类别编号三个字段，后两个字段从右侧解析：

```text
frames/class_name/video_001 120 0
```

帧目录相对于 `--data-root` 解析，支持路径中包含空格。帧编号从 1 开始，示例中的 `120` 表示编号 1 至 120 的帧均存在。短视频沿用 TaskAdapter 的重复索引采样规则。帧文件名模板可在配置 JSON 中设置。标注行顺序会影响任务重放，因此需保持一致。

保留提取后的帧，加载器会在运行时从每个视频中选取 8 帧。每类至少需要 `shot + 1` 个视频：1-shot 至少 2 个，5-shot 至少 6 个。

若已有标注包含另一台机器的绝对路径，转换到一个**新目录**：

```bash
python tools/convert_annotations.py \
  --input-dir /path/to/old_annotations \
  --output-dir /path/to/dataset_root/annotations \
  --source-root /original/dataset_root
```

转换工具只调整根路径前缀，保留原 split、视频顺序、帧数和类别编号，不重新划分数据。

类别编号必须与 [configs/class_texts](configs/class_texts) 中的映射一致。Something-Something 的 CMN 与 OTAM 使用各自的映射。提供的 OTAM 映射对应既有主实验的类别编号和动作名称；`train8` 等文件夹名不能直接作为动作描述。

若标注使用另一套有效编号顺序，可通过 `--class-texts` 提供对应 JSON。每个类别条目包含 `label`、`name`、`split`。编号按**整个数据集**从零连续排列，不能在三个 split 内分别从零重新编号。程序对数字编号的检查不能代替动作名称与视频语义的人工核对。

下载官方 [OpenAI CLIP](https://github.com/openai/CLIP) **ViT-B/16** 预训练权重，通过 `--clip-path` 指定本地文件。默认路径为 `~/.cache/clip/ViT-B-16.pt`。视觉分支和冻结文本分支使用同一份文件。

## 测试下载的 DCA-R 权重

完成环境安装并获取 TaskAdapter 依赖后，从[权重索引](WEIGHTS.md)下载对应数据集与 shot 的推理文件。准备**测试集**帧及 `annotations/test.txt` 即可，不需要训练/验证帧、训练目录、优化器状态，也不需要先运行 smoke 或训练。保留原全局类别编号，使用权重配套的类别映射。

下载 SSv2-CMN 1-shot 权重后的命令示例：

```bash
python run.py \
  --config configs/1shot/ssv2_cmn_e20_n1000_l6.json \
  --phase test \
  --checkpoint /path/to/downloaded/dcar_ssv2_cmn_1shot.pt \
  --data-root /path/to/ssv2_cmn \
  --clip-path /path/to/ViT-B-16.pt \
  --devices 0,1,2 \
  --test-seed 42
```

仍需 CLIP 文件来构建视觉/文本模型并核对冻结的类别嵌入，以及三张 GPU。将 `--phase test` 改为 `--phase preflight`，可在评测前检查测试数据、权重和模型兼容性。追加 `--checkpoint-sha256 <published-sha256>`，可按发布元数据核验下载文件的哈希。

数据集、shot、Adapter 层数、训练预算、类别映射和固定读出必须与权重一致。同一数据集的 5-shot standard/checkpoint 配置采用相同推理定义，因此任一配置都能测试其导出的权重；训练恢复仍需原配置。

使用下载权重时不要传入 `--seed`，真实训练 seed 会从权重中读取。`--test-seed` 独立控制测试采样，默认 **42**。历史权重保留历史训练 seed，导出不会重新训练模型，也不会将其标记为 seed42 实验。测试只使用固定读出，其他读出或任务序列的历史分数不能作为此命令的预期准确率。

测试 seed 为 42 时，结果保存到：

`outputs/<config-name>/pretrained-<checkpoint-hash-prefix>/test/seed42-attempt0/`

重复测试会创建新的 attempt。发布者的导出命令和元数据说明见 [WEIGHTS.md](WEIGHTS.md)。

## 训练与测试

以下以 SSv2-CMN 1-shot 为例，其他实验修改配置、数据路径和 seed 即可。命令采用 Bash 语法；PowerShell 中可将相同的 Python 参数写成一行执行。每个阶段成功后再执行下一条命令。

```bash
CONFIG=configs/1shot/ssv2_cmn_e20_n1000_l6.json
DATA=/path/to/ssv2_cmn
CLIP=/path/to/ViT-B-16.pt
GPUS=0,1,2
TRAIN_SEED=42

# 只解析设置，不读取数据、GPU 或权重。
python run.py --config "$CONFIG" --phase train --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS" --seed "$TRAIN_SEED" --dry-run

# 检查上游版本、首尾帧、类别映射和 GPU 数量。
python run.py --config "$CONFIG" --phase preflight --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS" --seed "$TRAIN_SEED"

# 一个 smoke epoch：20 个训练任务、20 个验证任务。
python run.py --config "$CONFIG" --phase smoke --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS" --seed "$TRAIN_SEED"

# 正式训练：按验证准确率选 best，同分保留较早轮次。
python run.py --config "$CONFIG" --phase train --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS" --seed "$TRAIN_SEED"

# 测试 best 权重，沿用训练时固定读出。
python run.py --config "$CONFIG" --phase test --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS" --seed "$TRAIN_SEED" --test-seed 42
```

smoke 检查前向、反向和梯度，使用独立的 `smoke-seed42/` 输出目录，不进行 test 任务评测。正式训练从 CLIP 和新 Adapter 重新初始化，不加载 smoke 权重。test 自动读取完整训练结束后选定的 `best.pt`。

`--annotations-root` 可覆盖默认的 `<data-root>/annotations`；`--output-dir` 可更改输出根目录。所有预设的训练和测试 seed 默认均为 **42**。需要多个训练 seed 时，分别执行各自的训练和测试；seed 可为 0 至 2**32-1 的任意整数。

默认预检每个视频的首尾帧。追加 `--check-frames` 可检查全部编号帧，大数据集或网络存储上的检查可能较慢。

| 参数 | 含义 | 默认值 |
|---|---|---|
| `--seed` | 模型初始化及训练采样 seed | 42 |
| `--test-seed` | 最终测试任务采样 seed | 42，与训练 seed 独立 |
| `--devices` | 三个物理 CUDA 卡号 | `0,1,2` |
| `--workers` | 外层 episodic DataLoader 的 worker 数 | 8 |

例如，`--seed 42 --test-seed 123` 选择 seed42 模型，使用 seed123 进行测试采样。仅传入 `--seed 99` 时，测试采样 seed 仍为42。自行训练后的本地测试需与训练使用相同的 `--seed`，以定位正确的模型目录。改变 seed、worker 数、数据顺序或运行环境会形成不同实验设置，不保证与历史任务或准确率逐项相同。

`--devices` 必须提供**三个不同卡号**，默认 `0,1,2`，也可指定 `2,4,6` 等可用卡号。Task attention 依赖各 GPU 的视频分组：1-shot 的支持/查询分组均为 `2/2/1`；5-shot 为支持 `9/9/7`、查询 `2/2/1`。`--devices 2,4,6` 将物理卡映射为逻辑卡 `0,1,2`，保持分组方式。当前未将单卡作为等价复现选项。

训练中断后，保持原参数并追加 `--resume`：

```bash
python run.py --config "$CONFIG" --phase train --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS" --seed "$TRAIN_SEED" --resume
```

程序从最后完整保存的 epoch 恢复优化器和随机状态。数据整体迁移根目录时，若相对路径、标注顺序、类别编号和帧数保持一致，可以继续使用原记录。数据指纹不包含图像内容哈希，因此迁移时仍需保留原始帧文件。

运行记录绑定配置、源码、CLIP 文件哈希和数据元信息。当前配置格式为 `dcar-public-v2`。历史内部训练权重采用另一种格式，需通过 [tools/export_checkpoint.py](tools/export_checkpoint.py) 导出后用于独立测试；训练恢复仍遵循原格式核验。

## 实验配置

所有配置使用 5-way、每类1个 query、8帧、224×224 输入；优化器为 SGD，固定学习率0.001，momentum和weight decay均为0。每个 episode 更新一次参数，每轮进行1000个验证任务。仅训练 Adapter 和时间嵌入，CLIP其余参数冻结。

按验证准确率选择最佳权重，同分保留较早轮次。测试使用10000个任务，共50000个查询。目录区分shot数，文件名标明训练预算和Adapter层数。HMDB51两种shot均为20轮、每轮200个训练任务、最后2层Adapter。通过 `--config` 选择需要的配置。

| 数据集 | 1-shot：轮数 × 每轮训练任务 / Adapter层数 | 5-shot：轮数 × 每轮训练任务 / Adapter层数 |
|---|---|---|
| SSv2-CMN | 20 x 1000 / 6 | 20 x 1000 / 6 |
| UCF101 | 10 x 200 / 2 | 10 x 200 / 2 |
| Kinetics-100 | 10 x 200 / 2 | 10 x 200 / 2 |
| SSv2-OTAM | 50 x 1000 / 6 | 50 x 1000 / 6 |
| HMDB51 | 20 x 200 / 2 | 20 x 200 / 2 |

提供15份实验配置：

| 数据集 | 1-shot | 5-shot 普通版 | 5-shot 激活重算版 |
|---|---|---|---|
| SSv2-CMN | [配置](configs/1shot/ssv2_cmn_e20_n1000_l6.json) | [配置](configs/5shot/ssv2_cmn_e20_n1000_l6_standard.json) | [配置](configs/5shot/ssv2_cmn_e20_n1000_l6_checkpoint.json) |
| SSv2-OTAM | [配置](configs/1shot/ssv2_otam_e50_n1000_l6.json) | [配置](configs/5shot/ssv2_otam_e50_n1000_l6_standard.json) | [配置](configs/5shot/ssv2_otam_e50_n1000_l6_checkpoint.json) |
| UCF101 | [配置](configs/1shot/ucf101_e10_n200_l2.json) | [配置](configs/5shot/ucf101_e10_n200_l2_standard.json) | [配置](configs/5shot/ucf101_e10_n200_l2_checkpoint.json) |
| Kinetics-100 | [配置](configs/1shot/kinetics100_e10_n200_l2.json) | [配置](configs/5shot/kinetics100_e10_n200_l2_standard.json) | [配置](configs/5shot/kinetics100_e10_n200_l2_checkpoint.json) |
| HMDB51 | [配置](configs/1shot/hmdb51_e20_n200_l2.json) | [配置](configs/5shot/hmdb51_e20_n200_l2_standard.json) | [配置](configs/5shot/hmdb51_e20_n200_l2_checkpoint.json) |

每个数据集的5-shot提供两种执行模式，训练预算、Adapter深度、输入形状、固定读出及每episode一次参数更新均相同：

| 配置后缀 | 执行方式 | 显存与计算 |
|---|---|---|
| `_standard.json` | 普通前向与反向，保留中间激活 | 显存需求较高 |
| `_checkpoint.json` | 全12层Transformer block进行activation checkpoint | 反向时重算激活，降低激活显存占用，增加计算量 |

24GB RTX 3090建议从checkpoint版开始，并在自己的环境中运行smoke。当前独立入口的真实GPU显存峰值尚未测量。两种模式均保留支持 `9/9/7`、查询 `2/2/1` 分组。激活重算不跨episode累积梯度，也不改变参数更新次数；两种模式在评测时都使用普通前向。

例如，在用户指定的三张GPU上运行HMDB51 5-shot：

```bash
DATA=/path/to/hmdb51
CLIP=/path/to/ViT-B-16.pt
GPUS=2,4,6

# 为本次运行选择一种配置。
CONFIG=configs/5shot/hmdb51_e20_n200_l2_checkpoint.json
# 显存充足时，可改用普通版：
# CONFIG=configs/5shot/hmdb51_e20_n200_l2_standard.json

python run.py --config "$CONFIG" --phase preflight --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS"
python run.py --config "$CONFIG" --phase smoke --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS"
python run.py --config "$CONFIG" --phase train --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS"
python run.py --config "$CONFIG" --phase test --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS"
```

两种配置写入不同输出目录。训练恢复和本地测试沿用原训练配置。[configs/5shot](configs/5shot) 包含五个数据集的两种版本，[configs/1shot](configs/1shot) 包含各数据集一份普通训练配置；训练和测试seed默认均为42。

每个5-shot视图中，支持特征 `[25,8,512]` 转为 `[class=5,shot=5,frame=8,feature_dim=512]`，先沿shot求均值，再归一化。共享传输计划保持 `[query=5,class=5,8,8]`。

JSON配置包含固定联合读出系数和能量正则项。训练、验证、测试使用相同的beta、scale和energy-ridge。验证与测试使用评测预处理，test只评测选定模型的预测。

## 输出与结果汇总

每个训练seed的输出位于 `outputs/<config-name>/seed<seed>/`：

```text
outputs/ssv2_cmn_e20_n1000_l6_1shot/seed42/
├── run.json
├── last.pt
├── best.pt
├── train-complete.json
└── test/
    └── seed42-attempt0/
        ├── protocol.json
        ├── predictions.jsonl
        └── results.json
```

`last.pt` 保存最后完成的epoch，用于恢复；`best.pt` 保存验证集选定的模型；`train-complete.json` 记录训练完成状态并绑定所选权重。与 `run.json` 一并保留，用于本地恢复和测试。

`results.json` 仅在 `results.fixed` 中输出固定读出结果，包括准确率、答对query数、episode数及episode置信区间。程序在创建测试loader前写入测试协议，每份结果绑定权重、配置、源码、测试seed和任务数。重复测试分别保存，从 `attempt0` 开始。

汇总不同训练seed时，每个独立模型选择一份结果文件。例如，分别完成seed42、43、44的训练与测试后：

```bash
python tools/summarize_results.py /path/to/seed42/results.json /path/to/seed43/results.json /path/to/seed44/results.json
```

汇总输出**不同训练seed之间的均值与样本标准差**，与单个seed的episode置信区间是两种统计量。

## 导出自己训练的模型

分享本代码训练的模型时，导出选定的best权重：

```bash
python tools/export_checkpoint.py \
  --config configs/1shot/ssv2_cmn_e20_n1000_l6.json \
  --checkpoint outputs/ssv2_cmn_e20_n1000_l6_1shot/seed42/best.pt \
  --output checkpoints/dcar_ssv2_cmn_1shot_seed42.pt
```

导出生成 `.pt` 推理文件与 `.pt.json` 元数据，保留真实训练seed、best轮次、配置和权重哈希。工具读取 `best.pt` 同目录的 `train-complete.json`，输出不携带optimizer/RNG状态。其他使用者可按[直接测试流程](#测试下载的-dca-r-权重)运行。历史权重转换和发布说明见 [WEIGHTS.md](WEIGHTS.md)。

## 代码结构

| 文件或目录 | 用途 |
|---|---|
| `run.py`、`dcar/` | 可配置入口、数据路径、训练与评测 |
| `tools/export_checkpoint.py`、`dcar/checkpoint.py` | 导出与严格加载独立推理权重 |
| `pesm/models/temporal_joint_trainable.py` | 可导OT及B/FD/R联合读出 |
| `pesm_ta/temporal_joint_model.py` | 1-shot正常/受控双视图 |
| `pesm_ta/temporal_joint_5shot_model.py` | 5-shot支持聚合与干预 |
| `pesm_ta/temporal_joint_lowmem_model.py` | 激活重算 |
| `configs/`、`tools/`、`tests/` | 配置、数据/结果工具与CPU检查 |

## 验证状态

运行仓库附带的CPU测试：

```bash
python -m unittest discover -s tests -v
```

当前16项CPU测试已在本地通过。覆盖全部15份配置、两种5-shot模式、HMDB51统一预算、三个自选GPU卡号、默认及自定义seed、可迁移路径、类别映射、worker采样、四路特征梯度、5-shot支持聚合、epoch边界恢复，以及缩微编码器的训练后直接测试。也检查预测重放，并拒绝与训练完成记录不匹配的权重。

权重相关检查覆盖当前公开格式与历史格式的导出、仅test split的独立评测、真实训练seed保留、DataParallel前缀转换、迁移后预测重放，以及错误配置、类别映射、CLIP文件、读出参数和不完整模型状态的拒绝。

另一项CPU对照使用缩微的真实TaskAdapter视觉块和确定性文本替身，比较最后2/6层Adapter的普通版与重算版。两步SGD、梯度、模型状态和评测输出共978个张量完全一致。block调用次数确认重算发生在训练阶段，评测使用普通前向。

本地检查使用PyTorch 2.2.0+cpu、torchvision 0.17.0+cpu和NumPy 1.26.4，数据和模型为缩微测试实例。当前入口的完整训练与基准准确率仍需在真实数据和预训练权重上进行GPU验证。训练权重发布后会在 [WEIGHTS.md](WEIGHTS.md) 中提供下载链接；本页不声明新的基准准确率。

## 致谢与许可证

本实现基于 [Task-Adapter](https://github.com/bedman367/Task-Adapter) 和 [OpenAI CLIP](https://github.com/openai/CLIP)。来源、Task-Adapter引用条目及许可证状态见 [THIRD_PARTY.md](THIRD_PARTY.md)。

当前发布候选尚未配置项目许可证；公开分发前仍需确认上游及衍生代码的授权。
