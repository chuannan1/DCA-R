# DCA-R

[English](README.md) | [简体中文](README_zh-CN.md)

Few-shot action recognition with a shared TaskAdapter encoder, drift-corrected
frame transport, frame-difference evidence and temporal-response evidence.
The encoder uses frozen CLIP ViT-B/16 weights and trains the original adapters
and temporal embedding. The temporal response compares a normal view with a
view whose selected temporal attention matrices are replaced by identity.

This repository provides the main model, experiment configurations, frame-data
loader, training and fixed-readout evaluation. Datasets and model weights are
obtained separately.

| Your task | Start here |
|---|---|
| Train and evaluate a model | [Installation](#installation) → [Data preparation](#data-and-pretrained-weights) → [Select a configuration](#experiment-presets) → [Train and test](#run-the-main-method) |
| Evaluate downloaded DCA-R weights | [Installation](#installation) → [Test data preparation](#data-and-pretrained-weights) → [Direct evaluation](#test-downloaded-dca-r-weights) |
| Read results or share your model | [Outputs](#outputs-and-reporting) · [Export weights](#export-your-trained-model) |

The examples target Linux with **exactly three CUDA GPUs**. Training and test
sampling independently default to seed **42**. The training workflow is
`preflight → smoke → train → test`. See [validation status](#validation-status)
and [third-party attribution and license status](THIRD_PARTY.md).

## Installation

Clone the repository, or use GitHub's **Code → Download ZIP** and extract it:

```bash
git clone https://github.com/chuannan1/DCA-R.git
cd DCA-R

conda create -n dcar python=3.10 -y
conda activate dcar
```

Python 3.10 or newer is required; an existing compatible environment is also
suitable. Install matching CUDA builds of `torch` and `torchvision` using the
[PyTorch instructions](https://pytorch.org/get-started/locally/), then run:

```bash
pip install -r requirements.txt
python tools/fetch_taskadapter.py
```

The fetch script pins the upstream revision and verifies each file. An existing
checkout of that revision can also be used offline:

```bash
python tools/fetch_taskadapter.py --source-dir /path/to/Task-Adapter
```

The recorded training environment used Python 3.10.20, PyTorch 2.8.0+cu129,
NumPy 2.2.6 and three RTX 3090 GPUs. The lower dependency bounds above describe
the portable implementation; other library combinations have not reproduced
the full benchmark results. In particular, older PyTorch wheels may require
NumPy 1.x; use a compatible environment rather than mixing binary builds.

## Data and pretrained weights

Use the few-shot benchmark splits referenced by
[Task-Adapter](https://github.com/bedman367/Task-Adapter#data-preparation),
[FSL-Video](https://github.com/MCG-NJU/FSL-Video) and
[TAM](https://github.com/liu-zhy/temporal-adaptive-module).
The input consists of extracted RGB frames and the original train/val/test
video splits. Task-Adapter provides frame extraction scripts; when using them,
choose JPG output to match the default `img_{:05d}.jpg` template.
Dataset download, extraction and initial split generation are performed using
those upstream instructions; this repository does not automate those steps.

| Dataset | Train classes | Validation classes | Test classes |
|---|---:|---:|---:|
| SSv2-CMN | 64 | 12 | 24 |
| SSv2-OTAM | 64 | 12 | 24 |
| UCF101 | 70 | 10 | 21 |
| Kinetics-100 | 64 | 12 | 24 |
| HMDB51 | 31 | 10 | 10 |

Use the benchmark's class and video splits. Prepare all three splits for the
training workflow. Downloaded-weight evaluation requires only `test.txt` and
its frame directories, together with the full class mapping.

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

Each annotation line has three fields, with the last two parsed from the right:

```text
frames/class_name/video_001 120 0
```

Frame-directory paths are resolved relative to `--data-root`. Paths containing
spaces are supported. Frame indices start at 1; `120` means frames 1 through 120
exist. Short videos follow TaskAdapter's original repeated-index sampling rule.
The frame template is configurable in the JSON preset. Annotation order is
preserved because it affects deterministic episode replay.
Keep the extracted frames; the loader selects 8 frames from each video at run
time. Each class needs at least `shot + 1` videos: 2 for 1-shot or 6 for 5-shot.

If existing annotation files contain absolute paths from another machine,
convert them into a **new** directory:

```bash
python tools/convert_annotations.py \
  --input-dir /path/to/old_annotations \
  --output-dir /path/to/dataset_root/annotations \
  --source-root /original/dataset_root
```

The converter changes only the root prefix. It preserves split membership,
row order, frame counts and labels; it does not invent a new split.

Class IDs must match [configs/class_texts](configs/class_texts). The CMN and
OTAM variants of Something-Something use separate mappings. The supplied OTAM
mapping follows the label-to-action mapping of the recorded main experiments;
folder names such as `train8` are not action descriptions. If your annotation
labels use another valid ordering, supply a matching JSON through
`--class-texts`. Every entry must include `label`, `name` and `split`; labels
are contiguous and start at zero **across the complete dataset**, not separately
within each split. Numeric label validation cannot establish
that a human-assigned action name describes the correct videos.

Download the official [OpenAI CLIP](https://github.com/openai/CLIP) ViT-B/16 pretrained model and pass its local
path with `--clip-path`. The default is `~/.cache/clip/ViT-B-16.pt`. Both the
visual and text branches load that same file.

## Test downloaded DCA-R weights

Install the dependencies and pinned TaskAdapter code above, then download the
trained inference file for your dataset and shot setting from the
[weights index](WEIGHTS.md). Prepare the **test** frames and `annotations/test.txt`;
this path does not need training/validation frames, a training run directory,
optimizer state, or a prior smoke/training run. Keep the original global class
IDs and use the class mapping supplied with the weights.

Example for SSv2-CMN 1-shot, after downloading its inference file:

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

The pretrained CLIP file is still needed to construct the visual/text model and
verify the frozen class embeddings. Exactly three GPUs are required. Replace
`--phase test` with `--phase preflight` to check test data, weights and model
compatibility before evaluation. Add `--checkpoint-sha256 <published-sha256>`
to verify the download against its published metadata.

The dataset, shot, Adapter depth, training budget, class mapping and fixed
readout must match the weights. Standard/checkpoint 5-shot presets for the same
dataset share an inference definition, so either can evaluate its exported
weights. Training resume still requires the original preset.

Do not pass `--seed` for downloaded weights: their true training seed is read
from the file. `--test-seed` independently controls episode sampling and defaults
to **42**. Historical weights keep their historical seed; exporting does not
retrain them or turn them into a seed-42 experiment. Evaluation uses the fixed
readout only. Results from a different readout or task sequence are not the
expected accuracy of this command.

Results are written to
`outputs/<config-name>/pretrained-<checkpoint-hash-prefix>/test/seed42-attempt0/`
when using test seed 42.
Each repeated test creates a separate attempt. See [WEIGHTS.md](WEIGHTS.md) for
the publisher's export commands and metadata requirements.

## Run the main method

The examples use SSv2-CMN 1-shot. Change the configuration, paths and seed for
another experiment. These commands are Bash examples; the Python arguments are
the same in PowerShell when entered on one line.
Run each phase after the preceding command succeeds.

```bash
CONFIG=configs/1shot/ssv2_cmn_e20_n1000_l6.json
DATA=/path/to/ssv2_cmn
CLIP=/path/to/ViT-B-16.pt
GPUS=0,1,2
TRAIN_SEED=42

# Resolve paths and settings without accessing data, GPUs or weights.
python run.py --config "$CONFIG" --phase train --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS" --seed "$TRAIN_SEED" --dry-run

# Check the pinned backbone, frame endpoints, label mapping and GPU count.
python run.py --config "$CONFIG" --phase preflight --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS" --seed "$TRAIN_SEED"

# One smoke epoch: 20 training episodes and 20 validation episodes.
python run.py --config "$CONFIG" --phase smoke --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS" --seed "$TRAIN_SEED"

# Full training: select each seed's best validation checkpoint, earliest tie.
python run.py --config "$CONFIG" --phase train --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS" --seed "$TRAIN_SEED"

# Evaluate best weights with the same fixed readout used during training.
python run.py --config "$CONFIG" --phase test --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS" --seed "$TRAIN_SEED" --test-seed 42
```

Smoke checks forward/backward execution and gradients. It writes a separate
`smoke-seed42/` directory and does not evaluate test episodes. Full training
initializes a fresh model from CLIP and new adapters, without loading smoke
weights. Test automatically loads the completed training run's `best.pt`.

`--annotations-root` overrides the default `<data-root>/annotations` directory.
`--output-dir` selects the generated-run root. All presets default to seed
**42** for both training and test. Repeat training and test for each additional
training seed; any integer seed from 0 to 2**32-1 is accepted.
Add `--check-frames` to preflight to check every numbered frame instead of just
the first and last frame of each video. This can take considerable time for
large datasets or network storage.

| Argument | Meaning | Default |
|---|---|---|
| `--seed` | Model initialization and training sampling | 42 |
| `--test-seed` | Final test episode sampling | 42, independent of `--seed` |
| `--devices` | Three physical CUDA indices | `0,1,2` |
| `--workers` | Outer episodic DataLoader workers | 8 |

For example, `--seed 42 --test-seed 123` trains seed 42 and evaluates with test
seed 123. Passing only `--seed 99` keeps the test sampling seed at 42. Use the
same `--seed` for training and test to select the intended model directory.
Changing seeds, workers, data order or the software environment creates a
different experiment; it does not
guarantee the accuracy or exact episodes of an earlier run.

Select **exactly three distinct GPUs** with `--devices`; the default is
`0,1,2`, and other available physical indices such as `2,4,6` are accepted.
The task attention depends on the videos grouped on each GPU. Support/query partitions
are `2/2/1` in 1-shot and `9/9/7` versus `2/2/1` in 5-shot. `--devices 2,4,6`
maps those physical cards to logical devices `0,1,2`. It preserves the grouping.
Changing to a single GPU is not exposed as an equivalent reproduction setting.

Resume a partially completed training run with the same arguments and
`--resume`:

```bash
python run.py --config "$CONFIG" --phase train --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS" --seed "$TRAIN_SEED" --resume
```

The runner restores optimizer and random states from the last
completed epoch. A changed data root is accepted when relative video paths,
annotation order, labels and frame counts remain identical. The data fingerprint
does not hash image contents; preserve the actual frame files when relocating.
Runs are checked against their current configuration, source, pretrained weight
hash and data metadata. This release uses the `dcar-public-v2` configuration
format. Internal training checkpoints use a different format; export their
selected best weights with [tools/export_checkpoint.py](tools/export_checkpoint.py)
for standalone testing. Training resume retains its original format checks.

## Experiment presets

All presets use 5-way tasks, one query per class, 8 frames, 224x224 images,
SGD with a fixed learning rate of 0.001, zero momentum and weight decay,
and 1,000 validation episodes per epoch. Each optimizer update uses one episode.
Only the adapters and temporal embedding are trained; the remaining CLIP
parameters are frozen. The best validation checkpoint is selected, with the
earliest epoch retained in a tie. Test uses 10,000 episodes (50,000 queries).
The directory names distinguish shot count; filenames retain the budget and
Adapter depth. HMDB51 uses 20 epochs, 200 train episodes per epoch and the final
2 Adapter layers for both shot counts. Pass the intended preset with `--config`.

| Dataset | 1-shot: epochs x train episodes / Adapter layers | 5-shot: epochs x train episodes / Adapter layers |
|---|---|---|
| SSv2-CMN | 20 x 1000 / 6 | 20 x 1000 / 6 |
| UCF101 | 10 x 200 / 2 | 10 x 200 / 2 |
| Kinetics-100 | 10 x 200 / 2 | 10 x 200 / 2 |
| SSv2-OTAM | 50 x 1000 / 6 | 50 x 1000 / 6 |
| HMDB51 | 20 x 200 / 2 | 20 x 200 / 2 |

Select one of the 15 supplied configurations:

| Dataset | 1-shot | 5-shot standard | 5-shot checkpoint |
|---|---|---|---|
| SSv2-CMN | [config](configs/1shot/ssv2_cmn_e20_n1000_l6.json) | [config](configs/5shot/ssv2_cmn_e20_n1000_l6_standard.json) | [config](configs/5shot/ssv2_cmn_e20_n1000_l6_checkpoint.json) |
| SSv2-OTAM | [config](configs/1shot/ssv2_otam_e50_n1000_l6.json) | [config](configs/5shot/ssv2_otam_e50_n1000_l6_standard.json) | [config](configs/5shot/ssv2_otam_e50_n1000_l6_checkpoint.json) |
| UCF101 | [config](configs/1shot/ucf101_e10_n200_l2.json) | [config](configs/5shot/ucf101_e10_n200_l2_standard.json) | [config](configs/5shot/ucf101_e10_n200_l2_checkpoint.json) |
| Kinetics-100 | [config](configs/1shot/kinetics100_e10_n200_l2.json) | [config](configs/5shot/kinetics100_e10_n200_l2_standard.json) | [config](configs/5shot/kinetics100_e10_n200_l2_checkpoint.json) |
| HMDB51 | [config](configs/1shot/hmdb51_e20_n200_l2.json) | [config](configs/5shot/hmdb51_e20_n200_l2_standard.json) | [config](configs/5shot/hmdb51_e20_n200_l2_checkpoint.json) |

Each 5-shot dataset has two execution presets with the same training budget,
Adapter depth, input shapes, fixed readout and one optimizer update per episode:

| Preset suffix | Execution | Memory and compute |
|---|---|---|
| `_standard.json` | Normal forward/backward, retaining activations | Requires more GPU memory |
| `_checkpoint.json` | Activation checkpointing across all 12 transformer blocks | Recomputes activations during backward to reduce their memory use, at additional compute cost |

For 24 GB RTX 3090 cards, start with the checkpoint preset and verify it with
`--phase smoke` on your machine. The portable runner's actual peak GPU memory
has not been measured. Both modes keep support partitions `9/9/7` and query
partitions `2/2/1`. Activation checkpointing does not accumulate gradients across
episodes or change the number of optimizer updates. Evaluation uses ordinary
forward passes in both modes.

For example, HMDB51 5-shot on three user-selected GPUs:

```bash
DATA=/path/to/hmdb51
CLIP=/path/to/ViT-B-16.pt
GPUS=2,4,6

# Choose one preset for the run.
CONFIG=configs/5shot/hmdb51_e20_n200_l2_checkpoint.json
# For ordinary training with sufficient memory, use this instead:
# CONFIG=configs/5shot/hmdb51_e20_n200_l2_standard.json

python run.py --config "$CONFIG" --phase preflight --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS"
python run.py --config "$CONFIG" --phase smoke --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS"
python run.py --config "$CONFIG" --phase train --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS"
python run.py --config "$CONFIG" --phase test --data-root "$DATA" --clip-path "$CLIP" --devices "$GPUS"
```

The two presets use distinct output directories. Resume and test with the same
preset used for training. All five datasets offer these two suffixes under
[configs/5shot](configs/5shot), while [configs/1shot](configs/1shot) contains one
ordinary training preset per dataset. Both seed defaults remain 42.

For each 5-shot view, support features
`[25,8,512]` are reshaped to `[5,5,8,512]` and averaged across shots before
normalization. The shared transport plan remains `[query=5,class=5,8,8]`.

The JSON presets contain the fixed training-time readout coefficients and
energy regularizers. Training, validation and test all use these same beta,
scale and energy-ridge values. The validation and test inputs use evaluation
preprocessing, and test only measures the selected model's predictions.

## Outputs and reporting

Each training seed writes under `outputs/<config-name>/seed<seed>/`:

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

`last.pt` stores the latest completed epoch for resume. `best.pt` stores the
model selected by validation. `train-complete.json` records training completion
and binds the selected weights. Keep these files with `run.json` for local
resume and testing.

`results.json` contains a single **fixed** readout in `results.fixed`, including
accuracy, correct query count, episode count and episode confidence interval.
The runner writes the test protocol before opening the test loader. Each result
binds the exact checkpoint, configuration, source, task seed and episode count.
Repeated test attempts are stored separately, starting with `attempt0`.

Pass one chosen result file per independently trained model to summarize seeds.
For example, after separately training seeds 42, 43 and 44:

```bash
python tools/summarize_results.py /path/to/seed42/results.json /path/to/seed43/results.json /path/to/seed44/results.json
```

The summary reports mean and **sample standard deviation across training
seeds**. A single-seed episode confidence interval is a separate statistic.

## Export your trained model

To share a model trained with this code, export its selected best weights:

```bash
python tools/export_checkpoint.py \
  --config configs/1shot/ssv2_cmn_e20_n1000_l6.json \
  --checkpoint outputs/ssv2_cmn_e20_n1000_l6_1shot/seed42/best.pt \
  --output checkpoints/dcar_ssv2_cmn_1shot_seed42.pt
```

This creates a `.pt` inference file and `.pt.json` metadata, preserving the
actual training seed, best epoch, configuration and weight hash. The exporter
reads `train-complete.json` beside `best.pt` and omits optimizer/RNG state from
the output. Other users can then follow the [direct evaluation workflow](#test-downloaded-dca-r-weights).
See [WEIGHTS.md](WEIGHTS.md) for historical checkpoint conversion and publishing.

## Code map

| File or directory | Purpose |
|---|---|
| `run.py`, `dcar/` | Portable CLI, data paths, training and evaluation |
| `tools/export_checkpoint.py`, `dcar/checkpoint.py` | Export and strictly load standalone inference weights |
| `pesm/models/temporal_joint_trainable.py` | Differentiable OT and joint B/FD/R readout |
| `pesm_ta/temporal_joint_model.py` | Normal/intervened 1-shot views |
| `pesm_ta/temporal_joint_5shot_model.py` | 5-shot support aggregation and interventions |
| `pesm_ta/temporal_joint_lowmem_model.py` | Activation checkpointing |
| `configs/`, `tools/`, `tests/` | Presets, data/result utilities and CPU checks |

## Validation status

Run the included CPU tests with:

```bash
python -m unittest discover -s tests -v
```

The 16 included CPU tests have passed locally. They cover all 15 presets, both 5-shot execution modes,
the unified HMDB51 budget, three user-selected GPU indices, default and custom seeds,
portable paths, class mappings, worker sampling, gradients through the four
feature branches, 5-shot support aggregation, epoch-boundary resume, and direct
training-to-test execution with a miniature encoder. They also check prediction
replay and prevent loading a checkpoint with a mismatched completion record.
Additional CPU checks cover export from both public and historical checkpoint
formats, independent evaluation using only the test split, preservation of the
actual training seed, DataParallel key conversion, prediction replay after
relocation, and rejection of incompatible configurations, class mappings,
CLIP files, readout buffers or incomplete model states.

An independent CPU comparison also exercised ordinary and checkpointed 5-shot
execution with small actual TaskAdapter visual blocks, 2/6 Adapter layers and
a deterministic text stub. All 978 compared tensors matched exactly, including
two SGD updates, gradients, model states and evaluation outputs. Block-call
counts confirmed recomputation during training and ordinary evaluation.

The local checks used PyTorch 2.2.0+cpu, torchvision 0.17.0+cpu and NumPy 1.26.4.
These checks used miniature fixtures. Full training and benchmark accuracy
with this runner still require GPU validation on the specified data and
pretrained weights. Download links will appear in [WEIGHTS.md](WEIGHTS.md)
after the trained files are published; no new benchmark accuracy is claimed here.

## Acknowledgments and license

This implementation builds on [Task-Adapter](https://github.com/bedman367/Task-Adapter)
and [OpenAI CLIP](https://github.com/openai/CLIP). See [THIRD_PARTY.md](THIRD_PARTY.md)
for source attribution, the Task-Adapter citation and the current license status.
This release candidate has no project license yet; permissions for the
upstream and derived code remain to be confirmed before public distribution.
