# GOLF-VG

**Not All Cues Are Equal: Language-Driven Fusion and Geometry-Anchored Semantic Mining for RGB-T Visual Grounding**

[![Python](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MMDetection](https://img.shields.io/badge/MMDetection-3.3.0-2E8B57)](https://github.com/open-mmlab/mmdetection)
[![Dataset](https://img.shields.io/badge/Dataset-RGBT--GroundBench-FFD21E)](https://huggingface.co/datasets/JiawenXi/RGBT-Ground-Dataset)

[Overview](#overview) · [Datasets](#datasets) · [Pretrained Models](#pretrained-models) · [Training](#training) · [Evaluation](#evaluation) · [Results](#results)

## Overview

**GOLF-VG** localizes an object in paired RGB and thermal images given a referring expression. For example, in *a person in a yellow shirt riding a bicycle*, the RGB image may reveal the shirt color, while the thermal image helps locate the rider in poor light.

Built on [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), GOLF-VG uses language to guide visual fusion and localization evidence to refine token supervision.

[![GOLF-VG architecture showing the RGB and thermal encoders, language-driven fusion, and geometry-guided token supervision](GOLF-VG-README/assets/framework.png)](GOLF-VG-README/assets/framework.png)

- **Language-Driven Compensation Fusion (LDCF)** uses the referring expression to adjust the contribution of each modality at each spatial location. The same weights combine learned compensation features. Bounding boxes provide regional supervision before and after fusion.
- **Geometry-Anchored Semantic Mining (GASM)** gives more weight to queries whose boxes match the annotated target and remain stable across decoder layers. During training, their token scores provide soft supervision without additional word-level annotations.

## Datasets

We train and evaluate GOLF-VG separately on the three datasets in [RGBT-GroundBench](https://github.com/crazyxiaoxi/RGBT-GroundBench). Each example pairs a referring expression and a target box with aligned RGB and thermal images.

### Downloads

The [official Hugging Face repository](https://huggingface.co/datasets/JiawenXi/RGBT-Ground-Dataset/tree/main) hosts separate image and annotation archives. Download both files for each dataset you plan to use.

| Dataset | Images | Annotations | Local directory |
| --- | --- | --- | --- |
| RefFLIR | [data_flir.tar](https://huggingface.co/datasets/JiawenXi/RGBT-Ground-Dataset/resolve/main/data_flir.tar) | [ann_flir.tar](https://huggingface.co/datasets/JiawenXi/RGBT-Ground-Dataset/resolve/main/ann_flir.tar) | `datasets/RefFLIR/` |
| RefM³FD | [data_m3fd.tar](https://huggingface.co/datasets/JiawenXi/RGBT-Ground-Dataset/resolve/main/data_m3fd.tar) | [ann_m3fd.tar](https://huggingface.co/datasets/JiawenXi/RGBT-Ground-Dataset/resolve/main/ann_m3fd.tar) | `datasets/RefM3FD/` |
| RefMFAD | [data_mfad.tar](https://huggingface.co/datasets/JiawenXi/RGBT-Ground-Dataset/resolve/main/data_mfad.tar) | [ann_mfad.tar](https://huggingface.co/datasets/JiawenXi/RGBT-Ground-Dataset/resolve/main/ann_mfad.tar) | `datasets/RefMFAD/` |

### Dataset splits

Counts refer to annotated expressions. The three test subsets can overlap, so their counts do not sum to the full test count.

| Dataset | Train | Val | Test | Test A | Test B | Test C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RefFLIR | 7,000 | 608 | 2,104 | 837 | 640 | 968 |
| RefM³FD | 3,604 | 168 | 3,776 | 1,232 | 1,094 | 1,848 |
| RefMFAD | 16,000 | 1,256 | 4,244 | 789 | 2,452 | 2,544 |
| **Total** | **26,604** | **2,032** | **10,124** | **2,858** | **4,186** | **5,360** |

<details>
<summary>Prepared dataset layout and annotation format</summary>

The following layout applies after converting the original annotations to ODVG JSONL. All three datasets follow the same structure, shown here for RefFLIR.

```text
datasets/
├── RefFLIR/
│   ├── annotations/
│   │   ├── train.jsonl
│   │   ├── val.jsonl
│   │   └── test.jsonl
│   └── images/
│       ├── rgb/
│       └── ir/
├── RefM3FD/
└── RefMFAD/
```

Paired images share the same filename in `rgb/` and `ir/`. Each JSONL record contains `filename`, `height`, `width`, and a `grounding` object with a `caption` and a list of `regions`. Each region stores its box in original-image coordinates as `[x_min, y_min, x_max, y_max]`, its `phrase`, and character spans in `tokens_positive`.

</details>

## Pretrained Models

Each training run starts from the same pretrained weights. Both visual branches use Swin-T, and the text encoder uses BERT-base-uncased.

| Resource | Download | Local path |
| --- | --- | --- |
| MM-Grounding DINO Swin-T | [OpenMMLab checkpoint](https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth) | `pretrained/grounding_dino_init.pth` |
| BERT model and tokenizer | [Hugging Face](https://huggingface.co/google-bert/bert-base-uncased/tree/main) | `pretrained/bert-base-uncased/` |

<details>
<summary>Verify the Grounding DINO checkpoint</summary>

Save the downloaded checkpoint as `pretrained/grounding_dino_init.pth` and verify its SHA-256 digest.

```bash
echo "b448804bb1af6fa688887f0f2454625edbeeae4e868bc95620e3e6413581051a  pretrained/grounding_dino_init.pth" | sha256sum -c -
```

</details>

## Training

We train one model per dataset on an NVIDIA GeForce RTX 4090 with PyTorch 2.0.1 and CUDA 11.7.

| Setting | Value |
| --- | --- |
| Input size | 224 × 224 pixels per modality |
| Object queries / maximum text length | 900 / 256 tokens |
| Epochs / batch size | 12 / 16 |
| Precision / random seed | FP32 / 42 |
| Optimizer / weight decay | AdamW / 1e-4 |
| Learning rate | 5e-6 for the visual and text encoders, 5e-5 for all other parameters |
| Schedule | 30 iterations of linear warmup, then a 10× reduction at epochs 8 and 11 |
| Maximum gradient norm | 0.1 |

We flip paired images horizontally together with probability 0.5. We skip this augmentation when the expression contains “left” or “right” to preserve its spatial meaning.

## Evaluation

We report **Acc@0.5 (%)**, the percentage of expressions for which the highest-scoring predicted box has an IoU of at least 0.5 with the ground-truth box. We evaluate the epoch 12 checkpoint on the validation set, the full test set, and three test subsets.

- **Test A** covers normal-sized objects under normal or strong lighting.
- **Test B** covers nighttime scenes under low or very low light.
- **Test C** covers small objects.

## Results

### RGB-T visual grounding

| Dataset | Val | Test | Test A | Test B | Test C |
| --- | ---: | ---: | ---: | ---: | ---: |
| RefFLIR | 80.26 | **79.71** | 90.68 | 78.44 | 66.32 |
| RefM³FD | 76.79 | **79.48** | 94.72 | 85.01 | 64.50 |
| RefMFAD | 74.52 | **74.15** | 92.14 | 71.45 | 61.60 |

### Component ablation

The baseline adds RGB and thermal features directly. Each row reports full-test Acc@0.5 (%) under the same 12-epoch training schedule.

| Model | RefFLIR | RefM³FD | RefMFAD |
| --- | ---: | ---: | ---: |
| Two-stream baseline | 77.75 | 75.42 | 69.55 |
| Baseline + LDCF | 78.80 | 76.88 | 70.22 |
| Baseline + GASM | 79.23 | 78.47 | 73.54 |
| **GOLF-VG (LDCF + GASM)** | **79.71** | **79.48** | **74.15** |

## Acknowledgments

We thank the authors of [MMDetection](https://github.com/open-mmlab/mmdetection), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), and [MM-Grounding DINO](https://github.com/open-mmlab/mmdetection/tree/main/configs/mm_grounding_dino) for their implementations and pretrained models, and the [RGBT-GroundBench](https://github.com/crazyxiaoxi/RGBT-GroundBench) team for the datasets and evaluation protocol.
