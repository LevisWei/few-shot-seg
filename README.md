# DiCo-CLIP

**Discriminative and Complementary CLIP Priors for Few-Shot Semantic Segmentation**

Code for **DiCo-CLIP** on **PASCAL-5i** and **COCO-20i**.

DiCo-CLIP generates complementary CLIP priors for a support-conditioned segmentation network:

- **BSRM — Background-Subspace Reliability Modulation:** constructs a fixed-rank support background subspace ($r=4$), estimates its reliability on the support set, and modulates background suppression and visual-layer fusion. The normalized foreground response $\bar{\boldsymbol{S}}_{\mathrm{fg}}^q$ and the suppressed response $\boldsymbol{S}_{\mathrm{sup}}^q$ form the two visual–visual channels.
- **DRSP — Dual-Response Semantic Preservation:** preserves both the initial Softmax-GradCAM response $\boldsymbol{C}_{\mathrm{init}}^q$ and the attention-propagated response $\boldsymbol{C}_{\mathrm{prop}}^q$ as two separate visual–text channels.

This repository contains the final main model, its training/testing code, and the dependencies needed to reproduce it. The implementation supports **1-shot** and **5-shot** evaluation with a **ResNet-50** segmentation backbone and **CLIP ViT-B/16**.

## Main results

Reported results with **ResNet-50 + CLIP ViT-B/16**. All scores are percentages; mean mIoU averages the four folds. FB-IoU is reported separately.

| Benchmark | Setting | Fold0 | Fold1 | Fold2 | Fold3 | Mean mIoU | FB-IoU |
|---|:---:|---:|---:|---:|---:|---:|---:|
| PASCAL-5$^i$ | 1-shot | 79.9 | 85.9 | 77.7 | 75.6 | **79.8** | **87.9** |
| PASCAL-5$^i$ | 5-shot | 80.3 | 85.3 | 78.4 | 76.9 | **80.2** | **88.3** |
| COCO-20$^i$ | 1-shot | 55.9 | 66.4 | 62.5 | 61.3 | **61.5** | **79.4** |
| COCO-20$^i$ | 5-shot | 57.5 | 67.8 | 63.7 | 63.3 | **63.1** | **80.3** |

## 1. Environment

Use Linux with a CUDA-enabled GPU. The reference stack is:

| Component | Version |
|---|---|
| Python | 3.10.4 |
| PyTorch | 1.12.1 |
| torchvision | 0.13.1 |
| CUDA | 11.6 |
| mmcv-full | 1.7.1 |
| mmsegmentation | 0.30.0 |

Create an environment, then install the matching CUDA wheels and Python dependencies:

```bash
conda create -n dico-clip python=3.10.4 -y
conda activate dico-clip
git clone https://github.com/LevisWei/few-shot-seg.git
cd few-shot-seg/DiCo-CLIP-main

python -m pip install setuptools==75.1.0
python -m pip install torch==1.12.1+cu116 torchvision==0.13.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
python -m pip install mmcv-full==1.7.1 -f https://download.openmmlab.com/mmcv/dist/cu116/torch1.12.0/index.html
python -m pip install -r requirements.txt
```

Keep the repository's local `clip` and `pytorch_grad_cam` packages: they contain changes needed for dense features and CAM generation. Installing a different package under either name is not a replacement for these files.

The released entry points use **one visible GPU**. Select it with `CUDA_VISIBLE_DEVICES`; the shell wrappers accept one physical GPU index.

## 2. Datasets

Use the existing dataset resources and preparation procedures:

- **PASCAL-5i:** [PASCAL VOC 2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) and [SBD](http://home.bharathh.info/pubs/codes/SBD/download.html).
- **COCO-20i:** [COCO 2014](https://cocodataset.org/#download).
- Image lists and dataset preparation follow [PFENet](https://github.com/dvlab-research/PFENet).
- Base-class annotation preparation follows [BAM](https://github.com/chunbolang/BAM).

Arrange the data as follows, or update `data_root`, `annotation_root`, and `base_data_root` in the YAML configurations:

```text
DiCo-CLIP-main/
├── data/
│   ├── pascal/
│   │   ├── VOCdevkit/VOC2012/
│   │   │   ├── JPEGImages/
│   │   │   ├── SegmentationClassAug/   # merged VOC/SBD semantic annotations
│   │   │   └── Annotations/            # VOC XML files
│   │   └── base_annotation/pascal/
│   └── coco/
│       ├── train2014/
│       ├── val2014/
│       ├── annotations/
│       │   ├── train2014/              # converted semantic PNG labels
│       │   └── val2014/
│       └── base_annotation/coco/
└── lists/
    ├── pascal/
    │   ├── voc_sbd_merge_noduplicate.txt
    │   └── val.txt
    └── coco/
        ├── train.txt
        └── val.txt
```

The four standard image-list files are included under `lists/`, with provenance and sample counts in [lists/README.md](DiCo-CLIP-main/lists/README.md). Each line contains an image path and a semantic-mask path. The included paths are relative to `data_root`; existing valid absolute paths are also supported. Obtain the images and converted semantic annotations through the preparation resources above. COCO JSON files alone do not provide the semantic PNG masks expected by this implementation.

### Generate FSS lists and base-class masks

Run the following once after preparing the images and semantic masks:

```bash
python tools/prepare_data.py --dataset pascal
python tools/prepare_data.py --dataset coco
```

The tool uses the existing split/filtering rules, including the minimum foreground area of `2 * 32 * 32` pixels used when constructing FSS lists. It generates:

```text
lists/<dataset>/fss_list/{train,val}/
    data_list_0.txt ... data_list_3.txt
    sub_class_file_list_0.txt ... sub_class_file_list_3.txt

data/<dataset>/base_annotation/<dataset>/{train,val}/{0,1,2,3}/
```

Generated FSS paths are relative to `data_root`, so they can be moved together with the dataset. Existing valid absolute-path lists are also supported. Existing outputs are kept unless `--overwrite` is supplied. To prepare only one fold or use a custom configuration:

```bash
python tools/prepare_data.py --dataset pascal --fold 0 --config config/pascal/pascal_split0_resnet50_dico_clip.yaml
```

If FSS lists already exist, add `--skip-fss` to generate only base annotations. If base masks are already available, add `--skip-base` to generate only FSS lists.

The VTP implementation retains annotation-based class-name lookup. VOC XML files or converted COCO semantic labels must remain available under `annotation_root` during training and evaluation.

## 3. Pretrained models

Follow the existing pretrained-backbone procedures from [BAM](https://github.com/chunbolang/BAM) and [HDMNet](https://github.com/Pbihao/HDMNet). Download [CLIP ViT-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) using the original model link.

Expected locations:

```text
initmodel/
├── clip/ViT-B-16.pt
├── resnet50_v2.pth
└── PSPNet/
    ├── pascal/split{0,1,2,3}/resnet50/best.pth
    └── coco/split{0,1,2,3}/resnet50/best.pth
```

Use the deep-stem `resnet50_v2.pth` expected by this project and the corresponding fold-specific PSPNet checkpoint. An arbitrary torchvision ResNet-50 checkpoint does not have the same stem structure.

Datasets and model weights are external resources and are not included in the source repository. After preparing them, check the setup:

```bash
python tools/check_setup.py --imports --assets --config config/pascal/pascal_split0_resnet50_dico_clip.yaml
```

## 4. Training

There are eight configurations under `config/{pascal,coco}/`, one per dataset/fold pair. Their numerical hyperparameters are retained from the final implementation. The stored defaults are **5-shot, batch size 3**; commands below select shot and batch size explicitly.

**PASCAL-5i, fold 0, 1-shot:**

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config config/pascal/pascal_split0_resnet50_dico_clip.yaml --shot 1 --batch-size 8
```

**PASCAL-5i, fold 0, 5-shot:**

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config config/pascal/pascal_split0_resnet50_dico_clip.yaml --shot 5 --batch-size 3
```

**COCO-20i, fold 2, 1-shot:**

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config config/coco/coco_split2_resnet50_dico_clip.yaml --shot 1 --batch-size 8
```

Replace `split0`/`split2` with the required fold. The following are shared settings:

| Setting | PASCAL-5i | COCO-20i |
|---|---|---|
| Input size | 473 × 473 | 473 × 473 |
| Optimizer | AdamW | AdamW |
| Base learning rate | 0.0001 | 0.0001 |
| Weight decay | 0.01 | 0.01 |
| Maximum epochs | 100 | 50 |
| Training seed | 321 | 321 |

The configuration also retains the original parameter-group learning-rate multiplier and validation/early-stopping settings. Use the same training batch size and execution setup when comparing runs.

Shell wrappers are available:

```bash
# Arguments: split, dataset, GPU index, shot, optional Python arguments
sh train.sh split0 pascal 0 1
sh train.sh split0 pascal 0 5
```

The training wrapper selects batch size **8 for 1-shot** and **3 for 5-shot** when no batch size is supplied. An explicit `--batch-size`, `--batch-size=...`, or `--opts batch_size ...` takes precedence. The YAML defaults remain unchanged; direct `python train.py` commands should continue to specify the intended shot and batch size explicitly.

Other existing YAML values can be overridden with `--opts`, which must be placed last:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config config/pascal/pascal_split0_resnet50_dico_clip.yaml --shot 1 --batch-size 8 --opts epochs 100
```

Checkpoints and logs are saved to:

```text
exp/<dataset>/DiCo-CLIP/split<fold>/resnet50/{snapshot,result}/
```

Best-checkpoint names distinguish 1-shot and 5-shot. Periodic `epoch_*.pth` filenames are shared, so archive one shot's periodic checkpoints before training another shot in the same output directory.

## 5. Testing

Testing requires a matching trained DiCo-CLIP checkpoint. Provide its absolute path, a path relative to the repository, or its filename inside the corresponding snapshot directory:

```bash
CUDA_VISIBLE_DEVICES=0 python test.py --config config/pascal/pascal_split0_resnet50_dico_clip.yaml --shot 1 --weight /path/to/checkpoint.pth

CUDA_VISIBLE_DEVICES=0 python test.py --config config/coco/coco_split2_resnet50_dico_clip.yaml --shot 5 --weight /path/to/checkpoint_5shot.pth

sh test.sh split0 pascal 0 1 /path/to/checkpoint.pth
```

The test script evaluates **10 fixed seeds**, with **1,000 episodes per seed on PASCAL-5i** and **5,000 episodes per seed on COCO-20i**. Report `Mean_mIoU` and, separately, `Mean_FBIoU`. They are different metrics; training-time best validation scores and `Best_mIoU` are not the multi-seed test mean.

Train and evaluate all four folds, then average their mean mIoU values to obtain the cross-fold result. Checkpoints are loaded strictly; runtime-resized positional embeddings are excluded during loading. Renaming the model does not change its parameter keys.

## 6. Final-method settings

The final model is implemented in `model/DiCo_CLIP.py` as `DiCoCLIP`.

| Component | Setting |
|---|---|
| CLIP visual layers | indices 10 and 11, i.e. layers 11 and 12 |
| Background subspace rank | fixed at 4 |
| Background occupancy threshold | 0.10 |
| Foreground occupancy threshold | 0.50 |
| Background suppression | support-reliability weighted |
| Visual-layer fusion | reliability weighted; equal weights if reliability is absent |
| Multi-support VVP fusion | shared weights proportional to `1 + reliability` |
| BSRM / VVP channels | normalized foreground response, background-suppressed response |
| DRSP / VTP channels | initial CAM response, attention-propagated response |

These are the final settings, without adaptive rank or additional CAM gating. The raw/refined maps are generated once per query, independently of the number of support images.

BSRM diagnostics can be enabled with `model.debug_bsrm = True`. If the target category is missing from a query's annotation, CAM generation emits a warning and returns zero DRSP responses for that sample while preserving the full batch. Check the annotation paths and class IDs if this occurs.

## Repository structure

```text
DiCo-CLIP-main/
├── model/DiCo_CLIP.py       # final method
├── model/get_cam.py         # raw and refined CAMs
├── model/Transformer.py     # segmentation decoder
├── model/                  # decoder and frozen-backbone dependencies
├── clip/                   # project-local CLIP and tokenizer vocabulary
├── pytorch_grad_cam/        # required local GradCAM implementation
├── util/                   # dataset, transforms, metrics, config and checkpoints
├── config/{pascal,coco}/    # final-method configurations
├── lists/                  # standard image/mask indices; no image data
├── tools/                  # data preparation and setup checks
├── train.py / train.sh
├── test.py / test.sh
└── requirements.txt
```

## Acknowledgments

This implementation builds on [Rethinking Prior Information Generation with CLIP for Few-Shot Segmentation](https://arxiv.org/abs/2405.08458), [HDMNet](https://github.com/Pbihao/HDMNet), [BAM](https://github.com/chunbolang/BAM), [PFENet](https://github.com/dvlab-research/PFENet), [CLIP](https://github.com/openai/CLIP), and [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam). We retain the local dense-feature and CAM adaptations needed by DiCo-CLIP.
