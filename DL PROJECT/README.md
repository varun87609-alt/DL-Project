# Continual Machine Unlearning

**Deep Learning Project | SAFER, SURE-inspired hybrids, and ISA-SAFER V2**

This project studies how a deep learning model can remove the influence of selected training data across repeated deletion requests while preserving useful knowledge. We explore two settings: forgetting object classes on **CIFAR-100** and forgetting people's identities while continuing to predict age groups on **MUFAC**.

Our work combines SAFER's representation stability with SURE-inspired domain-adversarial learning and evaluates both current deletions and previously deleted data.

## Contents

- [Problem and objectives](#problem-and-objectives)
- [Datasets and experimental settings](#datasets-and-experimental-settings)
- [Methods](#methods)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Running the experiments](#running-the-experiments)
- [Evaluation](#evaluation)
- [Results](#results)
- [Limitations and next steps](#limitations-and-next-steps)
- [Team](#team)
- [References](#references)

## Problem and objectives

Machine unlearning aims to remove the influence of selected data from a trained model. In **continual unlearning**, deletion requests arrive sequentially, so an update must account for both the current request and earlier deletions.

We focus on two challenges:

- **Knowledge erosion:** useful performance on retained data degrades as unlearning continues.
- **Forgetting reversal:** previously deleted information becomes recoverable during later updates.

The project aims to preserve retained-data and unseen-test utility, reduce traces of deleted samples, and measure how well forgetting persists across three deletion phases. Models retrained without the deleted data serve as comparison oracles where implemented.

## Datasets and experimental settings

| Setting | Dataset | Prediction task | Deletion target | Backbone |
| --- | --- | --- | --- | --- |
| Class aligned | CIFAR-100 | 100 object classes | Selected object classes | ResNet-18 trained from scratch |
| Class misaligned | MUFAC | 8 age groups | Selected identities across age groups | ImageNet-1K-pretrained ViT-B/16 |

**Why the distinction matters:** deleting a CIFAR-100 class directly targets a prediction label. Deleting a person's MUFAC images should remove that person's training influence while keeping the model able to predict the same age groups for other people. Suppressing an age label alone does not establish identity unlearning.

### CIFAR-100

- Official dataset: **50,000 training images**, **10,000 test images**, 100 classes, and 32 x 32 RGB inputs.
- Three deletion schedules, each containing three phases with three new classes per phase.
- The standalone SAFER replication trains its initial model on all 50,000 training images.
- The hybrid notebook reserves 50 images per class for reference data and 50 for independent auditing, leaving **40,000 training members**, **5,000 references**, and **5,000 audit nonmembers**.
- Current and earlier deleted training images are excluded from subsequent retain updates; earlier deletions are evaluated separately.

### MUFAC

- The presentation lists **10,025 training**, **1,227 validation**, and **1,102 test** images, with eight age groups and 224 x 224 RGB model inputs.
- The notebook downloads the dataset from [Dasool/MUFAC on Hugging Face](https://huggingface.co/datasets/Dasool/MUFAC), records the dataset revision, and checks duplicates and split overlap.
- Its default `strict_group` protocol pools source splits and creates new identity-disjoint **train, reference, tuning, audit, and test** partitions. These are different from the source split counts above.
- Saved strict-protocol outputs report partition sizes of **4,968 / 1,100 / 624 / 883 / 1,332**, respectively.
- The presentation describes 20 identities per phase. The current notebook instead targets approximately 5% of training images per phase using whole identities; saved outputs contain **27, 29, and 28 identities** across the three requests.

Use the generated split manifest and configuration when reporting or reproducing a run.

## Methods

### SAFER replication

**SAFER** stands for *StAbility-preserving Forgetting with Effective Regularization*. Our CIFAR-100 replication uses a ResNet-18 backbone, a 100-class head, and a class-conditioned variational autoencoder (VAE) on 512-dimensional pooled features.

The retain objective combines classification cross-entropy, feature reconstruction, latent Gaussian KL regularization, and a latent separation term. The forget objective minimizes KL divergence toward a random target distribution that excludes current and previously deleted classes. Each epoch applies forget updates followed by retain updates.

The notebook documents differences from the paper and public implementation, including preprocessing, fixed learning rate, target masking, and reconstruction details. It is a replication with explicit implementation choices.

### SURE-inspired hybrid and GCGA

**SURE** (*Selective Unlearning via Representation Erasure*) treats forgotten and unseen reference samples as two domains. A domain classifier learns to distinguish their embeddings, while a gradient reversal layer encourages the backbone to make that distinction harder. Retain classification preserves the main task.

The file `HYBRID1.ipynb` currently contains a **GCGA extension of Hybrid 1**. It adds controlled per-example forget cross-entropy ascent and retain-priority gradient projection to the SAFER and domain-adversarial components. Its available experiment arms are `SAFER`, `Hybrid 1`, `GA only`, and `GCGA`; the default runs only `GCGA`.

These are project adaptations inspired by SURE, rather than a standalone reproduction of the original SURE experiments.

### ISA-SAFER V2

ISA-SAFER V2 addresses identity deletion while preserving age classification:

1. **Shared student:** ViT-B/16 produces 768-dimensional CLS features and eight age logits. The first ten transformer blocks are frozen and cached; the last two blocks, final normalization, and age head are trainable.
2. **Retain path:** a conditional VAE with a four-dimensional latent space stabilizes features, alongside raw-feature classification and teacher distillation on correctly predicted retain samples.
3. **Forget path:** a fresh retain-only teacher supplies age predictions for temperature-based distillation and an adaptive teacher-relative margin.
4. **Reference path:** age-matched forgotten and reference samples pass through a gradient reversal layer and a domain MLP for adversarial alignment.
5. **Checkpoint selection:** validation utility and the gap to the retain-only teacher guide selection within each phase.

The combined objective has the form:

```text
L = beta * L_retain + w * L_forget + 0.2 * L_domain
```

The retention and forgetting weights adapt during training. The default uses five unlearning epochs per phase across three phases.

## Repository structure

```text
.
|-- README.md
|-- Notebooks/
|   |-- Class aligned_Resnet-18 on CIFAR-100/
|   |   |-- SAFERpaper implementation.ipynb
|   |   `-- HYBRID1.ipynb
|   `-- Class Misalgned_Vit B16 on MUFAC/
|       `-- ISA_SAFER_V2_MUFAC.ipynb
`-- Papers/
    |-- ICLR-2025-selective-unlearning-via-representation-erasure-using-domain-adversarial-training-Paper-Conference.pdf
    `-- Park_Robust_Continual_Unlearning_against_Knowledge_Erosion_and_Forgetting_Reversal_CVPRF_2026_paper.pdf
```

| Notebook | Purpose |
| --- | --- |
| [SAFER replication](Notebooks/Class%20aligned_Resnet-18%20on%20CIFAR-100/SAFERpaper%20implementation.ipynb) | Train a CIFAR-100 base model, run sequential SAFER unlearning, and compare with paper results. |
| [Hybrid / GCGA experiments](Notebooks/Class%20aligned_Resnet-18%20on%20CIFAR-100/HYBRID1.ipynb) | Run the hybrid extension and optional matched control arms with embedding and logit audits. |
| [ISA-SAFER V2 on MUFAC](Notebooks/Class%20Misalgned_Vit%20B16%20on%20MUFAC/ISA_SAFER_V2_MUFAC.ipynb) | Prepare identity-disjoint splits, train age-classification models, run identity unlearning, and export evaluations. |

The repository includes saved notebook outputs and reference papers. Datasets, trained checkpoint files, separate result exports, and the presentation PDF are not bundled.

## Getting started

### Environment

Use **Kaggle with a GPU** for the CIFAR-100 notebooks and **Google Colab with a GPU** for the MUFAC notebook. The notebooks assert CUDA availability and use platform-specific output paths.

Required Python packages include PyTorch, torchvision, NumPy, pandas, Matplotlib, scikit-learn, SciPy, Pillow, and huggingface_hub. In a hosted notebook with GPU-enabled PyTorch already available, install missing supporting packages with:

```python
%pip install numpy pandas matplotlib scikit-learn scipy pillow huggingface_hub
```

Verify the runtime before training:

```python
import torch

assert torch.cuda.is_available(), "Enable a GPU runtime."
print(torch.__version__)
print(torch.cuda.get_device_name(0))
```

Internet access is needed for dataset and pretrained-weight downloads unless those assets are already available. For a local Jupyter setup, install a compatible CUDA-enabled PyTorch/torchvision pair and adapt `/kaggle/...` and `/content/...` paths.

### Default training settings

| Setting | CIFAR-100 SAFER / hybrid | MUFAC ISA-SAFER V2 |
| --- | --- | --- |
| Initial training epochs | 200; hybrid loads a compatible existing base | 8 |
| Unlearning epochs per phase | 10 | 5 |
| Batch size | 128 | 32 |
| Optimizer | SGD, momentum 0.9, weight decay 0.0005 | AdamW, weight decay 0.01 |
| Unlearning learning rate | 0.01 | 0.0001 for trainable backbone; 0.0005 for head and auxiliary modules |
| Seeds | Base: 42; schedule runs: 101, 102, 103 | 42 |
| Extra teacher training | Not used | 25 epochs per phase |

## Running the experiments

### 1. CIFAR-100 SAFER baseline

1. Open [SAFERpaper implementation.ipynb](Notebooks/Class%20aligned_Resnet-18%20on%20CIFAR-100/SAFERpaper%20implementation.ipynb) in Kaggle and enable a GPU and internet access.
2. Run cells in order. The notebook downloads CIFAR-100, trains or restores the initial model, and executes all three deletion schedules.
3. Review the accuracy tables, plots, and paper comparison.
4. Preserve `/kaggle/working/safer` before the session ends. To resume from preserved outputs, attach them as an input and set `SAFER_RESUME_DIR` before the setup cell.

Outputs include `initial_resnet18.pt`, phase checkpoints, `safer_per_run.csv`, `safer_results.csv`, `safer_summary_numeric.csv`, `safer_paper_comparison.csv`, `safer_accuracy.png`, and `configuration.json`.

### 2. CIFAR-100 hybrid / GCGA

1. Open [HYBRID1.ipynb](Notebooks/Class%20aligned_Resnet-18%20on%20CIFAR-100/HYBRID1.ipynb) in a Kaggle GPU session.
2. Attach the original Hybrid 1 **40,000-member, revision-2** `initial_resnet18.pt` checkpoint. The setup cell searches attached inputs or accepts its path through `CIFAR100_BASE_CHECKPOINT`.
3. Optionally set `GCGA_METHODS` before setup to select the control arms:

   ```python
   import os

   os.environ["GCGA_METHODS"] = "SAFER,Hybrid 1,GA only,GCGA"
   ```

4. Run cells in order. Outputs are written to `/kaggle/working/gcga_safer_sure`. Use `GCGA_RESUME_DIR` to restore preserved outputs in a fresh session.

**Checkpoint prerequisite:** the required revision-2 base checkpoint and its original training notebook are not included. The standalone SAFER notebook produces a different 50,000-image checkpoint that is incompatible with this experiment. The hybrid setup checks the checkpoint configuration and stops if no compatible base is attached.

Outputs include phase checkpoints, `split_indices.npz`, `gcga_per_run.csv`, `gcga_results_table.csv`, `gcga_summary.csv`, `gcga_paired_comparison.csv`, `gcga_metrics.png`, and `configuration.json`.

### 3. MUFAC identity unlearning

1. Open [ISA_SAFER_V2_MUFAC.ipynb](Notebooks/Class%20Misalgned_Vit%20B16%20on%20MUFAC/ISA_SAFER_V2_MUFAC.ipynb) in a Colab GPU runtime. Review `PROTOCOL`, `METHODS`, and `SAVE_TO_DRIVE` in the setup cell.
2. Run setup and dataset loading. On a fresh kernel, **skip the early recovery cell** containing `print("Resuming ISA-SAFER from saved checkpoints...")`; it calls `run()` before that function is defined.
3. Continue through split preparation, feature caching, model definitions, and evaluation definitions. Keep enough disk space for the FP16 token cache; the notebook calculates and checks the required space.
4. After all definitions are available, apply the checkpoint-loading helper described below, then run the **Training and recovery** section, followed by classifier restoration and result export.
5. Preserve `/content/ISA_SAFER_V2/<fingerprint>/`, or enable Drive saving before setup. Each run saves its dataset revision, split manifest, configuration, environment, checkpoints, metrics, and plots.

**Checkpoint-loading note:** saved outputs include a `weights_only=True` error when loading phase checkpoints. This can occur within a multi-phase run as well as on resume. The early recovery cell provides a `load_state` replacement using `weights_only=False`. For checkpoints created by your own experiment, execute only that helper definition **after** the model definitions, which otherwise overwrite it, and **before** the first `run()` call. Defer the recovery cell's `results = run()` call until all definitions are available. The notebook therefore needs this execution-order adjustment rather than an unconditional **Run all**.

Default comparisons include Original, Oracle, Retain-FT, SAFER-style, Hybrid A, Hybrid B, V2-no-DANN, and ISA-SAFER V2. The oracle retrains the trainable suffix and head on the cumulative retain set from the shared pretrained initialization; the frozen public backbone remains shared.

## Evaluation

| Metric / set | Meaning |
| --- | --- |
| `D_r` / `D_tr` | Retained-data accuracy; CIFAR tables use retained-class test images, while MUFAC retain accuracy uses retained training samples. |
| `D_f` / `D_tf` | Accuracy on the current deletion cohort or current deleted classes. |
| `D_g` / `D_tg` | Accuracy on earlier deletion cohorts; changes across phases help assess reversal. |
| `D_tune` | Held-out tuning accuracy used for utility monitoring and checkpoint selection. |
| `D_test` / `D_t` | Unseen-test accuracy, separate from retained training accuracy. |
| Reference data | Nonmember samples used for domain alignment, separate from tuning and audit data. |
| Membership-inference AUC | Ability of an audit to distinguish training members from nonmembers using losses, confidence, logits, or embeddings. |

High retain/test accuracy measures utility. In class-aligned experiments, low deleted-class accuracy indicates suppression of deleted labels. In identity unlearning, forgotten people can still receive correct age predictions from generalizable age features, so **zero forget accuracy is not the goal by itself**. Compare with the retain-only oracle and membership audits.

An AUC near 0.5 indicates limited discrimination by the tested audit. A below-0.5 AUC can still contain a reversed membership signal; the MUFAC notebook also reports directionless AUC, `max(AUC, 1 - AUC)`. Neither low accuracy nor a near-chance audit alone proves complete erasure.

## Results

The following tables reproduce results from the supplied team presentation (slides 9, 13, and 14). They are reported experiment outputs, not results from a new training run performed for this README. Accuracy values are percentages.

### CIFAR-100: class-aligned deletion

| Phase | Metric | Paper SAFER | SAFER replication | Hybrid* |
| --- | --- | --- | --- | --- |
| 1 | Retain `D_tr` | 75.69 ± 0.81 | 75.15 ± 0.24 | 71.64 ± 1.21 |
| 1 | Current forget `D_tf` | 0.00 | 0.00 | 0.00 |
| 2 | Retain `D_tr` | 77.82 ± 0.16 | 75.18 ± 0.46 | 72.95 ± 0.69 |
| 2 | Current forget `D_tf` | 0.00 | 0.00 | 0.00 |
| 2 | Earlier forget `D_tg` | 0.00 | 0.00 | 0.00 |
| 3 | Retain `D_tr` | 77.29 ± 0.61 | 75.70 ± 0.41 | 74.17 ± 0.34 |
| 3 | Current forget `D_tf` | 0.11 ± 0.16 | 0.00 | 0.00 |
| 3 | Earlier forget `D_tg` | 0.00 | 0.00 | 0.00 |

The replication and hybrid retain nonzero utility while suppressing current and historical deleted-class predictions across all three phases. The standalone replication has higher retain accuracy in this table.

*The slide labels the final column **SAFER + DANN**; these exact values appear under **GCGA** in the saved `HYBRID1.ipynb` outputs. The standalone replication and hybrid also use different training-member counts (50,000 versus 40,000), so this table does not isolate the effect of domain alignment or gradient projection. The notebook reports mean ± population standard deviation across three schedules; use its matched control arms for ablations.*

### MUFAC: ISA-SAFER V2 versus original and retrain oracle

| Phase | Model | Retain | Current forget | Earlier forget | Tune | Test |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Original | 70.88 | 70.83 | - | 49.52 | 57.43 |
| 1 | Retrain oracle | 82.87 | 55.00 | - | 50.48 | 57.58 |
| 1 | ISA-SAFER V2 | 84.12 | 40.42 | - | 47.76 | 56.16 |
| 2 | Original | 70.74 | 73.66 | 70.83 | 49.52 | 57.43 |
| 2 | Retrain oracle | 89.17 | 49.11 | 53.75 | 47.28 | 51.35 |
| 2 | ISA-SAFER V2 | 91.41 | 38.84 | 42.50 | 48.08 | 54.73 |
| 3 | Original | 70.42 | 76.65 | 72.20 | 49.52 | 57.43 |
| 3 | Retrain oracle | 71.17 | 48.46 | 51.94 | 49.84 | 56.46 |
| 3 | ISA-SAFER V2 | 99.46 | 41.85 | 44.40 | 46.47 | 56.46 |

ISA-SAFER V2 reduces current- and earlier-cohort age accuracy relative to the original model. Its phase-3 test accuracy matches the oracle at the reported precision. The large retain-to-test gap also shows why retained training accuracy must be considered alongside unseen utility and membership audits. These entries are point results without reported multi-seed uncertainty.

### MUFAC Experiment C: three forget/retain cycles per phase

| Phase | Retain accuracy | Current forget accuracy | Earlier forget accuracy | Test accuracy | n |
| --- | --- | --- | --- | --- | --- |
| 1 | 99.65 ± 0.12 | 58.98 ± 9.72 | - | 63.01 ± 0.28 | 3 |
| 2 | 99.54 ± 0.33 | 60.69 ± 10.96 | 70.59 ± 23.44 | 62.25 ± 0.26 | 2 |
| 3 | 99.14 ± 0.28 | 59.98 ± 2.91 | 75.69 ± 7.06 | 60.03 ± 2.12 | 2 |

The presentation reports near-99% retain accuracy alongside increasing earlier-forget accuracy, interpreted as forgetting reversal. Phases 2 and 3 each include two sequences. This experiment is documented in the presentation; a separate Experiment C implementation is not included in the current repository.

## Limitations and next steps

- **Reproducibility:** archive compatible initial checkpoints, dataset revisions, split manifests, environment details, and complete outputs with each experiment.
- **Matched comparisons:** use identical training members, initialization, precision, and update budgets when isolating the contribution of each hybrid component.
- **Persistent forgetting:** examine each earlier deletion cohort separately across later phases, alongside oracle comparisons and membership audits.
- **Unseen utility:** investigate the MUFAC retain-to-test gap and report balanced accuracy because age groups are imbalanced.
- **Statistical support:** repeat identity-unlearning experiments across seeds and deletion schedules; report uncertainty and audit sample coverage.
- **Notebook execution:** streamline the MUFAC recovery-cell order and checkpoint loading before offering one-click reproduction; add the missing hybrid base-training workflow and Experiment C implementation.

## Team

Ashmith, Chandrakant, Maneesh, Swami, and Varun.

## References

1. Eun-Ju Park, Youjin Shin, and Simon S. Woo. **Robust Continual Unlearning against Knowledge Erosion and Forgetting Reversal.** CVPR Findings, 2026. [Paper in this repository](Papers/Park_Robust_Continual_Unlearning_against_Knowledge_Erosion_and_Forgetting_Reversal_CVPRF_2026_paper.pdf).
2. Nazanin Mohammadi Sepahvand et al. **Selective Unlearning via Representation Erasure Using Domain Adversarial Training.** ICLR, 2025. [Paper in this repository](Papers/ICLR-2025-selective-unlearning-via-representation-erasure-using-domain-adversarial-training-Paper-Conference.pdf).
3. **Continual Machine Unlearning**, team Deep Learning project presentation supplied as a PDF. Source for the project overview, team names, and reported result tables; not included in the repository.
