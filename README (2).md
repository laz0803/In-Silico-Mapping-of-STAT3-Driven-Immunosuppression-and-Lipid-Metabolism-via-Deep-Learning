## STAT3 Spatial Inference Pipeline

Deep-learning pipeline to infer comprehensive spatial molecular signatures (including the 10 Hallmarks of Cancer, STAT3 activity, and lipid-metabolism programs) directly from H&E images by learning from paired Spatial Transcriptomics (ST). The trained model enables virtual spatial mapping across large H&E-only cohorts (e.g., TCGA) for biomarker discovery and clinical validation.

### Key capabilities
- Prepare Visium ST runs into pixel-aligned training targets (supports 2-12 channels: STAT3/LIPID or +10 Hallmarks of Cancer).
- Train U-Net or transfer-learning ResUNet to predict multi-channel spatial maps.
- **Automatic improvements**: Data augmentation, learning rate scheduling, and full validation for better accuracy.
- Evaluate with Pearson correlation (PCC) and RMSE.
- Run whole-slide inference to generate virtual spatial maps.
- Compute proximity of hotspots (e.g., STAT3 vs. immune regions).
- Support downstream survival modeling and clinical analyses.


## Project structure
- `stat3_spatial/`
  - `config.py`: Training configuration dataclass.
  - `data.py`: Dataset and dataloaders for H&E ↔ ST tiles.
  - `models/unet.py`: Baseline U-Net for dense regression.
  - `models/resunet.py`: ResUNet with ResNet encoders and ImageNet weights.
  - `train.py`: Trainer with AMP, AdamW, checkpoints and validation metrics.
  - `inference.py`: Slide tiling and overlap-averaged prediction assembly.
  - `evaluation.py`: PCC/RMSE metrics (NumPy and torch variants).
  - `prep.py`: Visium-to-target rasterization and metadata building.
  - `segmentation.py`: Simple tissue/nuclei masks for QC.
  - `spatial.py`: Hotspot proximity summaries using distance transforms.
  - `validation.py`: Targeted IHC/IF validation utilities (pSTAT3, CPT1B).
  - `features.py`: Spatial feature extraction for prognosis/biology.
- `run_pipeline.py`: CLI entry points for assemble_visium/prepare_visium/prepare_visium_batch/train/predict/evaluate/proximity/validate_stain/features.
- `predict_test.py`: Batch inference script for test sets with optional PNG visualization.
- `predict_test_12ch.py`: 12-channel model inference with enhanced visualization.
- `evaluate_2ch.py`, `evaluate_12ch.py`: Model accuracy evaluation scripts.
- `train_improved.sh`, `train_improved_12ch.sh`: Improved training scripts with data augmentation and better settings.
- `check_target_channels.py`: Utility to verify target channel counts.
- `requirements.txt`: Python dependencies.
- `install.sh`: Setup script for environment and optional dataset downloads.


## Installation

### Prerequisites
- Conda (Anaconda/Miniconda).
- Optional: NVIDIA GPU + drivers/CUDA for accelerated training.

### One-liner setup
```bash
bash /Users/chaos/Documents/lawerence/install.sh \
  --env lawerence \
  --data-dir /Users/chaos/Documents/lawerence/data \
  --datasets squidpy
```

- Installs Python dependencies from `requirements.txt` into conda env `lawerence`.
- Downloads Squidpy Visium example datasets to verify the pipeline.
- To support TCGA download via GDC:
```bash
bash /Users/chaos/Documents/lawerence/install.sh \
  --env lawerence \
  --data-dir /Users/chaos/Documents/lawerence/data \
  --datasets tcga \
  --gdc-manifest /path/to/gdc_manifest.txt \
  --install-gdc-client
```

SVS/WSI note
- For `.svs` and similar whole-slide formats, install OpenSlide:
  - Using the installer: add `--with-openslide` to `install.sh`
  - Or manually: `conda install -c conda-forge openslide openslide-python`

Notes on TCGA
- TCGA offers large H&E cohorts and clinical outcomes ideal for downstream validation and prognosis modeling (Phase 3). See the NCI CCG overview: [TCGA overview (NCI CCG)](https://www.cancer.gov/ccg/research/genome-sequencing/tcga).


## Phase 1: Setup and Training Data

### Data curation
- Recommended for paired H&E + ST (training/validation): 10x Genomics Visium tumor datasets, HTAN Visium cohorts, and ST datasets from GEO.
- Use TCGA for large H&E-only cohorts and clinical outcomes (downstream validation and prognosis).

Typical Visium run contains:
- `filtered_feature_bc_matrix.h5` or `filtered_feature_bc_matrix/`
- `spatial/tissue_hires_image.png`
- `spatial/scalefactors_json.json`
- `spatial/tissue_positions_list.csv` (or `tissue_positions.csv` depending on version)

### Prepare targets from Visium

#### Single sample
Generate pixel-aligned target maps from a Visium run and append an entry into `metadata.csv`:

**Basic (2 channels: STAT3 + LIPID):**
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py prepare_visium \
  --visium_dir /data/visium/sample1 \
  --metadata_csv /Users/chaos/Documents/lawerence/data/metadata.csv \
  --out_image_dir /Users/chaos/Documents/lawerence/data/he_images \
  --out_target_dir /Users/chaos/Documents/lawerence/data/targets \
  # optional overrides:
  # --stat3_genes_file /path/to/stat3_genes.txt \
  # --lipid_genes_file /path/to/lipid_genes.txt
```

**Extended (12 channels: STAT3 + LIPID + 10 Hallmarks of Cancer):**
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py prepare_visium \
  --visium_dir /data/visium/sample1 \
  --metadata_csv /Users/chaos/Documents/lawerence/data/metadata.csv \
  --out_image_dir /Users/chaos/Documents/lawerence/data/he_images \
  --out_target_dir /Users/chaos/Documents/lawerence/data/targets \
  --hallmark_genes_file /path/to/hallmarks_dir \
  # optional: --stat3_genes_file, --lipid_genes_file
```
The `--hallmark_genes_file` should point to a directory containing gene list files named:
- `Activating_Invasion.txt`
- `Angiogenesis.txt`
- `Apical_Junctions.txt`
- `Evading_Growth_Suppressors.txt`
- `Genome_Instability.txt`
- `Immune_Destruction.txt`
- `KRAS_Signaling.txt`
- `M_Phase_Checkpoint.txt`
- `Sustained_Proliferation.txt`
- `T_Cell_Activity.txt`

#### Batch processing
Process all Visium runs under a root directory:
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py prepare_visium_batch \
  --visium_root /Users/chaos/Documents/lawerence/data/visium \
  --metadata_csv /Users/chaos/Documents/lawerence/data/metadata.csv \
  --out_image_dir /Users/chaos/Documents/lawerence/data/he_images \
  --out_target_dir /Users/chaos/Documents/lawerence/data/targets
```

#### Assemble from raw GSE files
If you have raw GEO files (e.g., `GSMxxx_SPx_spatial/` folders and companion `*_matrix.mtx`, `*_barcodes.tsv`, `*_features.tsv`), assemble them into standard Visium directories:
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py assemble_visium \
  --raw_base /Users/chaos/Documents/lawerence/GSE211956_RAW \
  --out_dir /Users/chaos/Documents/lawerence/data/visium
```
This automatically handles compressed files (`.gz`) and creates the expected `filtered_feature_bc_matrix/` and `spatial/` structure.

What this does
- Loads the Visium run and its hires H&E image.
- Computes spot-level signatures:
  - **Default (2 channels)**: `STAT3_score`, `LIPID_score`
  - **Extended (12 channels)**: Above + 10 Hallmarks of Cancer:
    - `Activating_Invasion`, `Angiogenesis`, `Apical_Junctions`, `Evading_Growth_Suppressors`, `Genome_Instability`, `Immune_Destruction`, `KRAS_Signaling`, `M_Phase_Checkpoint`, `Sustained_Proliferation`, `T_Cell_Activity`
- Rasterizes spot scores into per-pixel H×W×C targets (C=2 or 12), aligned to the hires image.
- Saves the H&E image and target `.npy`, then appends a row to `metadata.csv`.

Metadata format
- `metadata.csv` rows must contain:
  - `sample_id`: unique sample name
  - `image_path`: H&E image path (aligned to Visium hires)
  - `target_path`: path to target map `.npy` of shape H×W×C (C=2 by default, or C=12 with hallmarks)

Optional QC and segmentation
- `stat3_spatial/segmentation.py` provides simple tissue/nuclei masks for QC and tile filtering.


## Phase 2: Deep Learning Implementation

### Train the model

**Basic training (2 channels: STAT3 + LIPID):**

*Option A: Quick training (20 epochs)*
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py train \
  --metadata_csv /Users/chaos/Documents/lawerence/data/metadata.csv \
  --output_dir /Users/chaos/Documents/lawerence/output \
  --target_names STAT3_score,LIPID_score \
  --model_name unet \
  --batch_size 8 --epochs 20
  # CPU-only tip: add --no_amp
```

*Option B: Improved training (50 epochs, data augmentation, LR scheduling) - RECOMMENDED*
```bash
bash /Users/chaos/Documents/lawerence/train_improved.sh
```

**Extended training (12 channels: STAT3 + LIPID + 10 Hallmarks):**

*Option A: Basic training (20 epochs)*
```bash
# Use a separate output directory for 12-channel models
python /Users/chaos/Documents/lawerence/run_pipeline.py train \
  --metadata_csv /Users/chaos/Documents/lawerence/data/metadata.csv \
  --output_dir /Users/chaos/Documents/lawerence/output_12ch \
  --target_names STAT3_score,LIPID_score,Activating_Invasion,Angiogenesis,Apical_Junctions,Evading_Growth_Suppressors,Genome_Instability,Immune_Destruction,KRAS_Signaling,M_Phase_Checkpoint,Sustained_Proliferation,T_Cell_Activity \
  --model_name resunet --encoder_name resnet34 \
  --best_metric val_pcc_mean \
  --batch_size 8 --epochs 20
  # CPU-only tip: add --no_amp
```

*Option B: Improved training (50 epochs, data augmentation, LR scheduling) - RECOMMENDED*
```bash
bash /Users/chaos/Documents/lawerence/train_improved_12ch.sh
```

**Features of improved training script:**
- **Automatic data validation**: Verifies all target files have 12 channels before training
- **Data augmentation**: Random flips and rotations applied automatically
- **Learning rate scheduling**: `ReduceLROnPlateau` reduces LR when validation plateaus
- **Extended training**: 50 epochs with lower learning rate (5e-4) for better convergence
- **Checkpointing**: Saves checkpoints every 5 epochs
- **Output directory**: `output_12ch_improved` (separate from basic training)

**Note**: Use different `--output_dir` for 2-channel vs 12-channel models to avoid confusion (e.g., `output_2ch` vs `output_12ch`). The improved scripts use `output_improved` and `output_12ch_improved` respectively.

Key training options
- `--model_name {unet,resunet}`: choose baseline or ResNet-encoder variant.
- `--encoder_name`: resnet18/resnet34/resnet50 (when `resunet`).
- `--no_pretrained`: disable ImageNet initialization.
- `--freeze_encoder`: freeze encoder for stability on small datasets.
- `--best_metric {val_loss,val_pcc_mean,val_rmse}`: checkpoint selection criterion.
- `--tile_size`,`--tile_stride`: control patching and overlap.
- `--use_tissue_mask`, `--tissue_mask_threshold`: filter background tiles using a tissue mask.
- CPU-only training: add `--no_amp` to disable CUDA AMP warnings.

**Training improvements (automatically applied)**:
- **Data augmentation**: Random flips and rotations (90°/180°/270°) are applied to training data to increase effective dataset size.
- **Learning rate scheduling**: `ReduceLROnPlateau` automatically reduces learning rate when validation loss plateaus.
- **Full validation**: Complete validation set is used for accurate model selection (not just 3 batches).
- **Channel flexibility**: If target data has more channels than specified (e.g., 12-channel data for 2-channel training), only the first N channels are used automatically.

Outputs
- Best checkpoint at `output/best.pt` and periodic epoch checkpoints.
- Training logs (printed): train/val loss, PCC, RMSE, learning rate (when scheduler adjusts it).
- **Note**: Training automatically applies data augmentation, learning rate scheduling, and uses full validation set for accurate model selection.

#### Resume training from a checkpoint
You can continue training from a specific checkpoint (restores model weights; optimizer/scaler if available):
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py train \
  --metadata_csv /Users/chaos/Documents/lawerence/data/metadata.csv \
  --output_dir /Users/chaos/Documents/lawerence/output_resume \
  --target_names STAT3_score,LIPID_score \
  --model_name resunet --encoder_name resnet34 \
  --resume_from /Users/chaos/Documents/lawerence/output/checkpoint_epoch_10.pt \
  --epochs 10 --checkpoint_every_n_epochs 5
```
Notes:
- `best.pt` and `checkpoint_epoch_*.pt` created by this repo include the model state and, for new runs, optimizer/scaler states. If resuming from an older checkpoint that only contains the model, the code will still resume weights and start optimizing from there.

#### Split checkpoints into GitHub-friendly parts
Use the helper to split large checkpoints into ~95MB chunks (under GitHub’s 100MB limit), and reassemble later.
```bash
# Split
python /Users/chaos/Documents/lawerence/tools/checkpoint_chunks.py split \
  --file /Users/chaos/Documents/lawerence/output_full/best.pt \
  --out_dir /Users/chaos/Documents/lawerence/output_full/chunks \
  --chunk_mb 95

# Reassemble
python /Users/chaos/Documents/lawerence/tools/checkpoint_chunks.py join \
  --parts_glob "/Users/chaos/Documents/lawerence/output_full/chunks/best.pt.part*" \
  --out_file /Users/chaos/Documents/lawerence/output_full/best.pt
```
Tip: Commit only the parts directory; avoid committing single files >100MB unless using Git LFS.


### Evaluate predictions
Compare a model prediction against ground truth (H×W×C arrays):
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py evaluate \
  --pred_map /path/to/pred.npy \
  --truth_map /path/to/target.npy
```
Reports channel-wise PCC and RMSE.


### Inference (virtual spatial maps)

#### Single image
Run on an H&E image to produce an H×W×C prediction (C=2 or 12 depending on training):
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py predict \
  --image_path /path/to/slide.png \
  --checkpoint /Users/chaos/Documents/lawerence/output/best.pt \
  --out_path /path/to/pred_map.npy \
  # optionally: --device cuda|cpu|mps \
  # optionally (for SVS/WSI): --use_openslide
```

#### Batch inference on test set
Use `predict_test.py` to process a directory of images or a single image:
```bash
# Directory of images
python /Users/chaos/Documents/lawerence/predict_test.py \
  --input /Users/chaos/Documents/lawerence/data/he_images \
  --checkpoint /Users/chaos/Documents/lawerence/output_full/best.pt \
  --out_dir /Users/chaos/Documents/lawerence/data/preds \
  --tile_size 256 --tile_stride 128 --batch_size 8 \
  --save_png

# Single image
python /Users/chaos/Documents/lawerence/predict_test.py \
  --input /path/to/slide.png \
  --checkpoint /Users/chaos/Documents/lawerence/output_full/best.pt \
  --out_dir /Users/chaos/Documents/lawerence/data/preds \
  --save_png
```

Notes
- The pipeline uses sliding windows and overlap-averaging.
- Outputs are continuous-valued per-pixel maps for each target channel (2 or 12 channels).
- `predict_test.py` saves both `.npy` arrays and optional PNG visualizations.
- The number of output channels matches the `--target_names` used during training.


### H&E image scoring tool (single image → score + explanation)

Upload one H&E image to get **STAT3_score**, **LIPID_score**, and a short explanation. The default model is **2ch_improved**.

**1. Command line (CLI)**  
From the project root:

```bash
# Score a single image; results are printed to the terminal
python tools/score_image.py /path/to/your/image.jpg

# Write results to a JSON file
python tools/score_image.py /path/to/image.png --out output/result.json

# Use a specific checkpoint and aggregation
python tools/score_image.py /path/to/image.jpg --checkpoint output/finetuned_2ch_gse_and_validation/last.pt --agg median
```

**2. Web upload interface**  
From the project root (install Gradio first):

```bash
pip install gradio
python tools/score_image_app.py
```

Open the URL shown in the terminal (e.g. http://127.0.0.1:7860) in your browser, upload an image, and click the button to get the scores and explanation.

**Output**
- **STAT3_score**: Predicted strength of STAT3 pathway / transcriptomic signal; higher values indicate stronger STAT3-related signal in the region.
- **LIPID_score**: Predicted strength of lipid-metabolism-related signal.
- **Explanation**: Short description of what the scores mean and how they relate to the validation set (e.g. WP vs Veh).

Default model path: `models/2ch_improved/best.pt` (if missing, it is assembled automatically from `best.pt.part*`).


## Phase 3: Clinical Impact and Validation

### Apply to H&E-only cohorts (e.g., TCGA)
- Use the trained model to infer spatial maps across TCGA WSIs for a given cancer type.
- Aggregate per-slide features (e.g., means/quantiles/hotspot metrics) for downstream analysis.
- TCGA overview and GDC access: [TCGA overview (NCI CCG)](https://www.cancer.gov/ccg/research/genome-sequencing/tcga).

### Proximity analysis
Measure proximity between hotspots of two maps/channels (e.g., STAT3 vs. immune-like map). **Important**: Specify the correct channel index (0-11) based on the target name order used in training.

**Example (2-channel model):**
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py proximity \
  --map_a /path/to/pred_map.npy --channel_a 0 --thresh_a 1.0 \
  --map_b /path/to/pred_map.npy --channel_b 1 --thresh_b 1.0
```

**Example (12-channel model: STAT3 vs. Immune_Destruction):**
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py proximity \
  --map_a /path/to/pred_map.npy --channel_a 0 --thresh_a 1.0  # STAT3_score (channel 0) \
  --map_b /path/to/pred_map.npy --channel_b 7 --thresh_b 1.0  # Immune_Destruction (channel 7)
```

Channel mapping for 12-channel model:
- 0: STAT3_score
- 1: LIPID_score
- 2: Activating_Invasion
- 3: Angiogenesis
- 4: Apical_Junctions
- 5: Evading_Growth_Suppressors
- 6: Genome_Instability
- 7: Immune_Destruction
- 8: KRAS_Signaling
- 9: M_Phase_Checkpoint
- 10: Sustained_Proliferation
- 11: T_Cell_Activity

Returns summary statistics (mean/median/p10/p90) of nearest distances.

### Survival analysis (example)
```python
import numpy as np, pandas as pd
from stat3_spatial.survival import fit_cox_model

pred = np.load("/data/tcga/preds/TCGA_OV_slide_pred.npy")  # H×W×C (C=2 or 12)
features = {
  "STAT3_mean": float(np.nanmean(pred[...,0])),
  "LIPID_mean": float(np.nanmean(pred[...,1])),
  # For 12-channel models, add features from remaining channels:
  # "Immune_Destruction_mean": float(np.nanmean(pred[...,7])),
  # "Angiogenesis_mean": float(np.nanmean(pred[...,3])),
  # ... etc
  "duration":  time_to_event,   # fill from TCGA clinical
  "event":     event_indicator, # fill from TCGA clinical
}
df = pd.DataFrame([features])
cox = fit_cox_model(df, durations_col="duration", event_col="event")
print(cox.summary)
```

### Targeted validation with IHC/IF (collaboration extension)
- Validate predicted STAT3 or lipid enzyme (e.g., CPT1B) against low-plex IHC (DAB) or IF on 3–5 archived slides.
- Command (IHC DAB example, validating STAT3 channel 0):
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py validate_stain \
  --pred_map /Users/chaos/Documents/lawerence/data/preds/slide_pred.npy \
  --stain_image /path/to/pSTAT3_IHC.png \
  --channel 0 \
  --stain_type IHC_DAB \
  --thresh_pred 1.0 --thresh_stain 0.5 \
  --out_json /Users/chaos/Documents/lawerence/output/validation_pstat3.json
```
- IF example (CPT1B in green channel, validating lipid channel 1):
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py validate_stain \
  --pred_map /Users/chaos/Documents/lawerence/data/preds/slide_pred.npy \
  --stain_image /path/to/CPT1B_IF.png \
  --channel 1 \
  --stain_type IF --if_channel 1 \
  --thresh_pred 1.0 --thresh_stain 0.5 \
  --out_json /Users/chaos/Documents/lawerence/output/validation_cpt1b.json
```
Outputs include PCC/RMSE and optional Dice/F1 if thresholds are provided.

### Biological interpretation and deployment
- Summarize spatial signatures for biomarker discovery and survival models:
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py features \
  --map_path /Users/chaos/Documents/lawerence/data/preds/slide_pred.npy \
  --channel 0 \
  --threshold 1.0 \
  --out_json /Users/chaos/Documents/lawerence/output/feat_stat3.json
```
- The entire pipeline is open-source and can be deployed internally for future research to expand computational capacity.


## Tips and best practices
- Start with ResUNet + ImageNet weights for faster convergence and robustness.
- Ensure Visium targets are precisely aligned to the hires H&E image (scalefactors).
- Consider z-scoring per-channel target maps for stable regression.
- Use tissue masks to avoid background tiles during training.
- Evaluate with both PCC and RMSE; select checkpoints by `--best_metric`.
- **For small datasets (8-20 samples)**: Use improved training scripts (`train_improved.sh` or `train_improved_12ch.sh`) with 50+ epochs, lower learning rate (5e-4), and automatic data augmentation.
- **Data augmentation**: Automatically applied during training (flips, rotations) to increase effective dataset size.
- **Learning rate scheduling**: Automatically reduces learning rate when validation loss plateaus for better convergence.


## Performance and Accuracy

### Current Performance (Baseline)
- **2-channel model**: PCC ≈ 0.09, RMSE ≈ 1.00
- **12-channel model**: PCC ≈ 0.14, RMSE ≈ 0.99

### Automatic Training Improvements
The pipeline automatically applies several improvements for better accuracy:
1. **Data augmentation**: Random flips and rotations increase effective dataset size
2. **Learning rate scheduling**: Automatically reduces LR when validation plateaus
3. **Full validation**: Uses complete validation set (not just a subset)
4. **Channel flexibility**: Can use 12-channel data for 2-channel training (uses first 2 channels)

### Recommended Settings for Small Datasets
- **Epochs**: 50+ (instead of 20) - use `train_improved.sh` or `train_improved_12ch.sh`
- **Learning rate**: 5e-4 (instead of 1e-3)
- **Data augmentation**: Automatically enabled
- **Data validation**: The improved 12-channel script (`train_improved_12ch.sh`) automatically verifies target channel counts before training

### Expected Improvements
- **2-channel model**: PCC 0.15-0.25 (from 0.09) - **+70% to +180% improvement**
- **12-channel model**: PCC 0.20-0.30 (from 0.14) - **+40% to +110% improvement**

### Evaluation Commands
```bash
# Evaluate 2-channel model
python /Users/chaos/Documents/lawerence/evaluate_2ch.py \
  --metadata_csv /Users/chaos/Documents/lawerence/data/metadata.csv \
  --checkpoint /Users/chaos/Documents/lawerence/output_improved/best.pt \
  --out_json /Users/chaos/Documents/lawerence/output_improved/evaluation_results.json

# Evaluate 12-channel model
python /Users/chaos/Documents/lawerence/evaluate_12ch.py \
  --metadata_csv /Users/chaos/Documents/lawerence/data/metadata.csv \
  --checkpoint /Users/chaos/Documents/lawerence/output_12ch_improved/best.pt \
  --out_json /Users/chaos/Documents/lawerence/output_12ch_improved/evaluation_results.json
```

## References and acknowledgements
- TCGA overview and access (NCI CCG): [https://www.cancer.gov/ccg/research/genome-sequencing/tcga](https://www.cancer.gov/ccg/research/genome-sequencing/tcga)
- 10x Genomics Visium Spatial Gene Expression datasets.
- Squidpy and Scanpy for spatial/single-cell analysis and dataset utilities.


## License
This repository contains research code and is provided as-is for academic use. Verify licenses of datasets and dependencies before redistribution or commercial use.


## Quick start: run the whole pipeline end-to-end

```bash
# 0) Install deps and download example datasets (optional)
bash /Users/chaos/Documents/lawerence/install.sh \
  --env lawerence \
  --data-dir /Users/chaos/Documents/lawerence/data \
  --datasets squidpy \
  --verify

# 1) Prepare training data from your Visium runs (repeat for many samples)
# Expect a Visium run directory structure with spatial/ and matrix files.
for d in /data/visium/*; do
  python /Users/chaos/Documents/lawerence/run_pipeline.py prepare_visium \
    --visium_dir "${d}" \
    --metadata_csv /Users/chaos/Documents/lawerence/data/metadata.csv \
    --out_image_dir /Users/chaos/Documents/lawerence/data/he_images \
    --out_target_dir /Users/chaos/Documents/lawerence/data/targets
done

# 2) Train the model (ResUNet with ImageNet initialization recommended)

# Option A: Quick training (20 epochs, basic settings)
# For 2-channel model:
python /Users/chaos/Documents/lawerence/run_pipeline.py train \
  --metadata_csv /Users/chaos/Documents/lawerence/data/metadata.csv \
  --output_dir /Users/chaos/Documents/lawerence/output \
  --target_names STAT3_score,LIPID_score \
  --model_name resunet --encoder_name resnet34 \
  --best_metric val_pcc_mean --use_tissue_mask --tissue_mask_threshold 0.2 \
  --batch_size 8 --epochs 20

# Option B: Improved training (50 epochs, data augmentation, LR scheduling) - RECOMMENDED
# For 2-channel model:
bash /Users/chaos/Documents/lawerence/train_improved.sh

# For 12-channel model (extended):
bash /Users/chaos/Documents/lawerence/train_improved_12ch.sh

# Or manually with improved settings:
python /Users/chaos/Documents/lawerence/run_pipeline.py train \
  --metadata_csv /Users/chaos/Documents/lawerence/data/metadata.csv \
  --output_dir /Users/chaos/Documents/lawerence/output_improved \
  --target_names STAT3_score,LIPID_score \
  --model_name resunet --encoder_name resnet34 \
  --best_metric val_pcc_mean --use_tissue_mask --tissue_mask_threshold 0.2 \
  --batch_size 8 --epochs 50 --learning_rate 5e-4

# 3) Predict a virtual spatial map on an H&E image (e.g., a TCGA slide or held-out sample)
python /Users/chaos/Documents/lawerence/run_pipeline.py predict \
  --image_path /path/to/slide.png \
  --checkpoint /Users/chaos/Documents/lawerence/output/best.pt \
  --out_path /Users/chaos/Documents/lawerence/data/preds/slide_pred.npy \
  --tile_size 256 --tile_stride 128 \
  # optionally: --use_openslide --device cuda

# 4) Evaluate prediction vs. ground truth (if you have a target map)
python /Users/chaos/Documents/lawerence/run_pipeline.py evaluate \
  --pred_map /Users/chaos/Documents/lawerence/data/preds/slide_pred.npy \
  --truth_map /Users/chaos/Documents/lawerence/data/targets/slide_target.npy

# 5) Proximity analysis (e.g., STAT3 hotspots vs. immune-like map)
# For 2-channel: STAT3 (0) vs. LIPID (1)
python /Users/chaos/Documents/lawerence/run_pipeline.py proximity \
  --map_a /Users/chaos/Documents/lawerence/data/preds/slide_pred.npy --channel_a 0 --thresh_a 1.0 \
  --map_b /Users/chaos/Documents/lawerence/data/preds/slide_pred.npy --channel_b 1 --thresh_b 1.0

# For 12-channel: STAT3 (0) vs. Immune_Destruction (7)
python /Users/chaos/Documents/lawerence/run_pipeline.py proximity \
  --map_a /Users/chaos/Documents/lawerence/data/preds/slide_pred_12ch.npy --channel_a 0 --thresh_a 1.0 \
  --map_b /Users/chaos/Documents/lawerence/data/preds/slide_pred_12ch.npy --channel_b 7 --thresh_b 1.0
```

## Troubleshooting

FileNotFoundError: metadata.csv not found
```text
FileNotFoundError: ... '/Users/chaos/Documents/lawerence/data/metadata.csv'
```
Create it by pairing H&E images with target maps (matching basenames):
```bash
python - <<'PY'
import os, glob, pandas as pd
root = "/Users/chaos/Documents/lawerence/data"
he_dir = os.path.join(root, "he_images")
tg_dir = os.path.join(root, "targets")
recs = []
for he in sorted(glob.glob(os.path.join(he_dir, "*"))):
    base = os.path.splitext(os.path.basename(he))[0]
    tg = os.path.join(tg_dir, f"{base}.npy")
    if os.path.exists(tg):
        recs.append({"sample_id": base, "image_path": he, "target_path": tg})
pd.DataFrame(recs).to_csv(os.path.join(root, "metadata.csv"), index=False)
print("Wrote", os.path.join(root, "metadata.csv"), "rows:", len(recs))
PY
```

AMP/CUDA warning on CPU-only
```text
torch.cuda.amp.GradScaler is enabled, but CUDA is not available. Disabling.
```
Add `--no_amp` to the `train` command.

OpenSlide errors for SVS/WSI
- Install OpenSlide via the installer flag: `--with-openslide`
- Or: `conda install -c conda-forge openslide openslide-python`
- Then add `--use_openslide` to `predict`.

### Using GSE211956 RAW Visium data (English walkthrough)

If you have extracted the GEO GSE211956 archives into `GSE211956_RAW`, you can assemble standard 10x Visium directories, convert them into pixel-aligned training targets, and train the model as follows.

1) Assemble standard Visium runs (per sample)
- Expected inputs after extraction:
  - `GSE211956_RAW/GSMxxx_SPx_spatial/spatial/...` (images, positions, scalefactors)
  - `GSE211956_RAW/GSMxxx_SPx_matrix.mtx(.gz)`, `..._barcodes.tsv(.gz)`, `..._features.tsv(.gz)`

```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py assemble_visium \
  --raw_base /Users/chaos/Documents/lawerence/GSE211956_RAW \
  --out_dir /Users/chaos/Documents/lawerence/data/visium
```
This automatically handles compressed files and creates the expected directory structure.

2) Convert Visium runs into H&E images and target maps; append to `metadata.csv`

**For 2-channel model:**
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py prepare_visium_batch \
  --visium_root /Users/chaos/Documents/lawerence/data/visium \
  --metadata_csv /Users/chaos/Documents/lawerence/data/metadata.csv \
  --out_image_dir /Users/chaos/Documents/lawerence/data/he_images \
  --out_target_dir /Users/chaos/Documents/lawerence/data/targets
```

**For 12-channel model:**
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py prepare_visium_batch \
  --visium_root /Users/chaos/Documents/lawerence/data/visium \
  --metadata_csv /Users/chaos/Documents/lawerence/data/metadata.csv \
  --out_image_dir /Users/chaos/Documents/lawerence/data/he_images \
  --out_target_dir /Users/chaos/Documents/lawerence/data/targets \
  --hallmark_genes_file /path/to/hallmarks_dir
```

3) Train on the prepared dataset

**For 2-channel model:**
```bash
python /Users/chaos/Documents/lawerence/run_pipeline.py train \
  --metadata_csv /Users/chaos/Documents/lawerence/data/metadata.csv \
  --output_dir /Users/chaos/Documents/lawerence/output \
  --target_names STAT3_score,LIPID_score \
  --model_name resunet --encoder_name resnet34 \
  --use_tissue_mask --tissue_mask_threshold 0.2 \
  --batch_size 8 --epochs 20
```

**For 12-channel model (improved training recommended):**
```bash
# Option A: Quick training (20 epochs)
python /Users/chaos/Documents/lawerence/run_pipeline.py train \
  --metadata_csv /Users/chaos/Documents/lawerence/data/metadata.csv \
  --output_dir /Users/chaos/Documents/lawerence/output_12ch \
  --target_names STAT3_score,LIPID_score,Activating_Invasion,Angiogenesis,Apical_Junctions,Evading_Growth_Suppressors,Genome_Instability,Immune_Destruction,KRAS_Signaling,M_Phase_Checkpoint,Sustained_Proliferation,T_Cell_Activity \
  --model_name resunet --encoder_name resnet34 \
  --use_tissue_mask --tissue_mask_threshold 0.2 \
  --batch_size 8 --epochs 20

# Option B: Improved training (50 epochs, data augmentation, LR scheduling) - RECOMMENDED
bash /Users/chaos/Documents/lawerence/train_improved_12ch.sh
# This script automatically:
# - Validates that all target files have 12 channels
# - Applies data augmentation (flips, rotations)
# - Uses learning rate scheduling
# - Saves to output_12ch_improved/
```

Notes for Mac (Apple Silicon)
- Training uses MPS by default if available. For CPU-only runs, add `--no_amp`.
- You can reduce runtime by increasing `--tile_stride`, using `--encoder_name resnet18`, and lowering `--epochs`.


