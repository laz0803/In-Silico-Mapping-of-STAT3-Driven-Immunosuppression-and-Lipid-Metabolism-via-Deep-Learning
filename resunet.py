from typing import List, Tuple
import torch
import torch.nn as nn
import torchvision.models as tvm


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            ConvBNReLU(in_channels // 2 + skip_channels, out_channels),
            ConvBNReLU(out_channels, out_channels),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        diff_y = skip.size()[2] - x.size()[2]
        diff_x = skip.size()[3] - x.size()[3]
        x = nn.functional.pad(
            x,
            [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
        )
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class ResUNet(nn.Module):
    def __init__(
        self,
        out_channels: int,
        encoder_name: str = "resnet34",
        use_pretrained: bool = True,
        freeze_encoder: bool = False,
    ):
        super().__init__()
        if encoder_name == "resnet34":
            enc = tvm.resnet34(
                weights=tvm.ResNet34_Weights.DEFAULT if use_pretrained else None
            )
            enc_channels = [64, 64, 128, 256, 512]
        else:
            raise ValueError(f"Unsupported encoder_name: {encoder_name}")

        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)
        self.pool = enc.maxpool
        self.layer1 = enc.layer1
        self.layer2 = enc.layer2
        self.layer3 = enc.layer3
        self.layer4 = enc.layer4

        if freeze_encoder:
            for p in self.parameters():
                p.requires_grad = False

        c1, c2, c3, c4, c5 = enc_channels
        self.up1 = UpBlock(c5, c4, c4)
        self.up2 = UpBlock(c4, c3, c3)
        self.up3 = UpBlock(c3, c2, c2)
        self.up4 = UpBlock(c2, c1, c1)
        self.outc = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.stem(x)
        x1 = self.layer1(self.pool(x0))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        x = self.up4(x, x0)
        return self.outc(x)
```[cite: 2, 3]

---

### `prep.py`
```python
import math
import numpy as np
from PIL import Image

# Target list matching the 12 oncogenic hallmarks modeled
TARGET_NAMES = [
    "STAT3_score",
    "LIPID_score",
    "Activating_Invasion",
    "Angiogenesis",
    "Apical_Junctions",
    "Evading_Growth_Suppressors",
    "Genome_Instability",
    "Immune_Destruction",
    "KRAS_Signaling",
    "M_Phase_Checkpoint",
    "Sustained_Proliferation",
    "T_Cell_Activity",
]


def rasterize_targets_from_visium(
    adata,
    out_image_path: str,
    out_target_path: str,
    global_means: list = None,
    global_stds: list = None,
):
    """Transforms sparse 10x Visium spots into dense, pixel-aligned continuous maps
    using hardware-calibrated Nadaraya-Watson Gaussian kernel smoothing."""
    sample = list(adata.uns["spatial"].keys())[0]
    spatial_meta = adata.uns["spatial"][sample]
    img_hires = spatial_meta["images"]["hires"]
    scales = spatial_meta["scalefactors"]

    # Mathematical derivation of sigma based on physical hardware specs:
    # Visium spots have a 55 um diameter and 100 um pitch; decay to 0.5 at 50 um midpoint.
    scale = float(scales["tissue_hires_scalef"])
    diam_fullres = float(scales["spot_diameter_fullres"])
    diam_hires = diam_fullres * scale

    sigma_um = 50.0 / np.sqrt(2 * np.log(2))  # approx 42.466 um
    pixels_per_um_hires = diam_hires / 55.0
    sigma = sigma_um * pixels_per_um_hires

    img_u8 = (img_hires * 255).astype(np.uint8)
    Image.fromarray(img_u8).save(out_image_path)

    # Extract aligned coordinates
    xy = adata.obsm["spatial"] * scale

    # Extract multi-channel molecular signatures dynamically
    c_count = len(TARGET_NAMES)
    pathway_vals = np.stack([adata.obs[name].to_numpy() for name in TARGET_NAMES], axis=-1)

    h_dim, w_dim, _ = img_u8.shape
    target_sum = np.zeros((h_dim, w_dim, c_count), dtype=np.float32)
    target_weight = np.zeros((h_dim, w_dim, 1), dtype=np.float32)

    # Pre-compute local Gaussian kernel bounding box (4 sigma covers ~99.99% of tail)
    box_radius = int(np.ceil(4 * sigma))
    y_grid, x_grid = np.ogrid[-box_radius : box_radius + 1, -box_radius : box_radius + 1]
    kernel_2d = np.exp(-(x_grid**2 + y_grid**2) / (2 * sigma**2))

    # Kernel smoothing via bounded localized projections
    for idx, (x, y) in enumerate(xy):
        x_int, y_int = int(round(x)), int(round(y))
        vals = pathway_vals[idx]  # shape (C,)

        y_min = max(0, y_int - box_radius)
        y_max = min(h_dim, y_int + box_radius + 1)
        x_min = max(0, x_int - box_radius)
        x_max = min(w_dim, x_int + box_radius + 1)

        k_y_min = box_radius - (y_int - y_min)
        k_y_max = box_radius + (y_max - y_int)
        k_x_min = box_radius - (x_int - x_min)
        k_x_max = box_radius + (x_max - x_int)

        local_kernel = kernel_2d[k_y_min:k_y_max, k_x_min:k_x_max]
        for c in range(c_count):
            target_sum[y_min:y_max, x_min:x_max, c] += local_kernel * vals[c]
        target_weight[y_min:y_max, x_min:x_max, 0] += local_kernel

    # Normalized Weighted Average
    target_weight[target_weight == 0] = 1.0
    target = target_sum / target_weight

    # Global Z-score normalization to preserve inter-patient biological variance
    if global_means is not None and global_stds is not None:
        for c in range(c_count):
            target[..., c] = (target[..., c] - global_means[c]) / (global_stds[c] + 1e-6)

    np.save(out_target_path, target)
    return out_image_path, out_target_path
```[cite: 2, 4, 5]

---

### `train.py`
```python
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import ToTensor
from PIL import Image
from torch import amp
from resunet import ResUNet


class VisiumDataset(Dataset):
    """Standard Dataset wrapper.
    Patient-level splitting is enforced upstream by grouping WSI paths
    via their parent 'patient_id' directory before passing to this Dataset,
    ensuring zero biological overlap across dataloaders.
    """

    def __init__(self, image_paths, target_paths, transform=None):
        self.image_paths = image_paths
        self.target_paths = target_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = ToTensor()(Image.open(self.image_paths[idx]).convert("RGB"))
        target = torch.from_numpy(np.load(self.target_paths[idx])).permute(2, 0, 1).float()

        if self.transform:
            image, target = self.transform(image, target)
        return {"image": image, "target": target}


class Trainer:
    def __init__(self, config, train_loader, val_loader):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.model = ResUNet(
            out_channels=len(config.target_names),
            encoder_name=config.encoder_name,
        ).to(self.device)
        self.criterion = nn.MSELoss(reduction="none")

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.1, patience=5
        )
        use_amp = config.mixed_precision and self.device.type == "cuda"
        self.autocast_kwargs = {"device_type": "cuda", "enabled": use_amp}
        self.scaler = amp.GradScaler(enabled=use_amp)

    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        for batch in self.train_loader:
            images = batch["image"].to(self.device, non_blocking=True)
            targets = batch["target"].to(self.device, non_blocking=True)

            # Dynamic Intensity-Based Tissue Masking to prevent empty space bias
            tissue_mask = (images.mean(dim=1, keepdim=True) < 0.85).float()
            with amp.autocast(**self.autocast_kwargs):
                preds = self.model(images)
                if preds.shape[-2:] != targets.shape[-2:]:
                    preds = torch.nn.functional.interpolate(
                        preds,
                        size=targets.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )

                loss_matrix = self.criterion(preds * tissue_mask, targets * tissue_mask)
                loss = loss_matrix.sum() / (preds.shape[1] * tissue_mask.sum() + 1e-6)

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total_loss += loss.item()

        return total_loss / len(self.train_loader)

    def validate_epoch(self):
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch in self.val_loader:
                images = batch["image"].to(self.device, non_blocking=True)
                targets = batch["target"].to(self.device, non_blocking=True)

                tissue_mask = (images.mean(dim=1, keepdim=True) < 0.85).float()
                with amp.autocast(**self.autocast_kwargs):
                    preds = self.model(images)
                    if preds.shape[-2:] != targets.shape[-2:]:
                        preds = torch.nn.functional.interpolate(
                            preds,
                            size=targets.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        )

                    loss_matrix = self.criterion(preds * tissue_mask, targets * tissue_mask)
                    loss = loss_matrix.sum() / (preds.shape[1] * tissue_mask.sum() + 1e-6)

                total_loss += loss.item()

        val_loss = total_loss / len(self.val_loader)
        self.scheduler.step(val_loss)
        return val_loss
```[cite: 2, 6, 7]

---

### `predict_test_12ch.py`
```python
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from stat3_spatial.inference import predict_spatial_map

# Assuming channel_names matches TARGET_NAMES from prep.py


def save_multi_channel_grid(
    pred_map: np.ndarray, out_path: Path, channel_names: list[str]
) -> None:
    """Saves a grid visualization of all generated hallmark channels,
    applying min-max normalization for visualization fidelity."""
    h_dim, w_dim, c_count = pred_map.shape
    rows, cols = 3, 4

    fig, axes = plt.subplots(rows, cols, figsize=(16, 12))
    fig.suptitle("Multi-Channel Spatial Predictions", fontsize=16, fontweight="bold")

    for c in range(c_count):
        row = c // cols
        col = c % cols
        ax = axes[row, col]

        ch = pred_map[..., c].astype(np.float32)
        vmin = float(np.nanpercentile(ch, 1.0))
        vmax = float(np.nanpercentile(ch, 99.0))
        if vmax <= vmin:
            vmax = vmin + 1e-6
        ch_norm = np.clip((ch - vmin) / (vmax - vmin), 0.0, 1.0)

        im = ax.imshow(ch_norm, cmap="viridis", aspect="auto")
        ax.set_title(channel_names[c], fontsize=10, fontweight="bold")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
```[cite: 2, 7, 8]

---

### Starter `README.md`
```markdown
# Hardware-Informed Synchronized Rasterization (HISR)

PyTorch implementation of the **HISR** pipeline for continuous spatial molecular mapping from histopathology images across 12 oncogenic/signaling channels (including STAT3 signaling and cancer hallmarks).

## Modules
* `prep.py` — Converts 10x Genomics Visium spot coordinates and molecular signatures into pixel-aligned continuous target maps via hardware-scaled Gaussian kernel smoothing and global z-score normalization.
* `resunet.py` — ResNet34-backed `ResUNet` architecture with skip connections for dense multi-channel spatial prediction.
* `train.py` — `VisiumDataset` and `Trainer` supporting automatic mixed precision (`torch.amp`), dynamic tissue masking (`mean < 0.85`), masked MSE loss, and `ReduceLROnPlateau` scheduling.
* `predict_test_12ch.py` — Multi-channel spatial visualization utility (`save_multi_channel_grid`) using percentile-clipped normalization.
```[cite: 2, 3, 4, 6, 7, 8]
