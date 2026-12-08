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
