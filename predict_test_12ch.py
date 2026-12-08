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
