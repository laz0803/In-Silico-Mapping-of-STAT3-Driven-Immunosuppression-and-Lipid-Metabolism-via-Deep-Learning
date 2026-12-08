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
