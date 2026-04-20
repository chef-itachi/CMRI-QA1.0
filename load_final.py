"""

ACDC label convention (GT mask)
---------------------------------
    0 → Background
    1 → Right Ventricle  (RV)
    2 → Myocardium       (MYO)
    3 → Left Ventricle   (LV)


"""

import os
import argparse
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torch.utils.data import Dataset, DataLoader


LABEL_BG  = 0
LABEL_RV  = 1
LABEL_MYO = 2
LABEL_LV  = 3
CARDIAC_LABELS = (LABEL_RV, LABEL_MYO, LABEL_LV)


# STEP 1 — ROI-BASED NORMALISATION


def normalize_roi(slice_2d: np.ndarray,
                  mask_2d:  np.ndarray) -> np.ndarray:
   
    roi_mask   = np.isin(mask_2d, list(CARDIAC_LABELS))
    roi_voxels = slice_2d[roi_mask]

    if roi_voxels.size < 10:
        return normalize_fallback(slice_2d)

    mu    = roi_voxels.mean()
    sigma = roi_voxels.std()
    if sigma < 1e-6:
        return normalize_fallback(slice_2d)

    z         = (slice_2d - mu) / sigma
    z_clipped = np.clip(z, -3.0, 3.0)
    z_min, z_max = z_clipped.min(), z_clipped.max()

    if z_max - z_min < 1e-8:
        return np.zeros_like(slice_2d, dtype=np.float32)

    return ((z_clipped - z_min) / (z_max - z_min)).astype(np.float32)


def normalize_fallback(slice_2d: np.ndarray,
                       low_pct:  float = 1.0,
                       high_pct: float = 99.0) -> np.ndarray:
    
    p_low  = np.percentile(slice_2d, low_pct)
    p_high = np.percentile(slice_2d, high_pct)
    if p_high - p_low < 1e-8:
        return np.zeros_like(slice_2d, dtype=np.float32)
    return np.clip((slice_2d - p_low) / (p_high - p_low),
                   0.0, 1.0).astype(np.float32)


def get_roi_stats_per_structure(slice_2d: np.ndarray,
                                mask_2d:  np.ndarray) -> dict:
   
    names = {LABEL_RV: "RV", LABEL_MYO: "MYO", LABEL_LV: "LV"}
    stats = {}
    for label, name in names.items():
        voxels = slice_2d[mask_2d == label]
        if voxels.size == 0:
            stats[name] = {"mean": None, "std": None,
                           "min":  None, "max": None, "n_voxels": 0}
        else:
            stats[name] = {"mean":     float(voxels.mean()),
                           "std":      float(voxels.std()),
                           "min":      float(voxels.min()),
                           "max":      float(voxels.max()),
                           "n_voxels": int(voxels.size)}
    return stats



# STEP 2 — LOG-GABOR EDGE ENHANCEMENT


def apply_log_gabor(image: np.ndarray) -> np.ndarray:
    
    img_min, img_max = image.min(), image.max()
    if img_max - img_min < 1e-8:
        return image.astype(np.float32)

    norm = (image - img_min) / (img_max - img_min)
    rows, cols = norm.shape

    u = np.fft.fftfreq(cols)
    v = np.fft.fftfreq(rows)
    U, V = np.meshgrid(u, v)

    radius       = np.sqrt(U**2 + V**2)
    radius[0, 0] = 1.0          # avoid log(0) at DC
    angle        = np.arctan2(V, U)
    img_fft      = np.fft.fft2(norm)

    f0, sigma_f, sigma_a = 0.15, 0.55, 0.4
    energy = np.zeros((rows, cols), dtype=np.float64)

    for k in range(4):
        theta       = k * np.pi / 4.0
        radial      = np.exp(-(np.log(radius / f0))**2 / (2.0 * sigma_f**2))
        radial[0,0] = 0.0
        delta_angle = np.abs(np.angle(np.exp(1j * (angle - theta))))
        angular     = np.exp(-(delta_angle**2) / (2.0 * sigma_a**2))
        response    = np.fft.ifft2(img_fft * (radial * angular))
        energy     += np.real(response)**2 + np.imag(response)**2

    energy = np.sqrt(energy)
    if energy.max() > 1e-8:
        energy /= energy.max()

    alpha   = 0.7
    blended = alpha * norm + (1.0 - alpha) * energy
    if blended.max() > 1e-8:
        blended /= blended.max()

    return blended.astype(np.float32)


"""
    Full training-time preprocessing pipeline .
        raw → ROI z-score → Log-Gabor blend

    Parameters
    slice_2d : 2-D float array — raw MRI slice
    mask_2d  : 2-D int array   — GT mask (0=BG, 1=RV, 2=MYO, 3=LV)

    Returns
    processed : 2-D float32 in [0, 1]
    """

def preprocess_slice_train(slice_2d: np.ndarray,
                           mask_2d:  np.ndarray) -> np.ndarray:
    
    normed = normalize_roi(slice_2d, mask_2d)
    return apply_log_gabor(normed)


def preprocess_slice_test(slice_2d: np.ndarray) -> np.ndarray:
    
    normed = normalize_fallback(slice_2d)
    return apply_log_gabor(normed)


# CFG PARSER

GROUP_LABELS = {
    "DCM":  "Dilated Cardiomyopathy",
    "HCM":  "Hypertrophic Cardiomyopathy",
    "MINF": "Myocardial Infarction",
    "NOR":  "Normal",
    "RV":   "Right Ventricular Abnormality",
}

GROUP_COLORS = {
    "DCM":  "#E74C3C",
    "HCM":  "#E67E22",
    "MINF": "#8E44AD",
    "NOR":  "#27AE60",
    "RV":   "#2980B9",
}

ED_COLOR            = "#F1C40F"
ES_COLOR            = "#3498DB"
DEFAULT_TITLE_COLOR = "#A0D8EF"


def parse_cfg(cfg_path: str) -> dict:
    raw = {}
    with open(cfg_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, _, value = line.partition(":")
            raw[key.strip()] = value.strip()
    height_m = float(raw.get("Height", 0)) / 100
    weight   = float(raw.get("Weight", 0))
    bmi      = round(weight / (height_m ** 2), 1) if height_m > 0 else None
    return {
        "ed_frame":  int(raw.get("ED",      1)),
        "es_frame":  int(raw.get("ES",      1)),
        "group":     raw.get("Group",  "Unknown"),
        "height":    float(raw.get("Height", 0)),
        "weight":    weight,
        "nb_frames": int(raw.get("NbFrame",  0)),
        "bmi":       bmi,
    }

def get_group_label(code: str) -> str:
    return GROUP_LABELS.get(code.upper(), code)

def get_group_color(code: str) -> str:
    return GROUP_COLORS.get(code.upper(), "#555555")

def frame_tag(frame_1based: int, info: dict) -> str:
    tags = []
    if frame_1based == info.get("ed_frame"): tags.append("ED")
    if frame_1based == info.get("es_frame"): tags.append("ES")
    return " | ".join(tags)

def frame_color(frame_1based: int, info: dict) -> str:
    if frame_1based == info.get("ed_frame"): return ED_COLOR
    if frame_1based == info.get("es_frame"): return ES_COLOR
    return DEFAULT_TITLE_COLOR

def make_mask_overlay(mask_slice: np.ndarray) -> np.ndarray:
    """Convert integer mask to RGBA overlay. Background is fully transparent."""
    LABEL_COLORS = {
        1: (0.0,  1.0,  1.0,  0.75),   # RV  — cyan
        2: (1.0,  0.84, 0.0,  0.75),   # MYO — gold
        3: (1.0,  0.42, 0.42, 0.75),   # LV  — salmon
    }
    h, w = mask_slice.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    for label, color in LABEL_COLORS.items():
        rgba[mask_slice == label] = color
    return rgba


# DATASET LOADER


class ACDCDataset(Dataset):
    """
    Loads all (image, mask) NIfTI pairs from an ACDC-style directory tree.

    Each patient folder data contain:
        patientXXX_frameYY.nii.gz          MRI volume
        patientXXX_frameYY_gt.nii.gz       segmentation mask
        Info.cfg                            patient metadata

    
   
    """

    def __init__(self, root_dir: str):
        self.root_dir = root_dir
        self.images   = []
        self.masks    = []
        self.cfg_map  = {}

        for patient in sorted(os.listdir(root_dir)):
            patient_dir = os.path.join(root_dir, patient)
            if not os.path.isdir(patient_dir):
                continue
            cfg_path = os.path.join(patient_dir, "Info.cfg")
            if os.path.exists(cfg_path):
                self.cfg_map[patient] = parse_cfg(cfg_path)
            for file in sorted(os.listdir(patient_dir)):
                if (file.endswith(".nii.gz")
                        and "_gt"  not in file
                        and "_4d"  not in file):
                    img_path  = os.path.join(patient_dir, file)
                    mask_path = img_path.replace(".nii.gz", "_gt.nii.gz")
                    if os.path.exists(mask_path):
                        self.images.append(img_path)
                        self.masks.append(mask_path)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img  = nib.load(self.images[idx]).get_fdata()
        mask = nib.load(self.masks[idx]).get_fdata()
        return img, mask

    def patient_name(self, idx: int) -> str:
        return os.path.basename(os.path.dirname(self.images[idx]))

    def frame_number(self, idx: int) -> int:
        name  = os.path.splitext(
                    os.path.splitext(
                        os.path.basename(self.images[idx]))[0])[0]
        parts = name.split("_frame")
        return int(parts[-1]) if len(parts) > 1 else 0

    def get_cfg(self, patient_name: str) -> dict:
        return self.cfg_map.get(patient_name, {})


def collate_fn(batch):
    imgs, masks = zip(*batch)
    return list(imgs), list(masks)



# VISUALISER 1 — ROI NORMALISATION EFFECT


def show_roi_normalization_effect(dataset:      "ACDCDataset",
                                  patient_name: str,
                                  slice_idx:    int = 0,
                                  save_path:    str = None):
    """
    figure comparing preprocessing stages for one slice.
    Stages are:
    1. Raw MRI
    2. Global min-max  
    3. ROI-based norm  (z-score anchored to RV∪MYO∪LV)
    4. ROI-norm + Log-Gabor  (full pipeline, final model input)
    5. Per-structure bar chart  (mean ± std of raw intensities)
    """
    indices = [i for i, p in enumerate(dataset.images) if patient_name in p]
    if not indices:
        raise RuntimeError(f"No images found for '{patient_name}'.")

    img_vol, mask_vol = dataset[indices[0]]
    slice_idx = min(slice_idx, img_vol.shape[2] - 1)
    raw  = img_vol[:, :, slice_idx]
    mask = mask_vol[:, :, slice_idx].astype(int)

    g_min, g_max = raw.min(), raw.max()
    global_norm  = ((raw - g_min) / (g_max - g_min + 1e-8)).astype(np.float32)
    roi_norm     = normalize_roi(raw, mask)
    full_out     = preprocess_slice_train(raw, mask)
    stats        = get_roi_stats_per_structure(raw, mask)
    info         = dataset.get_cfg(patient_name)

    fig = plt.figure(figsize=(24, 5.5))
    fig.patch.set_facecolor("#0F0F1A")
    gs      = fig.add_gridspec(1, 5, wspace=0.35)
    axes    = [fig.add_subplot(gs[i]) for i in range(4)]
    ax_bar  = fig.add_subplot(gs[4])

    panels = [
        (raw,        "1. Raw MRI",                 "gray",  False),
        (global_norm,"2. Global min-max",           "gray",  False),
        (roi_norm,   "3. ROI z-score",              "gray",  True),
        (full_out,   "4. Full pipeline (final)",    "gray",  True),
    ]
    captions = [
        "Scanner native values",
        "÷ global max\nskewed by artefacts",
        "z-score anchored to\nRV ∪ MYO ∪ LV",
        "ROI → Log-Gabor\nfinal model input",
    ]

    for ax, (data, title, cmap, show_mask), cap in zip(axes, panels, captions):
        ax.set_facecolor("#000000");  ax.axis("off")
        ax.imshow(data, cmap=cmap)
        if show_mask:
            ax.imshow(make_mask_overlay(mask), interpolation="nearest")
        ax.set_title(title, color="#A0D8EF", fontsize=9, pad=5)
        ax.text(0.5, -0.05, cap, transform=ax.transAxes,
                ha="center", va="top", fontsize=7.5,
                color="#7f8c8d", style="italic")

    # Bar chart: per-structure mean ± std
    ax_bar.set_facecolor("#0F0F1A")
    struct_names  = ["RV", "MYO", "LV"]
    struct_colors = ["#00FFFF", "#FFD700", "#FF6B6B"]
    bar_labels, bar_means, bar_stds, bar_cols = [], [], [], []
    for name, col in zip(struct_names, struct_colors):
        s = stats[name]
        if s["mean"] is not None:
            bar_labels.append(name)
            bar_means.append(s["mean"])
            bar_stds.append(s["std"])
            bar_cols.append(col)

    if bar_labels:
        x    = np.arange(len(bar_labels))
        bars = ax_bar.bar(x, bar_means, yerr=bar_stds, color=bar_cols,
                          capsize=5, width=0.5,
                          error_kw=dict(ecolor="#ffffff", lw=1.5))
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(bar_labels, color="white", fontsize=9)
        ax_bar.set_ylabel("Mean intensity (raw)", color="#A0D8EF", fontsize=8)
        ax_bar.tick_params(axis="y", colors="white", labelsize=7)
        ax_bar.spines[["top","right"]].set_visible(False)
        for sp in ["bottom","left"]:
            ax_bar.spines[sp].set_color("#555")
        ax_bar.set_title("5. Per-structure ROI stats",
                         color="#A0D8EF", fontsize=9, pad=5)
        for bar, name in zip(bars, bar_labels):
            ax_bar.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() * 0.02,
                        f"n={stats[name]['n_voxels']}",
                        ha="center", va="bottom",
                        color="#000", fontsize=7, fontweight="bold")

    patches = [
        mpatches.Patch(color="#00FFFF", label="RV  (label 1)"),
        mpatches.Patch(color="#FFD700", label="MYO (label 2)"),
        mpatches.Patch(color="#FF6B6B", label="LV  (label 3)"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3, fontsize=8,
               facecolor="#0F0F1A", edgecolor="#444", labelcolor="white",
               framealpha=0.9, bbox_to_anchor=(0.5, -0.04))

    fig.suptitle(
        f"ROI Normalisation  |  {patient_name}  —  "
        f"{info.get('group','')}  |  Slice {slice_idx}",
        color="#A0D8EF", fontsize=11, y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=160, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"Saved → {save_path}");  plt.close(fig)
    else:
        plt.show()


# VISUALISER 2 — LOG-GABOR EFFECT


def show_log_gabor_effect(dataset:      "ACDCDataset",
                          patient_name: str,
                          slice_idx:    int = 0,
                          save_path:    str = None):
    """
    5-panel figure showing the Log-Gabor filter effect in isolation.

    Panels
    ------
    1. Raw MRI
    2. Normalised [0,1]
    3. Edge energy map  (inferno — bright = strong edge)
    4. Blended output   (no mask)
    5. Blended output + GT mask overlay
    """
    indices = [i for i, p in enumerate(dataset.images) if patient_name in p]
    if not indices:
        raise RuntimeError(f"No images found for '{patient_name}'.")

    img_vol, mask_vol = dataset[indices[0]]
    slice_idx = min(slice_idx, img_vol.shape[2] - 1)
    raw  = img_vol[:, :, slice_idx]
    mask = mask_vol[:, :, slice_idx].astype(int)
    info = dataset.get_cfg(patient_name)

    img_min, img_max = raw.min(), raw.max()
    norm = (raw - img_min) / (img_max - img_min + 1e-8)

    rows, cols = norm.shape
    u, v = np.fft.fftfreq(cols), np.fft.fftfreq(rows)
    U, V = np.meshgrid(u, v)
    radius = np.sqrt(U**2 + V**2);  radius[0,0] = 1.0
    angle  = np.arctan2(V, U)
    img_fft = np.fft.fft2(norm)
    f0, sigma_f, sigma_a = 0.15, 0.55, 0.4
    energy = np.zeros((rows, cols), dtype=np.float64)
    for k in range(4):
        theta       = k * np.pi / 4.0
        radial      = np.exp(-(np.log(radius / f0))**2 / (2.0 * sigma_f**2))
        radial[0,0] = 0.0
        delta_angle = np.abs(np.angle(np.exp(1j * (angle - theta))))
        angular     = np.exp(-(delta_angle**2) / (2.0 * sigma_a**2))
        response    = np.fft.ifft2(img_fft * (radial * angular))
        energy     += np.real(response)**2 + np.imag(response)**2
    energy = np.sqrt(energy)
    if energy.max() > 1e-8:  energy /= energy.max()
    blended = apply_log_gabor(raw)

    fig, axes = plt.subplots(1, 5, figsize=(22, 5))
    fig.patch.set_facecolor("#0F0F1A")
    for ax in axes:
        ax.set_facecolor("#000000");  ax.axis("off")
    panels = [
        (raw,     "1. Raw MRI",               "gray",    False),
        (norm,    "2. Normalised [0,1]",       "gray",    False),
        (energy,  "3. Edge energy map",        "inferno", False),
        (blended, "4. Blended (no mask)",      "gray",    False),
        (blended, "5. Blended + mask overlay", "gray",    True),
    ]
    captions = [
        "Original scanner values",
        "Pixel range rescaled to [0,1]",
        "Bright = strong edge\nat any orientation",
        "Log-Gabor filtered\nno annotation",
        "Log-Gabor filtered\nwith GT mask",
    ]
    for ax, (data, title, cmap, show_mask), cap in zip(axes, panels, captions):
        ax.imshow(data, cmap=cmap)
        if show_mask:
            ax.imshow(make_mask_overlay(mask), interpolation="nearest")
        ax.set_title(title, color="#A0D8EF", fontsize=10, pad=6)
        ax.text(0.5, -0.04, cap, transform=ax.transAxes,
                ha="center", va="top", fontsize=8,
                color="#7f8c8d", style="italic")

    fig.suptitle(
        f"Log-Gabor effect  |  {patient_name}  —  "
        f"{info.get('group','')}  |  Slice {slice_idx}",
        color="#A0D8EF", fontsize=10, y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=160, bbox_inches="tight",
                    facecolor=fig.get_facecolor());  plt.close(fig)
        print(f"Saved → {save_path}")
    else:
        plt.show()



# VISUALISER 3 — FULL PIPELINE (6 panels)


def show_full_pipeline(dataset:      "ACDCDataset",
                       patient_name: str,
                       slice_idx:    int = 0,
                       save_path:    str = None):
    """
    5-panel figure showing every stage of the pipeline.

    Row 1: Raw  |  ROI normalised  |  Log-Gabor final
    Row 2: Final + GT mask  |  Gabor edge contribution map
           
    """
    indices = [i for i, p in enumerate(dataset.images) if patient_name in p]
    if not indices:
        raise RuntimeError(f"No images found for '{patient_name}'.")

    img_vol, mask_vol = dataset[indices[0]]
    slice_idx = min(slice_idx, img_vol.shape[2] - 1)
    raw  = img_vol[:, :, slice_idx]
    mask = mask_vol[:, :, slice_idx].astype(int)
    info = dataset.get_cfg(patient_name)

    normed = normalize_roi(raw, mask)
    final  = apply_log_gabor(normed)
    diff   = np.abs(final.astype(np.float64) -
                    normed.astype(np.float64)).astype(np.float32)

    fig, axes = plt.subplots(1, 5, figsize=(22, 5))
    fig.patch.set_facecolor("#0F0F1A")
    axes_flat = axes.flatten()
    for ax in axes_flat:
        ax.set_facecolor("#0a0a0a");  ax.axis("off")

    panels = [
        (raw,    "1. Raw MRI",              "gray",    None,  "Scanner native values"),
        (normed, "2. ROI normalised",       "gray",    None,  "z-score anchored to cardiac ROI"),
        (final,  "3. Log-Gabor (final)",    "gray",    None,  "0.7×clean + 0.3×edges"),
        (final,  "4. Final + GT mask",      "gray",    mask,  "What the model receives"),
        (diff,   "5. Gabor contribution",   "inferno", None,  "Bright = boundary energy added"),
    ]
    for ax, (data, title, cmap, overlay, cap) in zip(axes_flat, panels):
        ax.imshow(data, cmap=cmap)
        if overlay is not None:
            ax.imshow(make_mask_overlay(overlay), interpolation="nearest")
        ax.set_title(title, color="#A0D8EF", fontsize=9, pad=5)
        ax.text(0.5, -0.04, cap, transform=ax.transAxes,
                ha="center", va="top", fontsize=8,
                color="#7f8c8d", style="italic")

    patches = [
        mpatches.Patch(color="#00FFFF", label="RV  (label 1)"),
        mpatches.Patch(color="#FFD700", label="MYO (label 2)"),
        mpatches.Patch(color="#FF6B6B", label="LV  (label 3)"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3, fontsize=9,
               facecolor="#0F0F1A", edgecolor="#444", labelcolor="white",
               framealpha=0.9)

    fig.suptitle(
        f"Full pipeline  |  {patient_name}  —  {info.get('group','')}  "
        f"|  Slice {slice_idx}  |  ROI z-score → Log-Gabor",
        color="#A0D8EF", fontsize=11, y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=160, bbox_inches="tight",
                    facecolor=fig.get_facecolor());  plt.close(fig)
        print(f"Saved → {save_path}")
    else:
        plt.show()



# VISUALISER -all frames at one slice

def save_labeled_grid(dataset:      "ACDCDataset",
                      patient_name: str,
                      slice_idx:    int = 0,
                      save_path:    str = "labeled_grid.png"):
  
    indices    = [i for i, p in enumerate(dataset.images) if patient_name in p]
    info       = dataset.get_cfg(patient_name)
    group_col  = get_group_color(info.get("group", ""))
    group_full = get_group_label(info.get("group", ""))

    n = len(indices);  cols_n = min(6, n);  rows_n = (n + cols_n - 1) // cols_n
    fig, axes = plt.subplots(rows_n, cols_n,
                             figsize=(cols_n * 2.6, rows_n * 2.6 + 1.8))
    fig.patch.set_facecolor("#0F0F1A")
    axes_flat = np.array(axes).flatten() if n > 1 else [axes]

    for pos, ax in enumerate(axes_flat):
        if pos < n:
            img_vol, mask_vol = dataset[indices[pos]]
            sl = min(slice_idx, img_vol.shape[2] - 1)
            ax.imshow(img_vol[:, :, sl], cmap="gray", aspect="equal")
            ax.imshow(mask_vol[:, :, sl], cmap="jet",
                      alpha=0.35, vmin=0, vmax=3)
            ax.axis("off")
            fnum  = dataset.frame_number(indices[pos])
            tag   = frame_tag(fnum, info);  fcol = frame_color(fnum, info)
            title = f"F{fnum}" + (f"\n{tag}" if tag else "")
            ax.set_title(title, color=fcol, fontsize=7,
                         fontweight="bold" if tag else "normal", pad=2)
        else:
            ax.set_visible(False)

    meta = (f"Patient: {patient_name}   |   Group: {info.get('group','')}  ({group_full})\n"
            f"Height: {info.get('height','')} cm   Weight: {info.get('weight','')} kg   "
            f"BMI: {info.get('bmi','')}   |   "
            f"ED: frame {info.get('ed_frame','')}  (yellow)   "
            f"ES: frame {info.get('es_frame','')}  (blue)   "
            f"Total frames: {info.get('nb_frames','')}")
    fig.text(0.5, 0.005, meta, ha="center", va="bottom",
             color="white", fontsize=8,
             bbox=dict(boxstyle="round,pad=0.5", facecolor=group_col,
                       alpha=0.22, edgecolor=group_col, linewidth=1.5))

    ed_patch = mpatches.Patch(color=ED_COLOR,
                               label=f"End-Diastole (frame {info.get('ed_frame','?')})")
    es_patch = mpatches.Patch(color=ES_COLOR,
                               label=f"End-Systole  (frame {info.get('es_frame','?')})")
    fig.legend(handles=[ed_patch, es_patch], loc="upper right",
               fontsize=8, facecolor="#0F0F1A", edgecolor="#444",
               labelcolor="white", framealpha=0.95)

    fig.suptitle(f"Cardiac MRI — {group_full}  |  {patient_name}",
                 color=group_col, fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0.07, 1, 1])
    plt.savefig(save_path, dpi=160, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"Saved → {save_path}");  plt.close(fig)



# VISUALISER 


def launch_interactive_viewer(dataset: "ACDCDataset", patient_name: str):
    """
    Interactive matplotlib viewer for one patient.

    Controls
    --------
    ←  / →   navigate slices within a frame
    ↑  / ↓   navigate frames (ED/ES highlighted)
    M        toggle GT mask overlay
    """
    indices = [i for i, p in enumerate(dataset.images) if patient_name in p]
    if not indices:
        raise RuntimeError(f"No images found for '{patient_name}'.")

    info       = dataset.get_cfg(patient_name)
    group_col  = get_group_color(info.get("group", ""))
    num_frames = len(indices)
    state      = {"img_idx": 0, "slice_idx": 0, "show_mask": True}

    img, mask = dataset[indices[0]]

    fig, (ax_img, ax_mask) = plt.subplots(1, 2, figsize=(13, 6.5))
    fig.patch.set_facecolor("#000000")
    for ax in (ax_img, ax_mask):
        ax.set_facecolor("#000000");  ax.axis("off")

    plot_left  = ax_img.imshow(img[:, :, 0],  cmap="gray", interpolation="nearest")
    plot_right = ax_mask.imshow(img[:, :, 0], cmap="gray", interpolation="nearest")
    plot_msk   = ax_mask.imshow(make_mask_overlay(mask[:, :, 0]),
                                interpolation="nearest")
    ax_img.set_title("MRI",  color=DEFAULT_TITLE_COLOR, fontsize=9)
    ax_mask.set_title("MRI + Segmentation", color=DEFAULT_TITLE_COLOR, fontsize=9)

    ed_patch = mpatches.Patch(color=ED_COLOR, label="End-Diastole")
    es_patch = mpatches.Patch(color=ES_COLOR, label="End-Systole")
    fig.legend(handles=[ed_patch, es_patch], loc="upper right",
               fontsize=8, facecolor="#1A1A2E", edgecolor="#555",
               labelcolor="white", framealpha=0.9)

    plt.tight_layout(rect=[0, 0.04, 1, 0.90])

    def build_suptitle():
        fi   = state["img_idx"];  si = state["slice_idx"]
        fnum = dataset.frame_number(indices[fi])
        tag  = frame_tag(fnum, info);  fcol = frame_color(fnum, info)
        patient_meta = (
            f"{patient_name}  |  {info.get('group','')}  |  "
            f"H:{info.get('height','')} cm  W:{info.get('weight','')} kg  "
            f"BMI:{info.get('bmi','')}"
        )
        frame_str = (
            f"Frame {fnum}{'  ['+tag+']' if tag else ''}  |  "
            f"Slice {si}/{img.shape[2]-1}  |  "
            f"[←/→] slice   [↑/↓] frame   [M] mask"
        )
        fig.suptitle(f"{patient_meta}\n{frame_str}",
                     color=fcol, fontsize=9.5, y=0.98,
                     bbox=dict(facecolor=group_col, alpha=0.18,
                               boxstyle="round,pad=0.4", edgecolor=group_col))

    build_suptitle()

    def refresh():
        nonlocal img, mask
        si = state["slice_idx"]
        plot_left.set_data(img[:, :, si])
        plot_right.set_data(img[:, :, si])
        overlay = make_mask_overlay(mask[:, :, si])
        if not state["show_mask"]:
            overlay[..., 3] = 0
        plot_msk.set_data(overlay)
        build_suptitle();  fig.canvas.draw_idle()

    def on_key(event):
        nonlocal img, mask
        fi = state["img_idx"];  si = state["slice_idx"]
        n  = img.shape[2]
        if   event.key == "right": state["slice_idx"] = (si + 1) % n
        elif event.key == "left":  state["slice_idx"] = (si - 1) % n
        elif event.key == "up":
            state["img_idx"] = (fi + 1) % num_frames
            img, mask = dataset[indices[state["img_idx"]]];  state["slice_idx"] = 0
        elif event.key == "down":
            state["img_idx"] = (fi - 1) % num_frames
            img, mask = dataset[indices[state["img_idx"]]];  state["slice_idx"] = 0
        elif event.key == "m":
            state["show_mask"] = not state["show_mask"]
        refresh()

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()




DATASET_PATH = r"D:\ACDC\training"


def main():
    parser = argparse.ArgumentParser(
        description="ACDC cardiac MRI viewer — ROI z-score + Log-Gabor")
    parser.add_argument("--dataset",  default=DATASET_PATH,
                        help="Path to ACDC training root directory")
    parser.add_argument("--patient",  default=None,
                        help="Patient folder name (e.g. patient001)")
    parser.add_argument("--save",     default=None,
                        help="Save static labeled grid to this path")
    parser.add_argument("--slice",    type=int, default=0,
                        help="Axial slice index for static views (default: 0)")
    parser.add_argument("--gabor",    default=None,
                        help="Show Log-Gabor effect. Pass save path or 'show'.")
    parser.add_argument("--roi",      default=None,
                        help="Show ROI normalisation comparison. Pass path or 'show'.")
    parser.add_argument("--pipeline", default=None,
                        help="Show full 6-panel pipeline. Pass path or 'show'.")
    args = parser.parse_args()

    print(f"Loading dataset from: {args.dataset}")
    dataset = ACDCDataset(args.dataset)
    print(f"Dataset size: {len(dataset)} image-mask pairs")
    if len(dataset) == 0:
        raise RuntimeError("No images found — check DATASET_PATH.")

    dataloader = DataLoader(dataset, batch_size=4, shuffle=True,
                            num_workers=0, collate_fn=collate_fn)
    print(f"DataLoader ready — {len(dataloader)} batches")

    patient = (args.patient or
               input("\nEnter patient name (e.g. patient001): ").strip())
    if not any(patient in p for p in dataset.images):
        raise RuntimeError(f"Patient '{patient}' not found in dataset.")

    info = dataset.get_cfg(patient)
    if info:
        print(f"\nPatient cfg:")
        for k, v in info.items():
            print(f"  {k:12s}: {v}")

    if args.pipeline:
        save = None if args.pipeline == "show" else args.pipeline
        show_full_pipeline(dataset, patient,
                           slice_idx=args.slice, save_path=save)
        return

    if args.roi:
        save = None if args.roi == "show" else args.roi
        show_roi_normalization_effect(dataset, patient,
                                      slice_idx=args.slice, save_path=save)
        return

    if args.gabor:
        save = None if args.gabor == "show" else args.gabor
        show_log_gabor_effect(dataset, patient,
                              slice_idx=args.slice, save_path=save)
        return

    if args.save:
        save_labeled_grid(dataset, patient,
                          slice_idx=args.slice, save_path=args.save)
    else:
        launch_interactive_viewer(dataset, patient)


if __name__ == "__main__":
    main()
