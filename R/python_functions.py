# ------ Description -------------------------------------------------------------
## This file contrains functions to quantify stat1 within islets

# ------ Load libraries ----------------------------------------------------------
import os
from glob import glob

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib_scalebar.scalebar import ScaleBar

from nd2reader import ND2Reader

import skimage as ski
from scipy import ndimage as ndi


# ------ Helper Functions ----------------------------------------------------------
def get_key_by_suffix(dict, suffix):
    """Extract value from dict where key ends with suffix"""
    matching = [value for key, value in dict.items() if key.endswith(suffix)]
    if not matching:
        raise KeyError(f"No key found ending with '{suffix}'")
    return matching[0]


# ------ Functions ----------------------------------------------------------
def find_channel_index(channel_names, keyword):
    for i, name in enumerate(channel_names):
        if keyword.lower() in name.lower():
            return i
    raise ValueError(f"Channel containing '{keyword}' not found")


def load_image(path):
    if isinstance(path, list):
        path = path[0]

    with ND2Reader(path) as images:
        stack = np.squeeze(np.array(images))
        channel_names = images.metadata["channels"]

    dapi_idx = find_channel_index(channel_names, "dapi")
    insulin_idx = find_channel_index(channel_names, "fitc")
    stat1_idx = find_channel_index(channel_names, "tritc")

    insulin = stack[insulin_idx]
    stat1 = stack[stat1_idx]
    dapi = stack[dapi_idx]

    return insulin, stat1, dapi


def pixel_size(path, default=1.0):

    img = ND2Reader(path)
    px_size = img.metadata.get("pixel_microns")
    img.close()

    if px_size is None:
        px_size = default

    return px_size


# ------ Background removal ------------------------------------------------------


def plot_background(img, bg, img_c, ax):

    ax[0].imshow(img, cmap="gray")
    ax[0].set_title("Original image")
    ax[0].axis("off")

    ax[1].imshow(bg, cmap="gray")
    ax[1].set_title("Background")
    ax[1].axis("off")

    ax[2].imshow(img_c, cmap="gray")
    ax[2].set_title("Corrected")
    ax[2].axis("off")


def remove_background(img, radius=100, scale=0.25, plot_bg=False, ax=None):

    img_small = ski.transform.rescale(
        img, scale, anti_aliasing=True, preserve_range=True
    )
    background_small = ski.restoration.rolling_ball(img_small, radius=radius * scale)
    background = ski.transform.resize(background_small, img.shape, preserve_range=True)

    corrected = img - background
    corrected[corrected < 0] = 0

    if plot_bg and ax is not None:
        plot_background(img, background, corrected, ax)

    return corrected


# ------ Segmentation ------------------------------------------------------------


def segment_insulin(insulin):

    th = ski.filters.threshold_yen(insulin)

    mask = insulin > th
    mask = ski.morphology.closing(mask, ski.morphology.disk(10))
    mask = ndi.binary_fill_holes(mask)
    mask = ski.morphology.remove_small_objects(mask, max_size=10000)
    mask_label = ski.measure.label(mask)

    return mask, mask_label, th


def segment_stat1_global(stat1, global_th):

    mask = stat1 > global_th

    return mask


def segment_dapi(dapi):
    img = ski.util.img_as_float(dapi)

    bg = ski.filters.gaussian(img, sigma=10)
    norm = img - bg
    norm[norm < 0] = 0

    t = ski.filters.threshold_otsu(norm)
    mask = norm > 0.7 * t

    distance = ndi.distance_transform_edt(mask)

    coords = ski.feature.peak_local_max(distance, min_distance=7, labels=mask)

    markers = np.zeros_like(distance, dtype=int)
    markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)

    labels = ski.segmentation.watershed(-distance, markers, mask=mask)

    labels = ski.morphology.remove_small_objects(labels, max_size=30)

    expanded = ski.segmentation.expand_labels(labels, distance=12)

    return labels, expanded
  
# ------ Generate images with channel colors ------------------
def generate_full_images(img_path, output_dir, prep_data, seg_data):
    """
    Generate PNG images with channels colored:
    - Insulin: Green
    - DAPI: Blue
    - STAT1: Red
    
    Parameters:
    -----------
    img_path : str
        Path to the original ND2 image file
    output_dir : str
        Directory to save the zoomed islet images
    prep_data : dict
        Dictionary containing background-corrected images
    seg_data : dict
        Dictionary containing segmentation labels and masks
    """
    
    # Extract data
    insulin_bg = get_key_by_suffix(prep_data, "insulin_bg")
    dapi_bg = get_key_by_suffix(prep_data, "dapi_bg")
    stat1_bg = get_key_by_suffix(prep_data, "stat1_bg")
    
    # Get image name for file naming
    if isinstance(img_path, list):
        img_path = img_path[0]
    image_name = os.path.basename(img_path).replace(".nd2", "")
    
    # Create composite RGB image: R=STAT1, G=Insulin, B=DAPI
    rgb_image = np.stack([stat1_bg, insulin_bg, dapi_bg], axis=2)
    rgb_image = rgb_image / rgb_image.max()  # Scale to 0-1
    
    # Create figure and plot
    fig, ax = plt.subplots(1, 4, figsize = (20,5))
    
    # Create colored versions of each channel
    stat1_colored = np.zeros_like(rgb_image)
    stat1_colored[:, :, 0] = rgb_image[:, :, 0]  # Red only
    
    insulin_colored = np.zeros_like(rgb_image)
    insulin_colored[:, :, 1] = rgb_image[:, :, 1]  # Green only
    
    dapi_colored = np.zeros_like(rgb_image)
    dapi_colored[:, :, 2] = rgb_image[:, :, 2]  # Blue only
    
    # Then display them
    ax[0].imshow(stat1_colored)
    ax[0].set_title(f"STAT1", fontsize=14)
    ax[0].axis('off')
    
    ax[1].imshow(insulin_colored)
    ax[1].set_title(f"INSULIN", fontsize=14)
    ax[1].axis('off')
    
    ax[2].imshow(dapi_colored)
    ax[2].set_title(f"DAPI", fontsize=14)
    ax[2].axis('off')
    
    ax[3].imshow(rgb_image)
    ax[3].set_title(f"{image_name}", fontsize=14)
    ax[3].axis('off')
    
    plt.tight_layout()
    
    # Save figure
    output_filename = f"{image_name}.png"
    output_path = os.path.join(output_dir, output_filename)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close()
    
    print(f"Saved: {output_filename}")

# ------ Generate zoomed islet images with channel colors -----

def generate_islet_zoom_images(img_path, output_dir, prep_data, seg_data, padding=50):
    """
    Generate zoomed PNG images for each islet with channels colored:
    - Insulin: Green
    - DAPI: Blue
    - STAT1: Red
    
    Parameters:
    -----------
    img_path : str
        Path to the original ND2 image file
    output_dir : str
        Directory to save the zoomed islet images
    prep_data : dict
        Dictionary containing background-corrected images
    seg_data : dict
        Dictionary containing segmentation labels and masks
    padding : int
        Padding around islet bounding box in pixels (default=50)
    """
    
    # Extract data
    insulin_bg = get_key_by_suffix(prep_data, "insulin_bg")
    dapi_bg = get_key_by_suffix(prep_data, "dapi_bg")
    stat1_bg = get_key_by_suffix(prep_data, "stat1_bg")
    ins_labels = get_key_by_suffix(seg_data, "ins_labels")
    
    # Get image name for file naming
    if isinstance(img_path, list):
        img_path = img_path[0]
    image_name = os.path.basename(img_path).replace(".nd2", "")
    
    # Process each islet
    islet_ids = np.unique(ins_labels)
    islet_ids = islet_ids[islet_ids > 0]
    
    # Skip if no islets detected
    if len(islet_ids) == 0:
        print("Skipping: no islets detected")
        return
    
    for islet_id in islet_ids:
        islet_mask = ins_labels == islet_id
        
        # Get bounding box for this islet
        coords = np.where(islet_mask)
        if len(coords[0]) == 0:
            continue
        
        y_min, y_max = coords[0].min(), coords[0].max()
        x_min, x_max = coords[1].min(), coords[1].max()
        
        # Add padding
        y_min = max(0, y_min - padding)
        y_max = min(islet_mask.shape[0], y_max + padding)
        x_min = max(0, x_min - padding)
        x_max = min(islet_mask.shape[1], x_max + padding)
        
        # Crop images
        dapi_crop = dapi_bg[y_min:y_max, x_min:x_max]
        insulin_crop = insulin_bg[y_min:y_max, x_min:x_max]
        stat1_crop = stat1_bg[y_min:y_max, x_min:x_max]
        islet_mask_crop = islet_mask[y_min:y_max, x_min:x_max]
        
        # Create composite RGB image: R=STAT1, G=Insulin, B=DAPI
        rgb_image = np.stack([stat1_crop, insulin_crop, dapi_crop], axis=2)
        rgb_image = rgb_image / rgb_image.max()  # Scale to 0-1
        
        # Create figure and plot
        fig, ax = plt.subplots(figsize=(10, 10))
        
        ax.imshow(rgb_image)
        ax.contour(islet_mask_crop, colors='white', linewidths=1.5, linestyles='--')
        ax.set_title(f"{image_name} - Islet {islet_id}", fontsize=14)
        ax.axis('off')
        
        plt.tight_layout()
        
        # Save figure
        output_filename = f"{image_name}_islet_{islet_id}.png"
        output_path = os.path.join(output_dir, output_filename)
        plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
        plt.close()
        
        print(f"Saved: {output_filename}")

# ------ Master functions ----------------------------------------------------------
## Load and remove background ----
def load_and_prep(img_path):
    insulin, stat1, dapi = load_image(img_path)

    insulin_bg = remove_background(insulin, radius=500)
    dapi_bg = remove_background(dapi, radius=70)
    stat1_bg = remove_background(stat1, radius=70)

    output = {"insulin_bg": insulin_bg, "dapi_bg": dapi_bg, "stat1_bg": stat1_bg}

    return output


## Segment dapi, and insulin
def segment_all(prep_data):

    # Load data
    insulin_bg = get_key_by_suffix(prep_data, "insulin_bg")
    dapi_bg = get_key_by_suffix(prep_data, "dapi_bg")

    # Segmentation
    ins_mask, ins_labels, ins_th = segment_insulin(insulin_bg)
    dapi_labels, expanded = segment_dapi(dapi_bg)

    output = {
        "ins_mask": ins_mask,
        "ins_labels": ins_labels,
        "ins_th": ins_th,
        "dapi_labels": dapi_labels,
        "expanded": expanded,
    }
    return output


## Analyze image
def extract_features(img_path, output_dir, out_dir_islets, out_dir_full, plot=True):
    prep_data = load_and_prep(img_path)
    seg_data = segment_all(prep_data)
    
    # Plot islets seperately
    generate_islet_zoom_images(img_path, out_dir_islets, prep_data, seg_data, padding=50)
    
    # Plot full image
    generate_full_images(img_path, out_dir_full, prep_data, seg_data)
    
    # Get data
    insulin_bg = get_key_by_suffix(prep_data, "insulin_bg")
    dapi_bg = get_key_by_suffix(prep_data, "dapi_bg")
    stat1_bg = get_key_by_suffix(prep_data, "stat1_bg")

    ins_mask = get_key_by_suffix(seg_data, "ins_mask")
    ins_labels = get_key_by_suffix(seg_data, "ins_labels")
    labels = get_key_by_suffix(seg_data, "dapi_labels")
    expanded = get_key_by_suffix(seg_data, "expanded")

    # insulin props
    ins_props = ski.measure.regionprops(ins_labels)

    # Skip empty islets
    if len(ins_props) == 0:
        print("Skipping: no islets detected")
        return None

    # Create masks for measurements
    nuclei_in_islet = (labels > 0) & ins_mask
    cells_mask = expanded > 0
    cells_in_islet = cells_mask & ins_mask

    # Plotting the areas 
    if plot:
        fig, ax = plt.subplots(1, 3, figsize=(20, 10))

        ax[0].imshow(dapi_bg, cmap="gray")
        ax[0].contour(nuclei_in_islet, colors="gold", linewidths=0.5)
        ax[0].contour(cells_in_islet, colors="cornflowerblue", linewidths=0.5)
        ax[0].contour(ins_mask, colors="red", linewidths=0.5)
        ax[0].set_title("DAPI + segmentation")
        ax[0].axis("off")

        ax[1].imshow(stat1_bg, cmap="gray")
        ax[1].contour(nuclei_in_islet, colors="gold", linewidths=0.5)
        ax[1].contour(cells_in_islet, colors="cornflowerblue", linewidths=0.5)
        ax[1].contour(ins_mask, colors="red", linewidths=0.5)
        ax[1].set_title("STAT1 + segmentation")
        ax[1].axis("off")

        ax[2].imshow(insulin_bg, cmap="gray")
        ax[2].contour(nuclei_in_islet, colors="gold", linewidths=0.5)
        ax[2].contour(cells_in_islet, colors="cornflowerblue", linewidths=0.5)
        ax[2].contour(ins_mask, colors="red", linewidths=0.5)
        ax[2].set_title("Insulin + segmentation")
        ax[2].axis("off")

        plt.tight_layout()

        # If image path is inside a list
        if isinstance(img_path, list):
            img_path = img_path[0]

        image_name = os.path.basename(img_path).replace(".nd2", ".png")
        output_path = os.path.join(output_dir, image_name)
        plt.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0)
        plt.close()

    # Quantification
    per_cell = []

    for region in ski.measure.regionprops(expanded):

        cell_id = region.label
        cell_mask = expanded == cell_id

        cell_in_islet = cell_mask & ins_mask
        if cell_in_islet.sum() == 0:
            continue

        islet_ids = np.unique(ins_labels[cell_in_islet])
        islet_ids = islet_ids[islet_ids > 0]
        if len(islet_ids) == 0:
            continue

        islet_id = islet_ids[0]
        islet_mask = ins_labels == islet_id

        outside_mask = islet_mask & (~cells_mask)
        if outside_mask.sum() == 0:
            continue

        stat1_cell = stat1_bg[cell_in_islet].mean()
        stat1_bg_mean = stat1_bg[outside_mask].mean()

        ins_cell = insulin_bg[cell_in_islet].mean()
        ins_bg_mean = insulin_bg[outside_mask].mean()

        per_cell.append(
            {
                "cell_id": cell_id,
                "islet_id": islet_id,
                "stat1_mean_cell": stat1_cell,
                "stat1_bg": stat1_bg_mean,
                "stat1_ratio": stat1_cell / stat1_bg_mean,
                "ins_mean_cell": ins_cell,
                "ins_bg": ins_bg_mean,
                "ins_ratio": ins_cell / ins_bg_mean,
                "cell_area": cell_in_islet.sum(),
            }
        )
        
    # Plotting The background area  
    if plot:
      plt.figure(figsize=(6, 6))
      
      plt.imshow(stat1_bg, cmap='gray')
      
      # --- background overlay (green, semi-transparent) ---
      bg_overlay = np.zeros((*outside_mask.shape, 4))  # RGBA
      bg_overlay[outside_mask] = [0, 1, 0, 0.25]
      plt.imshow(bg_overlay)
      plt.contour(islet_mask, colors='red', linewidths=0.5)
      
      plt.title("Area for background extraction")
      plt.axis('off')
      plt.tight_layout()

      # If image path is inside a list
      if isinstance(img_path, list):
          img_path = img_path[0]

      image_name = os.path.basename(img_path).replace(".nd2", ".png")
      output_path = os.path.join(output_dir, f"background_{image_name}")
      plt.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0)
      plt.close()

    # Make into dataframe
    df = pd.DataFrame(per_cell)
    df["image"] = img_path
    return df
