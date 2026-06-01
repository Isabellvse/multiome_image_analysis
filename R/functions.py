# Description -------------------------------------------------------------
## This file contrains functions to quantify stat1 within islets

# Load libraries ----------------------------------------------------------
import os
from glob import glob

import numpy as np
import pandas as pd

from microfilm.microplot import microshow
from microfilm import microplot
import matplotlib.pyplot as plt

from nd2reader import ND2Reader

import skimage as ski
from scipy import ndimage as ndi

# Helpers -----------------------------------------------------------------
def get_key_by_suffix(dict, suffix):
    """Extract value from dict where key ends with suffix"""
    matching = [value for key, value in dict.items() if key.endswith(suffix)]
    if not matching:
        raise KeyError(f"No key found ending with '{suffix}'")
    return matching[0]
  
def find_channel_index(channel_names, keyword):
    for i, name in enumerate(channel_names):
        if keyword.lower() in name.lower():
            return i
    raise ValueError(f"Channel containing '{keyword}' not found")
  
# Load data ----------------------------------------------------------------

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

# Remove background ------------------------------------------------------
def iterative_average(img, n_iter=10, window=15, epsilon=0.5):
    baseline = img.copy()
    
    for i in range(n_iter):
        baseline_prev = baseline.copy()
        
        smooth = ndi.uniform_filter(baseline, size=window)
        baseline = np.minimum(smooth, img)
        
        change = np.sum(np.abs(baseline - baseline_prev)) / baseline.size
        
        if change <= epsilon:
            print(f'Change is {epsilon}, iterations {i}')
            break
    
    return baseline

# Segmentation ----------------------------------------------------------
def segment_insulin(insulin):

    th = ski.filters.threshold_yen(insulin)

    mask = insulin > th
    mask = ski.morphology.closing(mask, ski.morphology.disk(10))
    mask = ndi.binary_fill_holes(mask)
    mask = ski.morphology.remove_small_objects(mask, max_size=10000)
    mask_label = ski.measure.label(mask)

    return mask, mask_label, th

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
  
# Plotting -----------------------------------------------------------------
def plot_background(raw, base, corr, outpath, row_idx = 50):
  
  # Max and minimum
  y_min = min(raw.min(), base.min(), corr.min())
  y_max = max(raw.max(), base.max(), corr.max())
  
  # Plot all
  fig, axes = plt.subplots(2, 3, figsize=(15, 10))
  
  # Top row: images
  axes[0, 0].imshow(raw, cmap='grey')
  axes[0, 0].set_title("Raw")
  axes[0, 0].axis('off')
  
  axes[0, 1].imshow(base, cmap='grey')
  axes[0, 1].set_title("Background")
  axes[0, 1].axis('off')
  
  axes[0, 2].imshow(corr, cmap='grey')
  axes[0, 2].set_title("Corrected")
  axes[0, 2].axis('off')
  
  # Bottom row: combined line plot
  ax_bottom = plt.subplot(2, 1, 2)
  ax_bottom.plot(raw[row_idx, :], color="lightgrey", label="Raw")
  ax_bottom.plot(base[row_idx, :], color="red", label="Background")
  ax_bottom.plot(corr[row_idx, :], color="lightblue", label="Corrected")
  ax_bottom.set_ylim(y_min, y_max)
  ax_bottom.legend(loc="upper right")
  ax_bottom.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
  
  plt.savefig(
      outpath,
      dpi=500
  )
  
  plt.close('all')

def plot_islets(ins_labels, islet_mask, ins, stat1, dapi, outdir, image_name, padding = 50):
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
    
    # Crop all dimensions
    crop_dapi = dapi[y_min:y_max, x_min:x_max]
    crop_ins = ins[y_min:y_max, x_min:x_max]
    crop_stat1 = stat1[y_min:y_max, x_min:x_max]
    
    # Create individual channel visualizations (colorblind-friendly)
    ch0 = microplot.microshow(images=[crop_dapi], cmaps=['pure_blue'], label_text='NUCLEI')
    ch1 = microplot.microshow(images=[crop_ins], cmaps=['pure_green'], label_text='INSULIN')
    ch2 = microplot.microshow(images=[crop_stat1], cmaps=['pure_red'], label_text='STAT1')
    
    # Create combined visualization
    combined = microplot.microshow(images=[crop_dapi, crop_ins, crop_stat1], cmaps=['pure_blue', 'pure_green', 'pure_red'],
                                   label_text='Combined')
    ch0ch2 = microplot.microshow(images=[crop_dapi, crop_stat1], cmaps=['pure_blue', 'pure_red'], 
                                 label_text='DAPI and STAT1')
    
    # Arrange in a panel
    micropanel = microplot.Micropanel(rows=2, cols=4, figsize=[16, 8])
    micropanel.add_element(pos=[0, 0], microim=ch0)
    micropanel.add_element(pos=[0, 1], microim=ch1)
    micropanel.add_element(pos=[0, 2], microim=ch2)
    micropanel.add_element(pos=[0, 3], microim=combined)
    micropanel.add_element(pos=[1, 0], microim=ch0ch2)
    
    output_filename = f"{image_name}_islet_{islet_id}.png"
    
    micropanel.savefig(os.path.join(outdir, output_filename), 
                       bbox_inches='tight', 
                       pad_inches=0, 
                       dpi=500)
    plt.close('all')
                       
                       
def plot_full(ins, stat1, dapi, outpath):
    microim = microshow(images=[dapi, ins, stat1], 
    fig_scaling=5, 
    cmaps=['pure_blue', 'pure_green', 'pure_red'])
    
    microim.savefig(outpath, 
    pad_inches=0, dpi=500)
    plt.close('all')
    
def plot_islets(ins_labels, islet_mask, ins, stat1, dapi, outdir, image_name, padding=50):
    """
    Plot islet visualizations including channels and overlay masks.
    
    Parameters:
    -----------
    ins_labels : ndarray
        Labeled insulin segmentation
    islet_mask : ndarray
        Binary insulin mask
    ins : ndarray
        Insulin image
    stat1 : ndarray
        STAT1 image
    dapi : ndarray
        DAPI image
    outdir : str
        Output directory for saved figures
    image_name : str
        Name of the image for file naming
    padding : int
        Padding around islet bounding box in pixels
    """
    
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
        
        # Crop all dimensions
        crop_dapi = dapi[y_min:y_max, x_min:x_max]
        crop_ins = ins[y_min:y_max, x_min:x_max]
        crop_stat1 = stat1[y_min:y_max, x_min:x_max]
        crop_islet_mask = islet_mask[y_min:y_max, x_min:x_max]
        
        # Create background mask (outside islet)
        outside_mask = ~crop_islet_mask
        
        # Create individual channel visualizations (colorblind-friendly)
        ch0 = microplot.microshow(images=[crop_dapi], cmaps=['pure_blue'], label_text='NUCLEI')
        ch1 = microplot.microshow(images=[crop_ins], cmaps=['pure_green'], label_text='INSULIN')
        ch2 = microplot.microshow(images=[crop_stat1], cmaps=['pure_red'], label_text='STAT1')
        
        # Create combined visualization
        combined = microplot.microshow(images=[crop_dapi, crop_ins, crop_stat1], 
                                       cmaps=['pure_blue', 'pure_green', 'pure_red'],
                                       label_text='Combined')
        ch0ch2 = microplot.microshow(images=[crop_dapi, crop_stat1], 
                                     cmaps=['pure_blue', 'pure_red'], 
                                     label_text='DAPI and STAT1')
        
        # --- New: Islet mask overlay ---
        fig_islet_mask = plt.figure(figsize=(6, 6))
        ax = fig_islet_mask.add_subplot(111)
        ax.imshow(crop_stat1, cmap='gray')
        # Create RGBA overlay for mask
        mask_overlay = np.zeros((*crop_islet_mask.shape, 4))
        mask_overlay[crop_islet_mask] = [1, 0, 0, 0.4]  # Red, semi-transparent
        ax.imshow(mask_overlay)
        ax.set_title(f"Islet {islet_id} - Mask Overlay")
        ax.axis('off')
        plt.tight_layout()
        
        # --- New: DAPI segmentation visualization ---
        fig_dapi_seg = plt.figure(figsize=(6, 6))
        ax = fig_dapi_seg.add_subplot(111)
        ax.imshow(crop_dapi, cmap='gray')
        # Overlay nuclei boundaries
        nuclei_overlay = np.zeros((*crop_islet_mask.shape, 4))
        nuclei_overlay[crop_islet_mask] = [0, 1, 0, 0.3]  # Green for islet region
        ax.imshow(nuclei_overlay)
        ax.contour(crop_islet_mask, colors='white', linewidths=1, linestyles='--')
        ax.set_title(f"Islet {islet_id} - DAPI Nuclei")
        ax.axis('off')
        plt.tight_layout()
        
        # --- New: Islet and background area visualization ---
        fig_areas = plt.figure(figsize=(6, 6))
        ax = fig_areas.add_subplot(111)
        ax.imshow(crop_stat1, cmap='gray')
        
        # Background overlay (green, semi-transparent)
        bg_overlay = np.zeros((*crop_islet_mask.shape, 4))
        bg_overlay[outside_mask] = [0, 1, 0, 0.25]  # Green for background
        ax.imshow(bg_overlay)
        
        # Islet overlay (yellow, semi-transparent)
        islet_overlay = np.zeros((*crop_islet_mask.shape, 4))
        islet_overlay[crop_islet_mask] = [1, 1, 0, 0.25]  # Yellow for islet
        ax.imshow(islet_overlay)
        
        ax.contour(crop_islet_mask, colors='red', linewidths=0.5)
        ax.set_title(f"Islet {islet_id} - Background (green) and Islet (yellow)")
        ax.axis('off')
        plt.tight_layout()
        
        # Arrange in a panel (2 rows, 4 cols = 8 elements)
        micropanel = microplot.Micropanel(rows=3, cols=3, figsize=[18, 12])
        
        # First row: individual channels
        micropanel.add_element(pos=[0, 0], microim=ch0)
        micropanel.add_element(pos=[0, 1], microim=ch1)
        micropanel.add_element(pos=[0, 2], microim=ch2)
        
        # Second row: combined views
        micropanel.add_element(pos=[1, 0], microim=combined)
        micropanel.add_element(pos=[1, 1], microim=ch0ch2)
        
        # Third row: overlay visualizations (convert matplotlib figures to microim-compatible format)
        # For matplotlib figures, we'll save them separately or embed them
        # Here we add them as separate saves
        
        output_filename = f"{image_name}_islet_{islet_id}.png"
        
        micropanel.savefig(os.path.join(outdir, output_filename), 
                           bbox_inches='tight', 
                           pad_inches=0, 
                           dpi=500)
        plt.close('all')
        
        # Save the three overlay visualizations
        output_mask = f"{image_name}_islet_{islet_id}_mask.png"
        fig_islet_mask.savefig(os.path.join(outdir, output_mask), 
                               dpi=500, bbox_inches='tight', pad_inches=0)
        plt.close(fig_islet_mask)
        
        output_dapi = f"{image_name}_islet_{islet_id}_dapi_seg.png"
        fig_dapi_seg.savefig(os.path.join(outdir, output_dapi), 
                             dpi=500, bbox_inches='tight', pad_inches=0)
        plt.close(fig_dapi_seg)
        
        output_areas = f"{image_name}_islet_{islet_id}_areas.png"
        fig_areas.savefig(os.path.join(outdir, output_areas), 
                          dpi=500, bbox_inches='tight', pad_inches=0)
        plt.close(fig_areas)
        
        print(f"Saved: {output_filename}")
        print(f"Saved: {output_mask}")
        print(f"Saved: {output_dapi}")
        print(f"Saved: {output_areas}")
    
# Master function ----------------------------------------------------------
def extract_features(img_path, islet_dir, full_dir, process_dir):
  
  # Load image
  insulin, stat1, dapi = load_image(img_path)
  
  # Background removal
  insulin_base = iterative_average(insulin, n_iter=100, window=50, epsilon=0.05)
  stat1_base = iterative_average(stat1, n_iter=100, window=50, epsilon=0.05)
  dapi_base = iterative_average(dapi, n_iter=100, window=50, epsilon=0.05)
  
  insulin_bg = insulin - insulin_base
  stat1_bg = stat1 - stat1_base
  dapi_bg = dapi - dapi_base
  
  # Plot background removal for STAT1
  print(f"STAT1 range: {stat1.min():.1f} - {stat1.max():.1f}")
  print(f"STAT1_base range: {stat1_base.min():.1f} - {stat1_base.max():.1f}")
  print(f"STAT1_bg range: {stat1_bg.min():.1f} - {stat1_bg.max():.1f}")
  print(f"Mean ratio: {stat1_bg.mean() / stat1.mean():.3f}")
  
  
  image_name = os.path.basename(img_path).replace(".nd2", ".png")
  plot_background(stat1, stat1_base, stat1_bg, os.path.join(process_dir, f'bg_{image_name}'))
  
  # Plot full image
  plot_full(insulin_bg, stat1_bg, dapi_bg, os.path.join(process_dir, f'full_{image_name}'))
  
  # Segmentation
  ins_mask, ins_labels, ins_th = segment_insulin(insulin_bg)
  dapi_labels, expanded = segment_dapi(dapi_bg)
  
  # Plot islets
  plot_islets(ins_labels, ins_mask, insulin_bg, stat1_bg, dapi_bg, islet_dir, image_name, padding = 50)
  
  # insulin proporties
  ins_props = ski.measure.regionprops(ins_labels)

  # Skip empty islets
  if len(ins_props) == 0:
      print("Skipping: no islets detected")
      return None

  # Create masks for measurements
  nuclei_in_islet = (dapi_labels > 0) & ins_mask
  cells_mask = expanded > 0
  cells_in_islet = cells_mask & ins_mask
  
  # Quantification per cell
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
      
  # Make into dataframe
  df = pd.DataFrame(per_cell)
  df["image"] = img_path
  return df
      



