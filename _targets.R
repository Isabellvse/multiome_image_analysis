# Created by use_targets().

# Setup -------------------------------------------------------------------
library(targets)
library(tarchetypes)
library(reticulate)
library(purrr)

reticulate::py_require(
  c("pandas", "numpy", "scikit-image>=0.20.0", "scipy", 
    "nd2reader", "matplotlib", "matplotlib-scalebar"),
  python_version = "3.11"  # Use 3.11 instead of 3.12
)

reticulate::py_config()

tar_option_set(
  packages = c("tibble")
)

# Functions ---------------------------------------------------------------
tar_source()

# Workflow ----------------------------------------------------------------
tar_plan(
  tar_target(
    image_paths,
    c(
      here::here("data_raw/Ins_Stat1_s2_1in50_LFD_001.nd2"),
      here::here("data_raw/Ins_Stat1_s2_1in50_LFD_004.nd2")
    )
  ),
  
  tar_target(
    image_dir,
    {
      dir.create("data/processed_images", showWarnings = FALSE)
      "data/processed_images"
    }
  ),
  tar_target(
    features,
    {
      reticulate::source_python("R/python_functions.py")
      reticulate::py_to_r(
        extract_features(image_paths, image_dir))
      },
    pattern = map(image_paths)
    )
  )