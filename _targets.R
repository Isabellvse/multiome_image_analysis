# Created by use_targets().
# Follow the comments below to fill in this target script.
# Then follow the manual to check and run the pipeline:
#   https://books.ropensci.org/targets/walkthrough.html#inspect-the-pipeline

# Setup -------------------------------------------------------------------
# Load packages required to define the pipeline:
library(targets)
library(tarchetypes)
library(reticulate)

# Define folder for python packages
reticulate::py_config() 
#reticulate::py_require(c("pandas", "scikit-image", "numpy", "matplotlib", "nd2reader"))

# Restore renv packages
#library(renv)
#renv::restore() 


# Set target options:
tar_option_set(
  packages = c("tibble")), format = "qs"


# Functions ---------------------------------------------------------------
# Source Python functions
py_functions <- import_from_path("python_functions", path = "R")
# Run the R scripts in the R/ folder with your custom functions:
tar_source()
# tar_source("other_functions.R") # Source other scripts as needed.

# Workflow ----------------------------------------------------------------
# Replace the target list below with your own:
list(
  tar_target(
    name = data,
    command = tibble(x = rnorm(100), y = rnorm(100))
    # format = "qs" # Efficient storage for general data objects.
  ),
  tar_target(
    name = model,
    command = coefficients(lm(y ~ x, data = data))
  )
)
