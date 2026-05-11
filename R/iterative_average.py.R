# Setup ------------------------------------------------------------------
reticulate::py_require(
  c("pandas", "numpy", "scikit-image>=0.20.0", "scipy", 
    "nd2reader", "matplotlib"),
  python_version = "3.11"
)

np <- reticulate::import("numpy", convert = F)
scipy <- reticulate::import("scipy.ndimage", convert = F)

# Load your image ---------------------------------------------------------
nd <- reticulate::import("nd2reader")
img <- nd$ND2Reader(here::here("data_raw/HFD_016.nd2"))

frame <- img$get_frame_2D(c = 2L, z = 0L, t = 0L)
img_np <- np$array(frame)
img_np <- img_np$astype("float32")
img$close()

# Simple IA baseline for one row ------------------------------------------
# This is what happens to a SINGLE row of pixels
one_row <- img_np[100L, ]  # Get row 100

baseline <- one_row$copy()
epsilon <- 0.01  # Increased from 0.001
max_iterations <- 1000L  # Reduced from 3000

for (i in seq_len(max_iterations)) {
  baseline_prev <- baseline$copy()
  
  # Smooth with moving average
  baseline <- scipy$uniform_filter1d(baseline, size = 10L)
  
  # Clip to keep baseline below the data
  baseline <- np$minimum(baseline, one_row)
  
  # Check convergence: epsilon is the CHANGE
  change <- np$sum(np$abs(baseline - baseline_prev)) / length(baseline)
  
  cat("Iteration", i, ": change =", as.numeric(reticulate::py_to_r(change)), "\n")
  
  if (as.numeric(reticulate::py_to_r(change)) < epsilon) {
    cat("Converged!\n")
    break
  }
}

# See the result for this one row
corrected_row <- one_row - baseline

# Plot the intensity profile for this row --------------------------------
mp <- reticulate::import("matplotlib")
plt <- mp$pyplot
fig_ax <- plt$subplots(1L, 4L, sharey = TRUE, figsize = c(15L, 5L))
fig <- fig_ax[[1]]
ax <- fig_ax[[2]]
ax[[1]]$plot(one_row, color = "lightblue", linewidth = 2L)
ax[[2]]$plot(baseline, color = "red", linewidth = 2L)
ax[[3]]$plot(corrected_row, color = "darkblue", linewidth = 2L)
ax[[4]]$plot(one_row, color = "lightblue", linewidth = 1L, label = "Original")
ax[[4]]$plot(baseline, color = "red", linewidth = 1L, label = "Baseline")
ax[[4]]$plot(corrected_row, color = "darkblue", linewidth = 1L, label = "Corrected")
ax[[4]]$legend()
plt$show()
plt$close()

# Now apply to ALL rows ---------------------------------------------------
cat("\n=== Processing all rows ===\n")

n_rows <- reticulate::py_to_r(img_np$shape[0L])  # Number of rows
baseline_field <- np$zeros_like(img_np)

for (row_idx in 0L:(n_rows - 1L)) {
  if (row_idx %% 50L == 0L) {
    cat("Processing row", row_idx, "of", n_rows, "\n")
  }
  
  row <- img_np[row_idx, ]
  baseline <- row$copy()
  
  # Run IA algorithm for this row
  for (i in seq_len(1000L)) {
    baseline_prev <- baseline$copy()
    baseline <- scipy$uniform_filter1d(baseline, size = 15L)
    baseline <- np$minimum(baseline, row)
    
    change <- np$sum(np$abs(baseline - baseline_prev)) / length(baseline)
    if (as.numeric(reticulate::py_to_r(change)) < epsilon) {
      break
    }
  }
  
  baseline_field[row_idx, ] <- baseline
}

# Create corrected image
corrected_image <- img_np - baseline_field
corrected_image[corrected_image < 0] <- 0

cat("Done!\n")

# Plot comparison ---------------------------------------------------------
fig <- plt$figure(figsize = c(30L, 20L))

# Original
plt$subplot(131L)
plt$imshow(img_np, cmap = "gray")
plt$title("Original Image")
plt$axis("off")

# Baseline field
plt$subplot(132L)
plt$imshow(baseline_field, cmap = "gray")
plt$title("Estimated Background")
plt$axis("off")

# Corrected
plt$subplot(133L)
plt$imshow(corrected_image, cmap = "gray")
plt$title("Background Corrected")
plt$axis("off")

plt$tight_layout()
plt$show()