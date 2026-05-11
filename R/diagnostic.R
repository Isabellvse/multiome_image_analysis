# Find the sweet spot between under- and over-correction
scipy <- reticulate::import("scipy.ndimage")

iterative_baseline <- function(img, n_iter = 30L, window = 15L) {
  baseline <- img$astype("float32")
  
  for (i in seq_len(n_iter)) {
    smooth <- scipy$uniform_filter(baseline, size = as.integer(window))
    baseline <- np$minimum(smooth, img)
  }
  
  return(baseline)
}

mp <- reticulate::import("matplotlib")
plt <- mp$pyplot

# Test intermediate parameters
test_params <- list(
  list(window = 15L, iter = 30L, name = "W=15, I=30 (TOO AGGRESSIVE)"),
  list(window = 20L, iter = 60L, name = "W=20, I=60"),
  list(window = 25L, iter = 100L, name = "W=25, I=100"),
  list(window = 30L, iter = 150L, name = "W=30, I=150"),
  list(window = 35L, iter = 250L, name = "W=35, I=250"),
  list(window = 50L, iter = 500L, name = "W=50, I=500 (TOO CONSERVATIVE)")
)

plt$figure(figsize = c(10L, 15L))
plt$imshow(img_np, cmap = "grey")
plt$show()

plt$savefig(
  here::here("data/test", "original.png"),
  dpi = 500,
  bbox_inches = "tight"
)

plt$figure(figsize = c(10L, 15L))
plt$imshow(img_np, cmap = "grey")
plt$show()




for (param_idx in seq_along(test_params)) {
  window <- test_params[[param_idx]]$window
  n_iter <- test_params[[param_idx]]$iter
  param_name <- test_params[[param_idx]]$name
  
  cat("Processing:", param_name, "\n")
  
  # Process full image
  baseline_field <- iterative_baseline(img_np, n_iter = n_iter, window = window)
  corrected <- img_np - baseline_field
  corrected[corrected < 0] <- 0
  
  # Plot background (top row)
  plt$subplot(2L, 6L, as.integer(param_idx))
  plt$imshow(baseline_field, cmap = "hot")
  plt$title(param_name, fontsize = 5L, fontweight = "bold")
  plt$axis("off")
  
  # Plot corrected (bottom row)
  plt$subplot(2L, 6L, as.integer(param_idx + 6L))
  plt$imshow(corrected, cmap = "gray")
  plt$axis("off")
}

plt$tight_layout()
plt$show()

cat("\n=== COMPARE THESE ===\n")
cat("Top row: Background being removed (hot colormap)\n")
cat("Bottom row: Corrected image result (gray)\n\n")
cat("Look for the one where:\n")
cat("  ✓ Background field doesn't have signal peaks in it\n")
cat("  ✓ Corrected image is clean and background-free\n")
cat("  ✓ Not over-processed looking\n\n")
cat("Pick the best one!\n")

plt$savefig(
  here::here("data/test", "diagnostic_stat1_bg_corrected_ia.png"),
  dpi = 500,
  bbox_inches = "tight"
)
