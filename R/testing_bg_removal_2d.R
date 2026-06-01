# Check if you're overcorrecting by comparing different window sizes
scipy <- reticulate::import("scipy.ndimage")

iterative_baseline <- function(img, n_iter = 30L, window = 15L) {
  baseline <- img$astype("float32")
  
  for (i in seq_len(n_iter)) {
    smooth <- scipy$uniform_filter(baseline, size = as.integer(window))
    baseline <- np$minimum(smooth, img)
  }
  
  
  return(baseline)
}

# Test different window sizes on the same row
mp <- reticulate::import("matplotlib")
plt <- mp$pyplot

one_row <- img_np[500L, ]
window_sizes <- c(5L, 10L, 15L, 20L, 25L, 50L)

fig <- plt$figure(figsize = c(16L, 10L))

for (w_idx in seq_along(window_sizes)) {
  window <- window_sizes[w_idx]
  
  # Get baseline for this window size
  baseline <- iterative_baseline(one_row, n_iter = 500L, window = window)
  corrected <- one_row - baseline
  
  # Plot in a subplot
  plt$subplot(3L, 2L, as.integer(w_idx))
  plt$plot(one_row, color = "lightblue", linewidth = 1L, label = "Original")
  plt$plot(corrected, color = "darkblue", linewidth = 1L, label = "Corrected")
  plt$plot(baseline, color = "red", linewidth = 1L, label = "Baseline")
  plt$title(paste("Window size =", window))
  plt$legend(loc = "upper right")
  plt$grid(TRUE, alpha = 0.3)
  plt$ylabel("Intensity")
}

plt$tight_layout()
plt$show()

cat("\n=== Compare window sizes ===\n")
cat("Look at the plots above to see which window size:\n")
cat("- Removes background best (red line follows the 'hump')\n")
cat("- Preserves signal peaks (blue line stays above zero)\n")
cat("- Doesn't oversmooth (blue line isn't too jagged)\n")



# Try for one image -------------------------------------------------------
background_ia <- iterative_baseline(img_np, n_iter = 500L, window = 50L)

corrected_ia <- img_np - background_ia
corrected_ia[corrected_ia < 0] <- 0

plt$figure(figsize = c(15, 15))

# IA background
plt$subplot(1L, 2L, 1L)
plt$imshow(background_ia, cmap = "gray")
plt$title("IA Background")
plt$axis("off")

# IA corrected
plt$subplot(1L, 2L, 2L)
plt$imshow(corrected_ia, cmap = "gray")
plt$title("IA Corrected")
plt$axis("off")

plt$show()

plt$savefig(
  here::here("data/test", "2d_stat1_bg_corrected_ia.png"),
  dpi = 500,
  bbox_inches = "tight"
)

plt$close()