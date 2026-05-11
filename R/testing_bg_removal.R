# Set up ------------------------------------------------------------------
reticulate::py_require(
  c("pandas", "numpy", "scikit-image>=0.20.0", "scipy", 
    "nd2reader", "matplotlib", "matplotlib-scalebar"),
  python_version = "3.11"  # Use 3.11 instead of 3.12
)

reticulate::py_config()

pd <- reticulate::import("pandas", convert = F)
np <- reticulate::import("numpy", convert = F)
nd <- reticulate::import("nd2reader", convert = F)
mp <- reticulate::import("matplotlib", convert = F)
ski <- reticulate::import("skimage", convert = F)


img <- nd$ND2Reader(here::here("data_raw/HFD_016.nd2"))
stack = np$squeeze(np$array(img))
channel_names <- img$metadata[["channels"]]
print(channel_names)

frame <- img$get_frame_2D(
  c = as.integer(2),
  z = 0L,
  t = 0L
)

# convert to numpy array
img_np <- np$array(frame)
img_np <- img_np$astype("float32")

# Close file
img$close()


# plot intensity line -----------------------------------------------------
profile = ski$measure$profile_line(img_np, )


# Plot
mp$pyplot$imshow(img_np, cmap="gray")
mp$pyplot$colorbar()
mp$pyplot$show()



img_small <- ski$transform$rescale(
  img_np, 0.25, anti_aliasing=T, preserve_range=T)

background_small = ski$restoration$rolling_ball(img_small, radius=70 * 0.25)
background = ski$transform$resize(background_small, img_np$shape, preserve_range=T)

corrected = img_np - background
corrected[corrected < 0] = 0

plt <- mp$pyplot

plt$figure(figsize = c(10, 5))  # 2 panels

# Background
plt$subplot(as.integer(1), as.integer(2), as.integer(1))
plt$imshow(background, cmap = "gray")
plt$title("Background")
plt$axis("off")

# Corrected
plt$subplot(as.integer(1), as.integer(2), as.integer(2))
plt$imshow(corrected, cmap = "gray")
plt$title("Corrected")
plt$axis("off")

# Save BEFORE show
plt$savefig(
  here::here("data/test", "stat1_bg_corrected.png"),
  dpi = 500,
  bbox_inches = "tight"
)

plt$close()


scipy <- reticulate::import("scipy.ndimage")

iterative_baseline <- function(img, n_iter = 30L, window = 15L) {
  
  baseline <- img$astype("float32")
  
  for (i in seq_len(n_iter)) {
    # smooth
    smooth <- scipy$uniform_filter(baseline, size = as.integer(window))
    
    # clip peaks (core idea of the paper)
    baseline <- np$minimum(smooth, img)
  }
  
  return(baseline)
}

baseline <- img_np$astype("float32")
smooth <- scipy$uniform_filter(baseline, size = as.integer(15L))
baseline <- np$minimum(smooth, img_np) # For each pixel, take the smaller of the two values
# so that the baseline image will never be brighter than the original image
# This prevents the estimated backround from feeding into the real signal
# t repeats the smoothing-and-limiting step so the influence of bright signal gets progressively reduced, 
# allowing the background estimate to settle into a smooth surface underneath the signal.


plt <- mp$pyplot

plt$figure(figsize = c(12, 4))

# Original
plt$subplot(1L, 3L, 1L)
plt$imshow(img_np, cmap = "gray")
plt$title("Original")
plt$axis("off")

# Smoothed
plt$subplot(1L, 3L, 2L)
plt$imshow(smooth, cmap = "gray")
plt$title("Smoothed")
plt$axis("off")

# Clipped baseline
plt$subplot(1L, 3L, 3L)
plt$imshow(baseline, cmap = "gray")
plt$title("Baseline (min)")
plt$axis("off")

plt$show()

# also plot signal





background_ia <- iterative_baseline(img_np, n_iter = 30L, window = 25L)

corrected_ia <- img_np - background_ia
corrected_ia[corrected_ia < 0] <- 0


plt <- mp$pyplot

plt$figure(figsize = c(15, 15))


# IA background
plt$subplot(as.integer(2), as.integer(2), as.integer(1))
plt$imshow(background_ia, cmap = "gray")
plt$title("IA Background")
plt$axis("off")

# IA corrected
plt$subplot(as.integer(2), as.integer(2), as.integer(2))
plt$imshow(corrected_ia, cmap = "gray")
plt$title("IA Corrected")
plt$axis("off")

# Rolling ball
plt$subplot(as.integer(2), as.integer(2), as.integer(3))
plt$imshow(background, cmap = "gray")
plt$title("Rolling Ball")
plt$axis("off")

# Rolling ball corrected
plt$subplot(as.integer(2), as.integer(2), as.integer(4))
plt$imshow(corrected, cmap = "gray")
plt$title("Rolling Ball")
plt$axis("off")

plt$savefig(
  here::here("data/test", "stat1_bg_corrected_ia.png"),
  dpi = 500,
  bbox_inches = "tight"
)

plt$close()


plt$figure(figsize = c(10, 4))

# Before
plt$subplot(1L, 2L, 1L)
plt$hist(img_np$ravel()[img_np$ravel() > 100], bins = 100L)
plt$title("Raw intensity")

# After correction
plt$subplot(1L, 2L, 2L)
plt$hist(corrected_ia$ravel()[corrected_ia$ravel() > 100], bins = 100L)
plt$title("Corrected intensity")

plt$show()





# Iterative average -------------------------------------------------------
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
epsilon <- 0.01
max_iterations <- 3000L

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
