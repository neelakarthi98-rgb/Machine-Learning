import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
image = cv2.imread("elephant.jpg")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Reshape
pixel_values = image.reshape((-1, 3))
pixel_values = np.float32(pixel_values)

# KMeans
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
k = 3
_, labels, centers = cv2.kmeans(pixel_values,
                                 k,
                                 None,
                                 criteria,
                                 10,
                                 cv2.KMEANS_RANDOM_CENTERS)

# Reshape labels to image shape
labels = labels.reshape(image.shape[:2])

# Choose cluster index manually (try 0,1,2)
cluster_index = 1   # change this if needed

# Create mask
mask = np.zeros_like(labels, dtype=np.uint8)
mask[labels == cluster_index] = 255

# Show results
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.title("Original")
plt.imshow(image)

plt.subplot(1,3,2)
plt.title("Binary Mask")
plt.imshow(mask, cmap='gray')

plt.subplot(1,3,3)
plt.title("Segmented Object")
segmented = cv2.bitwise_and(image, image, mask=mask)
plt.imshow(segmented)

plt.show()