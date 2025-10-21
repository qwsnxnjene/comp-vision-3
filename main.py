import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

img = mpimg.imread('belling.jpg')

grayscale = np.mean(img, axis=2).astype(int)

blurred = np.zeros_like(grayscale)
for i in range(1, grayscale.shape[0] - 1):
    for j in range(1, grayscale.shape[1] - 1):
        blurred[i, j] = np.mean(grayscale[i-1:i+2, j-1:j+2])

Gx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
Gy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

gradient_x = np.zeros_like(blurred)
gradient_y = np.zeros_like(blurred)

for i in range(1, blurred.shape[0] - 1):
    for j in range(1, blurred.shape[1] - 1):
        region = blurred[i-1:i+2, j-1:j+2]
        gradient_x[i, j] = np.sum(region * Gx)
        gradient_y[i, j] = np.sum(region * Gy)

magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
direction = np.arctan2(gradient_y, gradient_x) * (180 / np.pi)

direction_rounded = np.round(direction / 45) * 45
direction_rounded = np.mod(direction_rounded, 360)

suppressed = np.zeros_like(magnitude)
h, w = magnitude.shape

for i in range(1, h - 1):
    for j in range(1, w - 1):
        angle = direction_rounded[i, j]
        mag = magnitude[i, j]

        if angle == 0 or angle == 180:
            if mag >= magnitude[i, j-1] and mag >= magnitude[i, j+1]:
                suppressed[i, j] = mag
        elif angle == 45:
            if mag >= magnitude[i-1, j+1] and mag >= magnitude[i+1, j-1]:
                suppressed[i, j] = mag
        elif angle == 90:
            if mag >= magnitude[i-1, j] and mag >= magnitude[i+1, j]:
                suppressed[i, j] = mag
        elif angle == 135:
            if mag >= magnitude[i-1, j-1] and mag >= magnitude[i+1, j+1]:
                suppressed[i, j] = mag


max_mag = np.max(suppressed)
if max_mag > 0:
    suppressed_norm = suppressed / max_mag
else:
    suppressed_norm = suppressed.copy()


high_threshold = 0.1
low_threshold = 0.03

high_thresh_val = high_threshold * max_mag
low_thresh_val = low_threshold * max_mag

edges = np.zeros_like(suppressed)
edges[suppressed > high_thresh_val] = 255

changed = True
while changed:
    changed = False
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            if edges[i, j] == 0 and low_thresh_val < suppressed[i, j] <= high_thresh_val:
                neighborhood = edges[i-1:i+2, j-1:j+2]
                if np.any(neighborhood == 255):
                    edges[i, j] = 255
                    changed = True

plt.figure(figsize=(18, 10))

plt.subplot(2, 3, 1)
plt.imshow(grayscale, cmap='gray')
plt.title('0. Полутоновое')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(blurred, cmap='gray')
plt.title('1. Размытие Гаусса')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(magnitude, cmap='gray')
plt.title('2. Магнитуда')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(suppressed, cmap='gray')
plt.title('3. Подавление немаксимума')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(edges, cmap='gray')
plt.title(f'4. Границы')
plt.axis('off')

plt.tight_layout()
plt.savefig("graphic_bel.png")
plt.show()
plt.close()