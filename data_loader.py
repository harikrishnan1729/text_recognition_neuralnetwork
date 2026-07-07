import cv2
import numpy as np
import os

# --- CONFIG ---

image_path = "grid.jpg"      # Path to your grid image
digit_label = "2"            # Change for each sheet (0-9)

output_dir = f"dataset/{digit_label}"
os.makedirs(output_dir, exist_ok=True)

# --- LOAD AND PREPROCESS ---

img = cv2.imread(image_path)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(
    gray,
    180,
    255,
    cv2.THRESH_BINARY_INV
)

# --- DETECT OUTER GRID BORDER ---

contours, _ = cv2.findContours(
    thresh,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

largest = max(contours, key=cv2.contourArea)

x, y, w, h = cv2.boundingRect(largest)

grid = thresh[y:y+h, x:x+w]

# --- SPLIT INTO 10x10 CELLS ---

cell_h = h // 10
cell_w = w // 10

count = 0
margin = 5  # Remove cell borders

for row in range(10):
    for col in range(10):

        x1 = col * cell_w
        y1 = row * cell_h

        cell = grid[
            y1:y1 + cell_h,
            x1:x1 + cell_w
        ]

        cell = cell[
            margin:-margin,
            margin:-margin
        ]

        # Find the digit
        contours, _ = cv2.findContours(
            cell,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) == 0:
            continue

        digit = max(contours, key=cv2.contourArea)

        dx, dy, dw, dh = cv2.boundingRect(digit)

        digit = cell[
            dy:dy + dh,
            dx:dx + dw
        ]

        # Resize directly to 28x28
        digit = cv2.resize(
            digit,
            (28, 28),
            interpolation=cv2.INTER_AREA
        )

        # Invert (black background, white digit)
        digit = 255 - digit

        filename = os.path.join(
            output_dir,
            f"{count:03d}.png"
        )

        cv2.imwrite(filename, digit)

        count += 1

print(f"Saved {count} images to {output_dir}")