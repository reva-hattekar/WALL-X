import cv2
import numpy as np
import os

# --------------------------------------------------
# 1. LOAD IMAGE
# --------------------------------------------------

IMAGE_PATH = "opencv/images/test_crack_1.jpg"

image = cv2.imread(IMAGE_PATH)

if image is None:
    print("Error: Could not load image. Check the image path.")
    exit()

image = cv2.resize(image, (800, 600))


# --------------------------------------------------
# 2. GRAYSCALE CONVERSION
# --------------------------------------------------

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# --------------------------------------------------
# 3. GAUSSIAN BLUR
# --------------------------------------------------

blurred = cv2.GaussianBlur(gray, (5, 5), 0)


# --------------------------------------------------
# 4. ADAPTIVE THRESHOLDING
# --------------------------------------------------

thresh = cv2.adaptiveThreshold(
    blurred,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    31,
    7
)


# --------------------------------------------------
# 5. MORPHOLOGICAL OPENING
# --------------------------------------------------

kernel = np.ones((3, 3), np.uint8)

cleaned = cv2.morphologyEx(
    thresh,
    cv2.MORPH_OPEN,
    kernel,
    iterations=2
)


# --------------------------------------------------
# 6. CANNY EDGE DETECTION
# --------------------------------------------------

edges = cv2.Canny(
    blurred,
    30,
    100
)


# --------------------------------------------------
# 7. CONNECT BROKEN EDGE SEGMENTS
# --------------------------------------------------


connected_edges = cv2.morphologyEx(
    edges,
    cv2.MORPH_CLOSE,
    kernel,
    iterations=1
)

contours, hierarchy = cv2.findContours(
    connected_edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Create a copy to draw contours on
contour_image = image.copy()

# Draw all detected contours
cv2.drawContours(
    contour_image,
    contours,
    -1,
    (0, 255, 0),
    1
)

print("Total contours detected:", len(contours))


# --------------------------------------------------
# 8. FILTER CONTOURS BY LENGTH
# --------------------------------------------------

filtered_image = image.copy()

valid_contours = []

for contour in contours:

    # Calculate contour perimeter
    perimeter = cv2.arcLength(contour, False)

    # Calculate bounding rectangle
    x, y, w, h = cv2.boundingRect(contour)

    # Calculate aspect ratio
    aspect_ratio = max(w, h) / (min(w, h) + 1e-5)

    # Keep sufficiently long structures
    if perimeter > 40 and aspect_ratio > 2:

        valid_contours.append(contour)

        cv2.drawContours(
            filtered_image,
            [contour],
            -1,
            (0, 255, 0),
            2
        )

print("Total contours detected:", len(contours))
print("Contours after filtering:", len(valid_contours))

# --------------------------------------------------
# 9. SAVE OUTPUTS
# --------------------------------------------------

os.makedirs("opencv/outputs", exist_ok=True)

cv2.imwrite("opencv/outputs/grayscale.jpg", gray)
cv2.imwrite("opencv/outputs/threshold.jpg", thresh)
cv2.imwrite("opencv/outputs/cleaned.jpg", cleaned)
cv2.imwrite("opencv/outputs/canny_edges.jpg", edges)
cv2.imwrite("opencv/outputs/all_contours.jpg", contour_image)
cv2.imwrite("opencv/outputs/filtered_contours.jpg", filtered_image)
cv2.imwrite("opencv/outputs/connected_edges.jpg", connected_edges)


# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

cv2.imshow("Original Image", image)
cv2.imshow("Grayscale", gray)
cv2.imshow("Threshold", thresh)
cv2.imshow("Cleaned", cleaned)
cv2.imshow("Canny Edges", edges)
cv2.imshow("All Contours", contour_image)
cv2.imshow("Filtered Contours", filtered_image)
cv2.imshow("Connected Edges", connected_edges)

cv2.waitKey(0)
cv2.destroyAllWindows()

print("WALL-X processing complete!")