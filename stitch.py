import cv2
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)  # print numbers without e-notation

def load(path, max_size=1000):
    img = cv2.imread(path)
    assert img is not None, f"Cannot read {path}"
    scale = min(1, max_size / max(img.shape[:2]))
    return cv2.resize(img, None, fx=scale, fy=scale)

def show(images, titles):
    plt.figure(figsize=(16, 7))
    for i, (img, title) in enumerate(zip(images, titles)):
        plt.subplot(1, len(images), i + 1)
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title(title)
        plt.axis("off")
    plt.show()

img3 = load("boat1.jpg")
img4 = load("boat2.jpg")

show([img3, img4], ["Img3", "Img4"])

def harris_corners(image, max_points=800):
    gray = np.float32(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    R = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)
    peaks = (R == cv2.dilate(R, None)) & (R > 0.01 * R.max())   # Experiment 2: try 0.05
    y, x = np.where(peaks)
    strongest = np.argsort(R[y, x])[::-1][:max_points]
    return list(zip(x[strongest], y[strongest]))

corners1 = harris_corners(img3)
corners2 = harris_corners(img4)
print("Corners:", len(corners1), len(corners2))

def draw_points(image, points):
    out = image.copy()
    for x, y in points:
        cv2.circle(out, (int(x), int(y)), 3, (0, 0, 255), -1)
    return out

show([draw_points(img3, corners1), draw_points(img4, corners2)], ["Harris - Image 1", "Harris - Image 2"])

def sift_at_corners(image, corners, r=8):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    h, w = gray.shape
    keypoints = []
    for x, y in corners:
        if r <= x < w - r and r <= y < h - r:                      # skip points near the border
            hist, _ = np.histogram(ang[y-r:y+r, x-r:x+r], bins=36, range=(0, 360),
                                   weights=mag[y-r:y+r, x-r:x+r])
            angle = (np.argmax(hist) + 0.5) * 10                    # centre of the strongest 10° bin
            keypoints.append(cv2.KeyPoint(float(x), float(y), 2 * r, angle))
    return cv2.SIFT_create().compute(gray, keypoints)


kp1, des1 = sift_at_corners(img3, corners1)
kp2, des2 = sift_at_corners(img4, corners2)
print("Descriptors:", des1.shape, des2.shape)                      # (number of keypoints, 128)

rich = cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS                   # circle = size, line = angle
show([cv2.drawKeypoints(img3, kp1, None, (0, 255, 255), rich)], ["Keypoints used for SIFT - Image 3"])

RATIO = 0.75                                                       # Experiment 1: try 0.60, 0.75, 0.90
matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des2, des1, k=2)
good = [best for best, second in matches if best.distance < RATIO * second.distance]
print("Candidate matches:", len(matches), "| good matches:", len(good))

show([cv2.drawMatches(img4, kp2, img3, kp1, good, None)], ["Good matches (left: Image 2, right: Image 1)"])

assert len(good) >= 4, "Need at least 4 good matches"
src = np.float32([kp2[m.queryIdx].pt for m in good])               # Image 2
dst = np.float32([kp1[m.trainIdx].pt for m in good])               # Image 1
H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
print("H =\n", H)
print("Inliers:", mask.sum(), "of", len(good))

inliers_only = dict(matchesMask=mask.ravel().tolist())             # draw only the inliers
show([cv2.drawMatches(img4, kp2, img3, kp1, good, None, **inliers_only)], ["RANSAC inliers"])

h1, w1 = img3.shape[:2]
h2, w2 = img4.shape[:2]
corners_img2 = cv2.perspectiveTransform(np.float32([[[0, 0]], [[w2, 0]], [[w2, h2]], [[0, h2]]]), H)
all_points = np.vstack([corners_img2.reshape(-1, 2), [[0, 0], [w1, h1]]])

x_min, y_min = np.floor(all_points.min(axis=0)).astype(int)
x_max, y_max = np.ceil(all_points.max(axis=0)).astype(int)
T = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=float)
size = (int(x_max - x_min), int(y_max - y_min))                             # (width, height)
print("Canvas:", size)

warped1 = cv2.warpPerspective(img3, T, size)
warped2 = cv2.warpPerspective(img4, T @ H, size)
show([warped2], ["Warped Image 2"])

mask1 = cv2.warpPerspective(np.ones((h1, w1)), T, size)[..., None]
mask2 = cv2.warpPerspective(np.ones((h2, w2)), T @ H, size)[..., None]

panorama = (warped1 * mask1 + warped2 * mask2) / np.maximum(mask1 + mask2, 1)
panorama = panorama.astype(np.uint8)

show([panorama], ["Final panorama"])
cv2.imwrite("final_panorama.jpg", panorama)

d1 = cv2.distanceTransform((mask1 > 0).astype(np.uint8), cv2.DIST_L2, 5)[..., None]
d2 = cv2.distanceTransform((mask2 > 0).astype(np.uint8), cv2.DIST_L2, 5)[..., None]
feathered = ((warped1 * d1 + warped2 * d2) / np.maximum(d1 + d2, 1e-6)).astype(np.uint8)
show([panorama, feathered], ["Simple average", "Feathering"])