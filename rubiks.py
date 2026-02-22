import cv2
import numpy as np

# rubiks6 and rubiks7 best lightning
image = cv2.imread('H:/PyCharm/project folder/RubiksCubeIMG/rubiks7.jpg')
if image is None:
    print("Error: Image not found.")
    exit()
else:
    print("Shape: ", image.shape)

# Blur? - reduces noise
blur = cv2.GaussianBlur(image, (5, 5), 0)

# Grayscale
gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 150)

# cv2.imshow("Edges", edges)
# cv2.waitKey(0)

# find contours/outlines
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print("Contours found: ", len(contours))

# Debug: Draw contours
# contour_image = image.copy()
# cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 2)
# cv2.imshow("Contours", contour_image)
# cv2.waitKey(0)

# largest square-like contour
largest = max(contours, key=cv2.contourArea)
epsilon = 0.06 * cv2.arcLength(largest, True)
approx = cv2.approxPolyDP(largest, epsilon, True)

print("Approximated points: ", len(approx))

# Debug: Draw corners
# corner_image = image.copy()
# for point in approx:
#     x, y = point[0]
#     cv2.circle(corner_image, (x, y), 8, (255, 0, 0), -1)

# cv2.imshow("Corners", corner_image)
# cv2.waitKey(0)

# Flatten the points and convert to float32
pts = approx.reshape(4, 2)
# Define destination points for perspective transform (300x300)
dst = np.array([[0, 0], [300, 0], [300, 300], [0, 300]], dtype='float32')

matrix = cv2.getPerspectiveTransform(np.float32(pts), dst)
warp = cv2.warpPerspective(image, matrix, (300, 300))

# cv2.imshow("Warped", warp)
# cv2.waitKey(0)

# Divide 3x3 grid
square_size = 100
facelets = []

for row in range(3):
    for col in range(3):
        x = col * square_size
        y = row * square_size
        square = warp[y:y+square_size, x:x+square_size]
        facelets.append(square)

hsv = cv2.cvtColor(warp, cv2.COLOR_BGR2HSV)
mean_colors = np.mean(hsv.reshape(-1,3), axis=0)

def classify_color(hsv):
    h, s, v = hsv
    # v is brightness of color - not used
    
    if s < 60:
        return "w"
    if h < 10 or h > 170:
        return "r"
    if 20 < h < 35:
        return "y"
    if 35 < h < 85:
        return "g"
    if 85 < h < 130:
        return "b"
    if 10 < h < 20:
        return "o"
    # May need better thresholds

# Debug: Show each facelet
for i, square in enumerate(facelets):
    hsv = cv2.cvtColor(square, cv2.COLOR_BGR2HSV)
    mean = np.mean(hsv.reshape(-1,3), axis=0)
    print(f"Facelet {i+1} - Mean HSV: {mean} - color: {classify_color(mean)}")

    cv2.imshow(f"Square {i+1}", square)
    cv2.waitKey(0)
# FIX ORDER - RIGHT NOW in order of row - top left, middle right, bottom right


# DISPLAY RESULT
results = []

for square in facelets:
    hsv = cv2.cvtColor(square, cv2.COLOR_BGR2HSV)
    mean_color = np.mean(hsv.reshape(-1,3), axis=0)
    color = classify_color(mean_color)
    results.append(color)

print("Result: ", results)