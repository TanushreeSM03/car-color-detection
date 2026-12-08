
import cv2
import numpy as np

def detect_car_colour(car_image):

    height, width = car_image.shape[:2]

    # Focus on the central body region
    x1 = int(width * 0.15)
    x2 = int(width * 0.85)
    y1 = int(height * 0.35)
    y2 = int(height * 0.80)

    crop = car_image[y1:y2, x1:x2]

    if crop.size == 0:
        return "Unknown"

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # Remove very dark and low-saturation pixels
    colourful_pixels = (s > 45) & (v > 45)

    if np.count_nonzero(colourful_pixels) < 20:

        brightness = np.median(v)

        if brightness < 65:
            return "Black"
        elif brightness > 190:
            return "White"
        else:
            return "Silver/Grey"

    hue_values = h[colourful_pixels]

    # Find the dominant colour
    hue = np.median(hue_values)

    if hue < 10 or hue >= 170:
        return "Red"
    elif hue < 22:
        return "Orange"
    elif hue < 35:
        return "Yellow"
    elif hue < 85:
        return "Green"
    elif hue < 135:
        return "Blue"
    else:
        return "Purple"
