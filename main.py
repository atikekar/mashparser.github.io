import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
import pytesseract
import cv2
import pandas as pd
from sklearn.discriminant_analysis import StandardScaler

# 1. Rule of Thirds: Distance from the "Golden Points"
def rule_of_thirds(img_path):
    img = cv2.imread(img_path)
    saliency = cv2.saliency.StaticSaliencyFineGrained_create()
    _, saliency_map = saliency.computeSaliency(img)
    _, _, _, max_loc = cv2.minMaxLoc(saliency_map)
    h, w = img.shape[:2]
    # Power points are at 1/3 and 2/3 of height/width
    points = [(w//3, h//3), (2*w//3, h//3), (w//3, 2*h//3), (2*w//3, 2*h//3)]
    # Return distance to the closest power point
    return min([np.sqrt((max_loc[0]-p[0])**2 + (max_loc[1]-p[1])**2) for p in points])

# 2. Dominant Colors: Extract Top 3 as RGB
def get_dominant_colors(img_path, k=3):
    img = Image.open(img_path).resize((100, 100)) # Resize for speed
    pixels = np.array(img).reshape(-1, 3)
    model = KMeans(n_clusters=k, n_init=10).fit(pixels)
    return model.cluster_centers # Returns a list of [R, G, B] arrays

# 3. Color Harmony: Calculate the "Energy" (Standard Deviation of Hue)
def color_harmony(img_path):
    img = cv2.imread(img_path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return np.std(hsv[:, :, 0]) # High std dev = Many colors; Low = Monochromatic/Harmonious

# 4. Get Words: Count how many words are on the image
def get_words(img_path):
    img = cv2.imread(img_path)
    text = pytesseract.image_to_string(img)
    return len(text.split())

# 5. Depth: Laplacian Variance (Sharpness)
def get_depth(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    return cv2.Laplacian(img, cv2.CV_64F).var()


