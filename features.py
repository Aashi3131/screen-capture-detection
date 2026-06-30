import cv2
import numpy as np

def preprocess(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not load image.")
    img = cv2.resize(img, (224,224))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return rgb, gray

def color_features(rgb):
    mean = np.mean(rgb, axis=(0, 1))
    std = np.std(rgb, axis=(0, 1))
    return np.concatenate((mean, std))

def sharpness_feature(gray):
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = laplacian.var()
    return np.array([sharpness])

def edge_density_feature(gray):
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.sum(edges > 0) / edges.size
    return np.array([edge_density])

def fft_feature(gray):
    fft = np.fft.fft2(gray)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shift)
    h, w = magnitude.shape
    center_h, center_w = h // 2, w // 2
    mask = np.ones((h, w), dtype=np.uint8)
    mask[center_h-20:center_h+20,
         center_w-20:center_w+20] = 0
    high_freq_energy = np.sum(magnitude * mask) / np.sum(mask)
    return np.array([high_freq_energy])

from skimage.feature import local_binary_pattern
def texture_feature(gray):
    radius = 1
    n_points = 8 * radius
    lbp = local_binary_pattern(
        gray,
        n_points,
        radius,
        method="uniform"
    )

    hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, n_points + 3),
        range=(0, n_points + 2)
    )
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-6)
    return hist