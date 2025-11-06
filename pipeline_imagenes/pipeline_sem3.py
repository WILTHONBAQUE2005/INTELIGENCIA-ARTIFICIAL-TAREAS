#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline básico de procesamiento de imágenes (versión estable mínima)
- Carga (BGR->RGB) y resize a 640 px
- Gris
- Filtros: Gauss, Mediana, Bilateral
- Histogramas: gris y RGB
- Bordes: Canny vs Sobel
- Espacios de color: HSV y LAB
- Grilla resumen
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

# Forzar backend sin GUI para evitar errores de Tcl/Tk
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt


# -------------------- Utilidades --------------------

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def read_and_resize(img_path: Path, target_width: int = 640) -> Tuple[np.ndarray, float]:
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {img_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = target_width / float(w)
    new_size = (target_width, int(round(h * scale)))
    resized = cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA)
    return resized, scale

def to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

def apply_filters(gray: np.ndarray) -> Dict[str, np.ndarray]:
    gauss = cv2.GaussianBlur(gray, (5, 5), sigmaX=1.2)
    median = cv2.medianBlur(gray, 5)
    bilateral = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)
    return {"gauss": gauss, "median": median, "bilateral": bilateral}

def histograms(rgb: np.ndarray, gray: np.ndarray) -> Dict[str, np.ndarray]:
    h_gray = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    h_r = cv2.calcHist([rgb], [0], None, [256], [0, 256]).flatten()
    h_g = cv2.calcHist([rgb], [1], None, [256], [0, 256]).flatten()
    h_b = cv2.calcHist([rgb], [2], None, [256], [0, 256]).flatten()
    return {"gray": h_gray, "r": h_r, "g": h_g, "b": h_b}

def edges_canny(gray: np.ndarray, low: int, high: int) -> np.ndarray:
    return cv2.Canny(gray, threshold1=low, threshold2=high)

def edges_sobel(gray: np.ndarray) -> np.ndarray:
    sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(sx**2 + sy**2)
    mag = (mag / (mag.max() + 1e-9) * 255).astype(np.uint8)
    return mag

def explore_color_spaces(rgb: np.ndarray) -> Dict[str, np.ndarray]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    H, S, V = cv2.split(hsv)
    L, A, B = cv2.split(lab)
    return {"H": H, "S": S, "V": V, "L": L, "A": A, "B": B}

def save_img(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if img.ndim == 3 and img.shape[2] == 3:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(path), bgr)
    else:
        cv2.imwrite(str(path), img)

def plot_hist(hist: np.ndarray, title: str, out_path: Path) -> None:
    fig = plt.figure(figsize=(6, 4))
    plt.plot(hist)
    plt.title(title)
    plt.xlabel("Intensidad")
    plt.ylabel("Frecuencia")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def plot_rgb_hist(h_r: np.ndarray, h_g: np.ndarray, h_b: np.ndarray, title: str, out_path: Path) -> None:
    fig = plt.figure(figsize=(6, 4))
    plt.plot(h_r, label="R")
    plt.plot(h_g, label="G")
    plt.plot(h_b, label="B")
    plt.title(title)
    plt.xlabel("Intensidad")
    plt.ylabel("Frecuencia")
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def grid_visualization(images: Dict[str, np.ndarray], title: str, out_path: Path, cols: int = 4) -> None:
    import math
    keys = list(images.keys())
    n = len(keys)
    rows = math.ceil(n / float(cols))
    fig = plt.figure(figsize=(4 * cols, 3 * rows))
    for i, k in enumerate(keys, start=1):
        ax = fig.add_subplot(rows, cols, i)
        img = images[k]
        if img.ndim == 2:
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(img)
        ax.set_title(k)
        ax.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# -------------------- Pipeline por imagen --------------------

def process_single_image(img_path: Path, out_dir: Path, canny_low: int, canny_high: int) -> None:
    name = img_path.stem

    rgb, scale = read_and_resize(img_path, target_width=640)
    save_img(out_dir / f"{name}_01_resized_rgb.png", rgb)

    gray = to_gray(rgb)
    save_img(out_dir / f"{name}_02_gray.png", gray)

    filt = apply_filters(gray)
    save_img(out_dir / f"{name}_03a_gauss.png", filt["gauss"])
    save_img(out_dir / f"{name}_03b_median.png", filt["median"])
    save_img(out_dir / f"{name}_03c_bilateral.png", filt["bilateral"])

    h = histograms(rgb, gray)
    plot_hist(h["gray"], f"Histograma Grises — {name}", out_dir / f"{name}_04a_hist_gray.png")
    plot_rgb_hist(h["r"], h["g"], h["b"], f"Histograma RGB — {name}", out_dir / f"{name}_04b_hist_rgb.png")

    canny = edges_canny(filt["gauss"], low=canny_low, high=canny_high)
    sobel = edges_sobel(filt["median"])
    save_img(out_dir / f"{name}_05a_edges_canny.png", canny)
    save_img(out_dir / f"{name}_05b_edges_sobel.png", sobel)

    cs = explore_color_spaces(rgb)
    save_img(out_dir / f"{name}_06a_H.png", cs["H"])
    save_img(out_dir / f"{name}_06b_S.png", cs["S"])
    save_img(out_dir / f"{name}_06c_V.png", cs["V"])
    save_img(out_dir / f"{name}_06d_L.png", cs["L"])
    save_img(out_dir / f"{name}_06e_A.png", cs["A"])
    save_img(out_dir / f"{name}_06f_B.png", cs["B"])

    grid_visualization(
        {
            "RGB (640w)": rgb,
            "Gray": gray,
            "Gauss": filt["gauss"],
            "Mediana": filt["median"],
            "Bilateral": filt["bilateral"],
            "Canny": canny,
            "Sobel": sobel,
            "HSV-S": cs["S"],
        },
        title=f"Pipeline — {name}",
        out_path=out_dir / f"{name}_07_grid.png",
        cols=4,
    )

    with open(out_dir / f"{name}_notes.txt", "w", encoding="utf-8") as f:
        f.write(f"scale_factor_wrt_original: {scale}\n")
        f.write(f"canny_thresholds: ({int(canny_low)}, {int(canny_high)})\n")
        f.write("filters: Gauss(5x5, σ≈1.2), Mediana(5), Bilateral(d=7, σC=50, σS=50)\n")
        f.write("color_spaces: HSV y LAB\n")


# -------------------- CLI --------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Pipeline básico de procesamiento de imágenes")
    ap.add_argument("--images", nargs="+", required=True, help="Rutas a una o más imágenes")
    ap.add_argument("--out", type=str, default="out", help="Carpeta de salida")
    ap.add_argument("--canny-low", type=int, default=50, help="Umbral bajo Canny")
    ap.add_argument("--canny-high", type=int, default=150, help="Umbral alto Canny")
    return ap.parse_args(argv)

def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out)
    ensure_dir(out_dir)
    for img in args.images:
        try:
            process_single_image(Path(img), out_dir, args.canny_low, args.canny_high)
            print(f"[OK] Procesada: {img}")
        except Exception as e:
            print(f"[ERROR] {img}: {e}", file=sys.stderr)

if __name__ == "__main__":
    main()
