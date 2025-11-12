# pipeline.py
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # backend no interactivo para guardar figuras
import matplotlib.pyplot as plt
import csv
import argparse
from datetime import datetime
from typing import Tuple, Dict

# -----------------------
# Utilidades
# -----------------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def load_and_normalize(path: str, target_width: int = 640) -> Tuple[np.ndarray, float]:
    """Lee la imagen con OpenCV (BGR), la convierte a RGB y la redimensiona a width=target_width."""
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {path}")
    h, w = img_bgr.shape[:2]
    scale = target_width / float(w)
    new_dim = (target_width, int(h * scale))
    img_bgr_resized = cv2.resize(img_bgr, new_dim, interpolation=cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(img_bgr_resized, cv2.COLOR_BGR2RGB)
    return img_rgb, scale

def to_gray_hsv(img_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    return gray, hsv

def segment_hsv(hsv: np.ndarray, lower: Tuple[int,int,int], upper: Tuple[int,int,int]) -> np.ndarray:
    """Devuelve máscara binaria por rango HSV."""
    lower_np = np.array(lower, dtype=np.uint8)
    upper_np = np.array(upper, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_np, upper_np)
    return mask

def morph_clean(mask: np.ndarray, k_open: int = 3, k_close: int = 5, iters_open: int = 1, iters_close: int = 1) -> np.ndarray:
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=iters_open)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close, iterations=iters_close)
    return closed

def find_objects(mask: np.ndarray, min_area: int = 150) -> Tuple[list, np.ndarray]:
    """Encuentra contornos y genera imagen de cajas delimitadoras."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered = [c for c in contours if cv2.contourArea(c) >= min_area]
    return filtered

def draw_bboxes(img_rgb: np.ndarray, contours: list, color=(0,255,0), thickness=2) -> np.ndarray:
    out = img_rgb.copy()
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        cv2.rectangle(out, (x,y), (x+w, y+h), color, thickness)
    return out

def compute_metrics(contours: list, mask: np.ndarray, img_shape: Tuple[int,int]) -> Dict[str, float]:
    num = len(contours)
    obj_area = int(np.count_nonzero(mask))
    total_area = int(img_shape[0] * img_shape[1])
    pct_area = (obj_area / total_area) * 100.0 if total_area > 0 else 0.0
    density = num / float(total_area) if total_area > 0 else 0.0
    return {
        "num_objetos": num,
        "area_objetos_px": obj_area,
        "area_total_px": total_area,
        "porcentaje_area_objetos": pct_area,
        "densidad_objetos": density
    }

def plot_and_save_stages(img_rgb, gray, hsv, mask_raw, mask_clean, boxed, out_prefix: str):
    # 1) Etapas del pipeline
    plt.figure(figsize=(12,10))
    plt.subplot(2,3,1); plt.imshow(img_rgb); plt.title("RGB normalizada"); plt.axis("off")
    plt.subplot(2,3,2); plt.imshow(gray, cmap="gray"); plt.title("Escala de grises"); plt.axis("off")
    plt.subplot(2,3,3); plt.imshow(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)); plt.title("HSV (visualizado)"); plt.axis("off")
    plt.subplot(2,3,4); plt.imshow(mask_raw, cmap="gray"); plt.title("Máscara HSV (cruda)"); plt.axis("off")
    plt.subplot(2,3,5); plt.imshow(mask_clean, cmap="gray"); plt.title("Máscara limpia (morfología)"); plt.axis("off")
    plt.subplot(2,3,6); plt.imshow(boxed); plt.title("Bounding boxes"); plt.axis("off")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_stages.png", dpi=180)
    plt.close()

def plot_and_save_histograms(gray: np.ndarray, gray_segmented: np.ndarray, out_prefix: str):
    # Histograma global (gris)
    plt.figure(figsize=(6,4))
    plt.hist(gray.ravel(), bins=256, range=(0,255))
    plt.title("Histograma global (gris)")
    plt.xlabel("Intensidad"); plt.ylabel("Frecuencia")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_hist_global.png", dpi=180)
    plt.close()

    # Histograma segmentado (gris en región de interés)
    plt.figure(figsize=(6,4))
    plt.hist(gray_segmented[gray_segmented>0].ravel(), bins=256, range=(0,255))
    plt.title("Histograma región segmentada (gris)")
    plt.xlabel("Intensidad"); plt.ylabel("Frecuencia")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_hist_segmentado.png", dpi=180)
    plt.close()

def apply_mask_to_gray(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    seg = np.zeros_like(gray)
    seg[mask > 0] = gray[mask > 0]
    return seg

# -----------------------
# Main
# -----------------------
def main():
    parser = argparse.ArgumentParser(description="Pipeline detección por color + histogramas + métricas")
    parser.add_argument("--images_dir", type=str, default="images", help="Carpeta con imágenes")
    parser.add_argument("--out_dir", type=str, default="out", help="Salida")
    parser.add_argument("--width", type=int, default=640, help="Ancho de normalización")
    # Umbrales HSV (por defecto: ejemplo para un tono 'rojo' clásico dividido o un color saturado)
    parser.add_argument("--lower", type=int, nargs=3, default=[0, 70, 50], help="HSV inferior (H S V)")
    parser.add_argument("--upper", type=int, nargs=3, default=[10, 255, 255], help="HSV superior (H S V)")
    # Morfología y contornos
    parser.add_argument("--kopen", type=int, default=3, help="Kernel open (odd)")
    parser.add_argument("--kclose", type=int, default=5, help="Kernel close (odd)")
    parser.add_argument("--iters_open", type=int, default=1, help="Iteraciones open")
    parser.add_argument("--iters_close", type=int, default=1, help="Iteraciones close")
    parser.add_argument("--min_area", type=int, default=150, help="Área mínima por contorno")
    parser.add_argument("--csv", type=str, default="out/metrics.csv", help="Archivo CSV de métricas")
    args = parser.parse_args()

    ensure_dir(args.out_dir)

    # CSV: cabecera si no existe
    write_header = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        if write_header:
            writer.writerow([
                "timestamp","imagen","lower_H","lower_S","lower_V","upper_H","upper_S","upper_V",
                "num_objetos","area_objetos_px","area_total_px","porcentaje_area_objetos","densidad_objetos"
            ])

        for fname in os.listdir(args.images_dir):
            if fname.lower().endswith((".jpg",".jpeg",".png",".bmp",".tif",".tiff")):
                in_path = os.path.join(args.images_dir, fname)
                try:
                    img_rgb, scale = load_and_normalize(in_path, args.width)
                    gray, hsv = to_gray_hsv(img_rgb)
                    mask_raw = segment_hsv(hsv, tuple(args.lower), tuple(args.upper))
                    mask_cleaned = morph_clean(mask_raw, args.kopen, args.kclose, args.iters_open, args.iters_close)

                    contours = find_objects(mask_cleaned, args.min_area)
                    boxed_bgr = cv2.cvtColor(draw_bboxes(img_rgb, contours), cv2.COLOR_RGB2BGR)
                    # Para guardar versiones BGR con OpenCV
                    base = os.path.splitext(os.path.basename(in_path))[0]
                    out_prefix = os.path.join(args.out_dir, base)
                    ensure_dir(args.out_dir)

                    # Guardar etapas y bbx
                    plot_and_save_stages(img_rgb, gray, hsv, mask_raw, mask_cleaned, cv2.cvtColor(boxed_bgr, cv2.COLOR_BGR2RGB), out_prefix)

                    # Histos
                    gray_segmented = apply_mask_to_gray(gray, mask_cleaned)
                    plot_and_save_histograms(gray, gray_segmented, out_prefix)

                    # Guardar imagen con cajas (por si la quieres en archivo aparte)
                    cv2.imwrite(f"{out_prefix}_boxed.png", boxed_bgr)

                    # Métricas
                    metrics = compute_metrics(contours, mask_cleaned, (img_rgb.shape[0], img_rgb.shape[1]))

                    # Registro CSV
                    writer.writerow([
                        datetime.now().isoformat(timespec="seconds"),
                        fname,
                        args.lower[0], args.lower[1], args.lower[2],
                        args.upper[0], args.upper[1], args.upper[2],
                        metrics["num_objetos"], metrics["area_objetos_px"], metrics["area_total_px"],
                        round(metrics["porcentaje_area_objetos"], 4),
                        f'{metrics["densidad_objetos"]:.8f}'
                    ])

                    print(f"[OK] {fname} → objetos={metrics['num_objetos']}, area%={metrics['porcentaje_area_objetos']:.2f}")
                except Exception as e:
                    print(f"[ERROR] {fname}: {e}")

if __name__ == "__main__":
    main()
