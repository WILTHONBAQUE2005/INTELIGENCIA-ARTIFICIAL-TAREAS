# hsv_tuner.py
import cv2
import numpy as np

def nothing(x): pass

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Afinador de umbrales HSV con trackbars")
    parser.add_argument("--image", type=str, required=True, help="Ruta a la imagen")
    parser.add_argument("--width", type=int, default=640, help="Ancho de normalización")
    args = parser.parse_args()

    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        raise FileNotFoundError(f"No se puede abrir {args.image}")
    h, w = img_bgr.shape[:2]
    scale = args.width / float(w)
    img_bgr = cv2.resize(img_bgr, (args.width, int(h*scale)), interpolation=cv2.INTER_AREA)

    img_hsv = cv2.cvtColor(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), cv2.COLOR_RGB2HSV)

    cv2.namedWindow("Tuner", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Tuner", 600, 400)

    # Trackbars: H 0-179, S 0-255, V 0-255
    cv2.createTrackbar("H_low",  "Tuner", 0,   179, nothing)
    cv2.createTrackbar("S_low",  "Tuner", 70,  255, nothing)
    cv2.createTrackbar("V_low",  "Tuner", 50,  255, nothing)
    cv2.createTrackbar("H_high", "Tuner", 10,  179, nothing)
    cv2.createTrackbar("S_high", "Tuner", 255, 255, nothing)
    cv2.createTrackbar("V_high", "Tuner", 255, 255, nothing)

    while True:
        hl = cv2.getTrackbarPos("H_low",  "Tuner")
        sl = cv2.getTrackbarPos("S_low",  "Tuner")
        vl = cv2.getTrackbarPos("V_low",  "Tuner")
        hh = cv2.getTrackbarPos("H_high", "Tuner")
        sh = cv2.getTrackbarPos("S_high", "Tuner")
        vh = cv2.getTrackbarPos("V_high", "Tuner")

        lower = np.array([hl, sl, vl], dtype=np.uint8)
        upper = np.array([hh, sh, vh], dtype=np.uint8)

        mask = cv2.inRange(img_hsv, lower, upper)
        preview = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)

        stacked = np.hstack([img_bgr, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), preview])

        cv2.imshow("Tuner", stacked)
        key = cv2.waitKey(20) & 0xFF
        if key == 27 or key == ord('q'):  # ESC o q para salir
            print("Valores HSV seleccionados:")
            print("lower:", lower.tolist())
            print("upper:", upper.tolist())
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
