import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

VIDEO_PATH = Path.home() / "OneDrive" / "Masaüstü" / "fire" / "pos" / "fire_pos4.avi"
KARE_ARALIGI = 2  # Hareket için kaç kare geriye bakılacağı

# HSV sırası: renk tonu, doygunluk, parlaklık
LOWER_FIRE, UPPER_FIRE = (0, 150, 150), (30, 255, 255)
MOTION_THRESHOLD, MIN_AREA = 7, 75

LOWER_SMOKE, UPPER_SMOKE = (0, 0, 80), (179, 60, 125)
SMOKE_MOTION_THRESHOLD = 8
MIN_SMOKE_AREA_RATIO, MIN_SMOKE_MOTION_RATIO = 0.012, 0.20
MAX_SMOKE_GRADIENT = 15
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

WINDOWS = ("1 - Sonuc", "2 - Ates Renk Maskesi", "3 - Ates Hareket Maskesi",
           "4 - Ates Maskesi", "5 - Duman Renk Maskesi", "6 - Duman Hareket Maskesi",
           "7 - Duman Maskesi", "8 - Birlesik Sonuc")
RED, GREEN = (0, 0, 255), (0, 255, 0)


def kutu(cikti, x, y, w, h, yazi, renk):
    cv2.rectangle(cikti, (x, y), (x + w - 1, y + h - 1), renk, 2)
    cv2.putText(cikti, yazi, (x, max(15, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, renk, 1)


def tespit(kare, hsv, gri, fark):
    sonuc = kare.copy()
    alev_renk = cv2.inRange(hsv, LOWER_FIRE, UPPER_FIRE)
    alev_hareket = cv2.compare(fark, MOTION_THRESHOLD, cv2.CMP_GT)
    aday = cv2.bitwise_and(alev_renk, alev_hareket)
    _, etiket, istatistik, _ = cv2.connectedComponentsWithStats(aday, connectivity=8)
    alev = np.zeros_like(gri)
    for i, (x, y, w, h, alan) in enumerate(istatistik[1:], 1):
        if alan >= MIN_AREA:
            bolge = np.s_[y:y+h, x:x+w]
            alev[bolge][etiket[bolge] == i] = 255
            kutu(sonuc, x, y, w, h, f"Ates: {alan} px", RED)

    duman_renk = cv2.inRange(hsv, LOWER_SMOKE, UPPER_SMOKE)
    duman_renk = cv2.morphologyEx(duman_renk, cv2.MORPH_OPEN, KERNEL)
    duman_renk = cv2.morphologyEx(duman_renk, cv2.MORPH_CLOSE, KERNEL)
    duman_hareket = cv2.compare(fark, SMOKE_MOTION_THRESHOLD, cv2.CMP_GT)
    kenar = cv2.magnitude(cv2.Sobel(gri, cv2.CV_32F, 1, 0), cv2.Sobel(gri, cv2.CV_32F, 0, 1))
    _, etiket, istatistik, _ = cv2.connectedComponentsWithStats(duman_renk, connectivity=8)
    duman = np.zeros_like(gri)
    min_alan = max(1, int(gri.size * MIN_SMOKE_AREA_RATIO))
    for i, (x, y, w, h, alan) in enumerate(istatistik[1:], 1):
        if alan < min_alan:
            continue
        bolge = np.s_[y:y+h, x:x+w]
        piksel = etiket[bolge] == i
        oran = np.count_nonzero(duman_hareket[bolge][piksel]) / alan
        if oran >= MIN_SMOKE_MOTION_RATIO and np.median(kenar[bolge][piksel]) <= MAX_SMOKE_GRADIENT:
            duman[bolge][piksel] = 255
            kutu(sonuc, x, y, w, h, f"Duman: {alan} px %{100 * oran:.0f}", GREEN)

    alev_var, duman_var = alev.any(), duman.any()
    if alev_var and duman_var:
        yazi, renk = "ATES VE DUMAN ADAYI", (0, 165, 255)
    elif alev_var:
        yazi, renk = "ATES ADAYI", RED
    elif duman_var:
        yazi, renk = "DUMAN ADAYI", GREEN
    else:
        yazi, renk = "ADAY TESPIT EDILMEDI", (255, 255, 255)
    cv2.putText(sonuc, yazi, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 2)
    birlesik = cv2.bitwise_and(kare, kare, mask=cv2.bitwise_or(alev, duman))
    return sonuc, alev_renk, alev_hareket, alev, duman_renk, duman_hareket, duman, birlesik


def oynat(yol):
    video = cv2.VideoCapture(str(yol))
    if not video.isOpened():
        raise SystemExit(f"Video açılamadı: {yol}")
    try:
        for i, isim in enumerate(WINDOWS):
            satir, sutun = divmod(i, 4)
            cv2.namedWindow(isim, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(isim, 300, 245)
            cv2.moveWindow(isim, 10 + 320 * sutun, 10 + 300 * satir)
        fps = video.get(cv2.CAP_PROP_FPS)
        bekle = max(1, int(1000 / fps)) if fps > 0 else 25
        gecmis = deque(maxlen=KARE_ARALIGI)
        while True:
            ok, kare = video.read()
            if not ok:
                break
            yumusak = cv2.GaussianBlur(kare, (5, 5), 0)
            gri = cv2.cvtColor(yumusak, cv2.COLOR_BGR2GRAY)
            if gecmis:
                hsv = cv2.cvtColor(yumusak, cv2.COLOR_BGR2HSV)
                goruntuler = tespit(kare, hsv, gri, cv2.absdiff(gri, gecmis[0]))
                for isim, goruntu in zip(WINDOWS, goruntuler):
                    cv2.imshow(isim, goruntu)
                if cv2.waitKey(bekle) & 0xFF == ord("q"):
                    break
            gecmis.append(gri)
    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    oynat(sys.argv[1] if len(sys.argv) > 1 else VIDEO_PATH)