
import cv2
import numpy as np

# ==========================================
# 1. AYARLAR
# ==========================================

VIDEO_PATH = (
    "C:/Users/murat/OneDrive/Masaüstü/"
    "fire/pos/fire_pos2.avi"
)

# ATES PARAMETRELERI
LOWER_FIRE = np.array([0, 100, 150], dtype=np.uint8)
UPPER_FIRE = np.array([35, 255, 255], dtype=np.uint8)

MOTION_THRESHOLD = 15
MIN_AREA = 20

# DUMAN PARAMETRELERI
LOWER_SMOKE = np.array([0, 0, 150], dtype=np.uint8)
UPPER_SMOKE = np.array([179, 60, 255], dtype=np.uint8)

SMOKE_MOTION_THRESHOLD = 8
MIN_SMOKE_AREA_RATIO = 0.005
MIN_SMOKE_MOTION_RATIO = 0.15
MAX_SMOKE_GRADIENT = 100.0

KERNEL = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (5, 5)
)

# ==========================================
# 2. VIDEO OKUMA
# ==========================================

video = cv2.VideoCapture(VIDEO_PATH)

if not video.isOpened():
    print("Video acilamadi!")
    exit()

previous_gray = None

fps = video.get(cv2.CAP_PROP_FPS)
delay = max(1, int(1000 / fps)) if fps > 0 else 25

# ==========================================
# 3. ANA DONGU
# ==========================================

while True:

    ret, frame = video.read()

    if not ret:
        break

    result = frame.copy()

    height, width = frame.shape[:2]
    total_area = height * width

    min_smoke_area = max(
        1, int(total_area * MIN_SMOKE_AREA_RATIO)
    )

    # ======================================
    # 4. ORTAK ON ISLEME - HAFTA 5
    # ======================================

    blur = cv2.GaussianBlur(frame, (5, 5), 0)

    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)

    # ======================================
    # 5. ORTAK KARE FARKI - HAFTA 4
    # ======================================

    if previous_gray is None:
        previous_gray = gray.copy()
        continue

    diff = cv2.absdiff(gray, previous_gray)

    previous_gray = gray.copy()

    # ======================================
    # 6. ATES TESPITI
    # ======================================

    # 6.1. Renk segmentasyonu

    color_mask = cv2.inRange(
        hsv,
        LOWER_FIRE,
        UPPER_FIRE
    )

    # 6.2. Hareket maskesi

    _, motion_mask = cv2.threshold(
        diff,
        MOTION_THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )

    # 6.3. Mantiksal VE islemi

    fire_mask = cv2.bitwise_and(
        color_mask,
        motion_mask
    )

    # 6.4. Baglantili bilesen analizi

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            fire_mask,
            connectivity=8
        )
    )

    fire_detected = False
    clean_mask = np.zeros_like(fire_mask)

    for i in range(1, num_labels):

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        if area >= MIN_AREA:

            fire_detected = True

            clean_mask[labels == i] = 255

            cv2.rectangle(
                result,
                (x, y),
                (x + w, y + h),
                (0, 0, 255),
                2
            )

            cv2.putText(
                result,
                f"Ates: {area} px",
                (x, max(y - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 255),
                1
            )

    # ======================================
    # 7. DUMAN TESPITI
    # ======================================

    # 7.1. Duman renk segmentasyonu

    smoke_color_mask = cv2.inRange(
        hsv,
        LOWER_SMOKE,
        UPPER_SMOKE
    )

    # 7.2. Morfolojik gurultu temizleme

    smoke_color_mask = cv2.morphologyEx(
        smoke_color_mask,
        cv2.MORPH_OPEN,
        KERNEL
    )

    smoke_color_mask = cv2.morphologyEx(
        smoke_color_mask,
        cv2.MORPH_CLOSE,
        KERNEL
    )

    # 7.3. Duman hareket maskesi

    _, smoke_motion_mask = cv2.threshold(
        diff,
        SMOKE_MOTION_THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )

    # 7.4. Sobel kenar analizi - HAFTA 6

    sobel_x = cv2.Sobel(
        gray, cv2.CV_32F, 1, 0, ksize=3
    )

    sobel_y = cv2.Sobel(
        gray, cv2.CV_32F, 0, 1, ksize=3
    )

    gradient = cv2.magnitude(
        sobel_x,
        sobel_y
    )

    # 7.5. Baglantili bilesen analizi

    smoke_num, smoke_labels, smoke_stats, _ = (
        cv2.connectedComponentsWithStats(
            smoke_color_mask,
            connectivity=8
        )
    )

    smoke_detected = False

    clean_smoke_mask = np.zeros_like(
        smoke_color_mask
    )

    for i in range(1, smoke_num):

        x = smoke_stats[i, cv2.CC_STAT_LEFT]
        y = smoke_stats[i, cv2.CC_STAT_TOP]
        w = smoke_stats[i, cv2.CC_STAT_WIDTH]
        h = smoke_stats[i, cv2.CC_STAT_HEIGHT]
        area = smoke_stats[i, cv2.CC_STAT_AREA]

        # Kucuk bolgeleri ele

        if area < min_smoke_area:
            continue

        # Sadece ilgili bilesenin pikselleri

        region = (
            smoke_labels[y:y+h, x:x+w] == i
        )

        # Bolgesel hareket analizi

        motion_roi = smoke_motion_mask[
            y:y+h, x:x+w
        ]

        moving_pixels = np.count_nonzero(
            motion_roi[region]
        )

        motion_ratio = moving_pixels / area

        # Yeterli hareket yoksa ele

        if motion_ratio < MIN_SMOKE_MOTION_RATIO:
            continue

        # Bolgesel Sobel analizi

        gradient_roi = gradient[
            y:y+h, x:x+w
        ]

        gradient_value = np.median(
            gradient_roi[region]
        )

        # Keskin kenarli bolgeleri ele

        if gradient_value > MAX_SMOKE_GRADIENT:
            continue

        # Tum kosullari saglayan duman adayi

        smoke_detected = True

        mask_roi = clean_smoke_mask[
            y:y+h, x:x+w
        ]

        mask_roi[region] = 255

        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            result,
            f"Duman: {area} px",
            (x, max(y - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1
        )

        cv2.putText(
            result,
            f"Hareket: %{motion_ratio * 100:.1f}",
            (x, min(y + h + 15, height - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1
        )

    # ======================================
    # 8. MASKELENMIS GORUNTULER
    # ======================================

    fire_output = cv2.bitwise_and(
        frame,
        frame,
        mask=clean_mask
    )

    smoke_output = cv2.bitwise_and(
        frame,
        frame,
        mask=clean_smoke_mask
    )

    combined_mask = cv2.bitwise_or(
        clean_mask,
        clean_smoke_mask
    )

    combined_output = cv2.bitwise_and(
        frame,
        frame,
        mask=combined_mask
    )

    # ======================================
    # 9. NIHAI KARAR
    # ======================================

    if fire_detected and smoke_detected:

        status = "ATES VE DUMAN ADAYI"
        color = (0, 165, 255)

    elif fire_detected:

        status = "ATES ADAYI"
        color = (0, 0, 255)

    elif smoke_detected:

        status = "DUMAN ADAYI"
        color = (0, 255, 0)

    else:

        status = "ADAY TESPIT EDILMEDI"
        color = (255, 255, 255)

    cv2.putText(
        result,
        status,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2
    )

    # ======================================
    # 10. GORUNTULERI GOSTER
    # ======================================

    cv2.imshow("1 - Sonuc", result)

    cv2.imshow("2 - Ates Renk Maskesi", color_mask)

    cv2.imshow("3 - Ates Hareket Maskesi", motion_mask)

    cv2.imshow("4 - Ates Maskesi", clean_mask)

    cv2.imshow("5 - Duman Renk Maskesi", smoke_color_mask)

    cv2.imshow("6 - Duman Hareket Maskesi", smoke_motion_mask)

    cv2.imshow("7 - Duman Maskesi", clean_smoke_mask)

    cv2.imshow("8 - Birlesik Sonuc", combined_output)

    if cv2.waitKey(delay) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
