"""Pengukuran jarak dan dimensi subjek serta objek dari video stereo camera.

Memuat parameter kalibrasi ``stereo_params.npz``, melakukan rektifikasi epipolar,
menghitung disparity map dengan StereoSGBM, mensegmentasi objek (HSV) dan subjek
(kombinasi MOG2 + depth masking), menghitung dimensi nyata berbasis model pinhole
dengan moving average, lalu mencetak serta menyimpan tabel evaluasi ke CSV.
"""

from collections import deque
import csv
import os
import cv2
import numpy as np


# Konfigurasi input parameter kalibrasi & sumber kamera/video
PARAMS_FILE = "stereo_params.npz"
# Pilihan INPUT_MODE:
#   "LIVE_SEPARATE"     -> Langsung live dari 2 kamera terpisah (kiri & kanan)
#   "LIVE_SIDE_BY_SIDE" -> Langsung live dari 1 kamera stereo side-by-side
#   "SEPARATE"          -> Dari file video left.mp4 & right.mp4
#   "SIDE_BY_SIDE"      -> Dari 1 file video video_sbs.mp4
INPUT_MODE = "LIVE_SEPARATE"
VIDEO_SBS_PATH = "video_sbs.mp4"
VIDEO_LEFT_PATH = "left.mp4"
VIDEO_RIGHT_PATH = "right.mp4"

# Pengaturan kamera live (untuk mode LIVE_SEPARATE / LIVE_SIDE_BY_SIDE)
CAM_INDEX_LEFT = 2             # Sesuaikan dengan index kamera kiri saat kalibrasi
CAM_INDEX_RIGHT = 1            # Sesuaikan dengan index kamera kanan saat kalibrasi
CAM_INDEX_SBS = 0              # Index kamera jika memakai LIVE_SIDE_BY_SIDE
CAMERA_BACKEND = "AUTO"        # "AUTO", "DSHOW", atau "MSMF"
CAMERA_FOURCC = "MJPG"         # "MJPG" atau None
SAVE_LIVE_RECORDING = True     # Simpan rekaman live ke left.mp4 & right.mp4 (atau video_sbs.mp4)

# Ukuran asli hasil pengukuran manual untuk evaluasi otomatis (cm)
MANUAL_TINGGI_SUBJEK_CM = 175.0
MANUAL_LEBAR_OBJEK_CM = 33.5
MANUAL_TINGGI_OBJEK_CM = 44.5
EVALUATION_CSV_PATH = "hasil_evaluasi.csv"

# Parameter StereoSGBM (numDisparities harus kelipatan 16 dan > 0; blockSize ganjil)
MIN_DISPARITY = 0
NUM_DISPARITIES = 128
BLOCK_SIZE = 5
SGBM_P1 = 8 * 1 * (BLOCK_SIZE ** 2)
SGBM_P2 = 32 * 1 * (BLOCK_SIZE ** 2)
DISP12_MAX_DIFF = 1
PRE_FILTER_CAP = 63
UNIQUENESS_RATIO = 10
SPECKLE_WINDOW_SIZE = 100
SPECKLE_RANGE = 2
SGBM_MODE = cv2.StereoSGBM_MODE_SGBM_3WAY

# Batas validitas kedalaman (cm)
MIN_VALID_Z_CM = 30.0
MAX_VALID_Z_CM = 800.0
MIN_VALID_DEPTH_PIXELS = 25

# Mode deteksi subjek & objek:
#   "MANUAL" -> Tandai kotak subjek & objek secara manual dengan mouse (tekan 1 / 2)
#   "AUTO"   -> Segmentasi otomatis HSV (objek) + MOG2 & Depth Masking (subjek)
DETECTION_MODE = "MANUAL"

# Parameter segmentasi objek berbasis HSV (OpenCV: H 0..179, S 0..255, V 0..255)
# Contoh biru terang: [95, 110, 70] s/d [130, 255, 255]
# Contoh hijau terang: [35, 90, 60] s/d [85, 255, 255]
# Contoh kuning/oranye: [12, 120, 90] s/d [32, 255, 255]
LOWER_HSV = np.array([95, 110, 70], dtype=np.uint8)
UPPER_HSV = np.array([130, 255, 255], dtype=np.uint8)
ENABLE_HSV_TRACKBAR = True
MIN_OBJECT_AREA_PX = 350
OBJECT_MORPH_KERNEL_SIZE = 5

# Parameter segmentasi subjek (MOG2 + Depth Masking)
SUBJECT_MIN_Z_CM = 100.0
SUBJECT_MAX_Z_CM = 350.0
SUBJECT_SEG_MODE = "HYBRID"    # "HYBRID", "MOG2_AND_DEPTH", atau "DEPTH_ONLY"
MOG2_HISTORY = 500
MOG2_VAR_THRESHOLD = 25
MOG2_LEARNING_RATE = 0.001
MIN_SUBJECT_AREA_PX = 2500

# Stabilisasi angka & tampilan visual
MOVING_AVG_WINDOW = 20         # Disarankan 15 - 30 frame terakhir
SHOW_RECTIFICATION_CHECK = True
EPIPOLAR_LINE_STEP_PX = 40
SHOW_MASK_DEBUG = False
FRAME_DELAY_MS = 1


class MovingAverageTracker:
    """Menjaga rata-rata bergerak untuk tiap metrik pengukuran selama N frame terakhir."""

    def __init__(self, window_size: int = 20) -> None:
        if window_size < 1:
            raise ValueError("window_size harus >= 1.")
        self._buffers: dict[str, deque[float]] = {}
        self._window_size = window_size

    def update(self, key: str, value: float | None) -> float | None:
        """Menambahkan nilai baru bila valid dan mengembalikan rata-rata bergerak terkini."""
        buf = self._buffers.setdefault(key, deque(maxlen=self._window_size))
        if value is not None and np.isfinite(value):
            buf.append(float(value))
        if not buf:
            return None
        return float(sum(buf) / len(buf))

    def clear(self, *keys: str) -> None:
        """Mengosongkan buffer moving average untuk key tertentu (atau semua jika kosong)."""
        if not keys:
            self._buffers.clear()
        else:
            for key in keys:
                self._buffers.pop(key, None)


def _open_live_camera(
    index: int,
    width: int,
    height: int,
    backend_pref: str = CAMERA_BACKEND,
    fourcc: str | None = CAMERA_FOURCC,
) -> cv2.VideoCapture:
    """Membuka kamera live dengan fallback backend DSHOW/MSMF pada resolusi target."""
    pref = backend_pref.strip().upper()
    if pref == "DSHOW":
        candidates = [("DSHOW", cv2.CAP_DSHOW)]
    elif pref == "MSMF":
        candidates = [("MSMF", cv2.CAP_MSMF)]
    elif os.name == "nt":
        candidates = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]
    else:
        candidates = [("DEFAULT", cv2.CAP_ANY)]

    fallback_cap: cv2.VideoCapture | None = None
    for label, api in candidates:
        cap = cv2.VideoCapture(index, api) if api != cv2.CAP_ANY else cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            continue
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

        mean_val = -1.0
        for _ in range(5):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                mean_val = float(frame.mean())
                if mean_val > 1.0:
                    break
        if mean_val > 1.0:
            aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[KAMERA] Index {index} ({label}) aktif: {aw}x{ah}")
            if fallback_cap is not None:
                fallback_cap.release()
            return cap
        if fallback_cap is None:
            fallback_cap = cap
        else:
            cap.release()

    if fallback_cap is not None:
        return fallback_cap
    raise RuntimeError(
        f"Gagal membuka kamera live index {index}. "
        "Periksa koneksi atau ubah CAM_INDEX_* di bagian atas skrip."
    )


class StereoVideoReader:
    """Pembaca frame stereo dari file video maupun kamera live."""

    def __init__(
        self,
        input_mode: str,
        sbs_path: str,
        left_path: str,
        right_path: str,
        calib_size: tuple[int, int] = (640, 480),
        cam_index_sbs: int = CAM_INDEX_SBS,
        cam_index_left: int = CAM_INDEX_LEFT,
        cam_index_right: int = CAM_INDEX_RIGHT,
    ) -> None:
        self.mode = input_mode.strip().upper()
        self.cap_sbs: cv2.VideoCapture | None = None
        self.cap_left: cv2.VideoCapture | None = None
        self.cap_right: cv2.VideoCapture | None = None

        if self.mode == "SIDE_BY_SIDE":
            if not os.path.isfile(sbs_path):
                raise FileNotFoundError(f"File video side-by-side tidak ditemukan: '{sbs_path}'")
            self.cap_sbs = cv2.VideoCapture(sbs_path)
            if not self.cap_sbs.isOpened():
                raise RuntimeError(f"Gagal membuka video side-by-side: '{sbs_path}'")
        elif self.mode == "SEPARATE":
            if not os.path.isfile(left_path):
                raise FileNotFoundError(f"File video kiri tidak ditemukan: '{left_path}'")
            if not os.path.isfile(right_path):
                raise FileNotFoundError(f"File video kanan tidak ditemukan: '{right_path}'")
            self.cap_left = cv2.VideoCapture(left_path)
            self.cap_right = cv2.VideoCapture(right_path)
            if not self.cap_left.isOpened() or not self.cap_right.isOpened():
                raise RuntimeError("Gagal membuka salah satu file video kiri/kanan.")
        elif self.mode == "LIVE_SIDE_BY_SIDE":
            self.cap_sbs = _open_live_camera(cam_index_sbs, calib_size[0] * 2, calib_size[1])
        elif self.mode == "LIVE_SEPARATE":
            self.cap_left = _open_live_camera(cam_index_left, calib_size[0], calib_size[1])
            self.cap_right = _open_live_camera(cam_index_right, calib_size[0], calib_size[1])
        else:
            raise ValueError(
                f"INPUT_MODE tidak dikenal: '{input_mode}'. "
                "Gunakan 'LIVE_SEPARATE', 'LIVE_SIDE_BY_SIDE', 'SEPARATE', atau 'SIDE_BY_SIDE'."
            )

    def swap_live_cameras(self) -> None:
        """Menukar kamera kiri dan kanan saat mode LIVE_SEPARATE."""
        if self.mode == "LIVE_SEPARATE":
            self.cap_left, self.cap_right = self.cap_right, self.cap_left
            print("[TUKAR] Kamera kiri dan kanan ditukar.")

    def read(self) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
        """Membaca sepasang frame kiri dan kanan berikutnya."""
        if self.mode in ("SIDE_BY_SIDE", "LIVE_SIDE_BY_SIDE"):
            assert self.cap_sbs is not None
            ok, frame = self.cap_sbs.read()
            if not ok or frame is None:
                return False, None, None
            mid = frame.shape[1] // 2
            return True, frame[:, :mid].copy(), frame[:, mid : 2 * mid].copy()

        assert self.cap_left is not None and self.cap_right is not None
        ok_l, frame_l = self.cap_left.read()
        ok_r, frame_r = self.cap_right.read()
        if not ok_l or not ok_r or frame_l is None or frame_r is None:
            return False, None, None
        return True, frame_l, frame_r

    def release(self) -> None:
        """Melepaskan seluruh resource VideoCapture."""
        for cap in (self.cap_sbs, self.cap_left, self.cap_right):
            if cap is not None:
                cap.release()


def load_stereo_params(params_path: str) -> dict[str, np.ndarray | float | tuple[int, int]]:
    """Memuat matriks kalibrasi dan peta rektifikasi dari file .npz."""
    if not os.path.isfile(params_path):
        raise FileNotFoundError(
            f"File parameter '{params_path}' tidak ditemukan. "
            "Jalankan '1_kalibrasi_stereo.py' terlebih dahulu."
        )

    with np.load(params_path) as data:
        required = ("P1", "P2", "map1_l", "map2_l", "map1_r", "map2_r", "image_size")
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"File '{params_path}' tidak lengkap, key hilang: {missing}")

        p1 = data["P1"]
        p2 = data["P2"]
        fx = float(p1[0, 0])
        fy = float(p1[1, 1])
        baseline_mm = abs(float(p2[0, 3]) / fx) if fx != 0.0 else 0.0
        baseline_cm = baseline_mm / 10.0
        img_size_arr = data["image_size"]

        return {
            "P1": p1,
            "P2": p2,
            "fx": fx,
            "fy": fy,
            "baseline_mm": baseline_mm,
            "baseline_cm": baseline_cm,
            "map1_l": data["map1_l"],
            "map2_l": data["map2_l"],
            "map1_r": data["map1_r"],
            "map2_r": data["map2_r"],
            "image_size": (int(img_size_arr[0]), int(img_size_arr[1])),
        }


def create_sgbm_matcher() -> cv2.StereoSGBM:
    """Membuat instance StereoSGBM dengan validasi parameter dasar."""
    if NUM_DISPARITIES <= 0 or NUM_DISPARITIES % 16 != 0:
        raise ValueError("NUM_DISPARITIES harus bernilai positif dan kelipatan 16.")
    if BLOCK_SIZE < 1 or BLOCK_SIZE % 2 == 0:
        raise ValueError("BLOCK_SIZE harus bilangan ganjil >= 1.")
    if SGBM_P2 <= SGBM_P1:
        raise ValueError("SGBM_P2 harus lebih besar daripada SGBM_P1.")

    return cv2.StereoSGBM_create(
        minDisparity=MIN_DISPARITY,
        numDisparities=NUM_DISPARITIES,
        blockSize=BLOCK_SIZE,
        P1=SGBM_P1,
        P2=SGBM_P2,
        disp12MaxDiff=DISP12_MAX_DIFF,
        preFilterCap=PRE_FILTER_CAP,
        uniquenessRatio=UNIQUENESS_RATIO,
        speckleWindowSize=SPECKLE_WINDOW_SIZE,
        speckleRange=SPECKLE_RANGE,
        mode=SGBM_MODE,
    )


def create_rectification_check_view(
    rect_left: np.ndarray,
    rect_right: np.ndarray,
    line_step_px: int = EPIPOLAR_LINE_STEP_PX,
) -> np.ndarray:
    """Menggabungkan citra kiri-kanan dengan garis hijau horizontal tiap interval piksel."""
    combined = np.hstack((rect_left, rect_right))
    height, width = combined.shape[:2]
    for y in range(0, height, line_step_px):
        cv2.line(combined, (0, y), (width - 1, y), (0, 255, 0), 1)
    return combined


def compute_disparity_and_depth(
    rect_left: np.ndarray,
    rect_right: np.ndarray,
    sgbm: cv2.StereoSGBM,
    focal_px: float,
    baseline_cm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Menghitung peta disparity (float32) dan peta kedalaman Z (cm)."""
    gray_l = cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)

    # StereoSGBM mengembalikan disparity bertipe int16 dengan skala 16x
    disp_raw = sgbm.compute(gray_l, gray_r)
    disparity = disp_raw.astype(np.float32) / 16.0

    depth_cm = np.zeros_like(disparity, dtype=np.float32)
    valid = disparity > max(0.0, float(MIN_DISPARITY))
    depth_cm[valid] = (focal_px * baseline_cm) / disparity[valid]
    return disparity, depth_cm


def create_disparity_colormap(
    disparity: np.ndarray,
    min_disparity: int = MIN_DISPARITY,
    num_disparities: int = NUM_DISPARITIES,
) -> np.ndarray:
    """Mengubah peta disparity ke visualisasi warna COLORMAP_JET dengan invalid hitam."""
    norm = np.clip(
        (disparity - float(min_disparity)) / float(num_disparities) * 255.0,
        0.0,
        255.0,
    ).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    invalid_mask = disparity <= max(0.0, float(min_disparity))
    colored[invalid_mask] = (0, 0, 0)
    return colored


def init_hsv_trackbars(
    window_name: str,
    lower_hsv: np.ndarray,
    upper_hsv: np.ndarray,
) -> None:
    """Membuat jendela trackbar kalibrasi rentang warna HSV secara interaktif."""
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("H Min", window_name, int(lower_hsv[0]), 179, lambda _: None)
    cv2.createTrackbar("H Max", window_name, int(upper_hsv[0]), 179, lambda _: None)
    cv2.createTrackbar("S Min", window_name, int(lower_hsv[1]), 255, lambda _: None)
    cv2.createTrackbar("S Max", window_name, int(upper_hsv[1]), 255, lambda _: None)
    cv2.createTrackbar("V Min", window_name, int(lower_hsv[2]), 255, lambda _: None)
    cv2.createTrackbar("V Max", window_name, int(upper_hsv[2]), 255, lambda _: None)


def read_hsv_trackbars(window_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Membaca nilai trackbar HSV saat ini dengan batas min <= max agar selalu valid."""
    h1 = cv2.getTrackbarPos("H Min", window_name)
    h2 = cv2.getTrackbarPos("H Max", window_name)
    s1 = cv2.getTrackbarPos("S Min", window_name)
    s2 = cv2.getTrackbarPos("S Max", window_name)
    v1 = cv2.getTrackbarPos("V Min", window_name)
    v2 = cv2.getTrackbarPos("V Max", window_name)

    lower = np.array([min(h1, h2), min(s1, s2), min(v1, v2)], dtype=np.uint8)
    upper = np.array([max(h1, h2), max(s1, s2), max(v1, v2)], dtype=np.uint8)
    return lower, upper


def extract_median_depth_in_contour(
    contour: np.ndarray,
    bbox: tuple[int, int, int, int],
    depth_cm: np.ndarray,
    min_z_cm: float,
    max_z_cm: float,
    min_valid_pixels: int = MIN_VALID_DEPTH_PIXELS,
) -> float | None:
    """Menghitung jarak median Z (cm) dari piksel depth yang valid di dalam area kontur."""
    x, y, w, h = bbox
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    shifted_contour = contour - np.array([[[x, y]]], dtype=contour.dtype)
    cv2.drawContours(roi_mask, [shifted_contour], -1, 255, thickness=cv2.FILLED)

    depth_roi = depth_cm[y : y + h, x : x + w]
    valid = (roi_mask == 255) & (depth_roi >= min_z_cm) & (depth_roi <= max_z_cm)
    valid_depths = depth_roi[valid]

    if valid_depths.size < min_valid_pixels:
        return None
    return float(np.median(valid_depths))


def pixels_to_cm(
    w_px: int,
    h_px: int,
    z_cm: float,
    fx: float,
    fy: float,
) -> tuple[float, float]:
    """Mengonversi lebar dan tinggi piksel menjadi ukuran nyata (cm) berbasis model pinhole."""
    width_cm = (float(w_px) * z_cm) / fx
    height_cm = (float(h_px) * z_cm) / fy
    return width_cm, height_cm


def segment_object_hsv(
    rect_left: np.ndarray,
    depth_cm: np.ndarray,
    lower_hsv: np.ndarray,
    upper_hsv: np.ndarray,
    fx: float,
    fy: float,
    min_area_px: int = MIN_OBJECT_AREA_PX,
    morph_kernel_size: int = OBJECT_MORPH_KERNEL_SIZE,
) -> tuple[dict[str, float | tuple[int, int, int, int]] | None, np.ndarray]:
    """Mendeteksi objek berwarna kontras via HSV thresholding dan menghitung dimensinya."""
    blurred = cv2.GaussianBlur(rect_left, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_hsv, upper_hsv)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (morph_kernel_size, morph_kernel_size),
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area_px:
        return None, mask

    bbox = cv2.boundingRect(largest)
    z_obj = extract_median_depth_in_contour(
        largest,
        bbox,
        depth_cm,
        MIN_VALID_Z_CM,
        MAX_VALID_Z_CM,
    )
    if z_obj is None:
        return None, mask

    _, _, w, h = bbox
    width_cm, height_cm = pixels_to_cm(w, h, z_obj, fx, fy)
    return {
        "bbox": bbox,
        "z_cm": z_obj,
        "width_cm": width_cm,
        "height_cm": height_cm,
    }, mask


def _largest_contour_above_area(
    mask: np.ndarray,
    min_area: int,
) -> tuple[np.ndarray, tuple[int, int, int, int], float] | None:
    """Mengembalikan kontur terbesar beserta bounding box dan luasnya jika >= min_area."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    if area < min_area:
        return None
    return largest, cv2.boundingRect(largest), area


def segment_subject(
    rect_left: np.ndarray,
    depth_cm: np.ndarray,
    mog2: cv2.BackgroundSubtractorMOG2,
    fy: float,
    seg_mode: str = SUBJECT_SEG_MODE,
    min_z_cm: float = SUBJECT_MIN_Z_CM,
    max_z_cm: float = SUBJECT_MAX_Z_CM,
    min_area_px: int = MIN_SUBJECT_AREA_PX,
    learning_rate: float = MOG2_LEARNING_RATE,
) -> tuple[dict[str, float | tuple[int, int, int, int]] | None, np.ndarray]:
    """Mensegmentasi tubuh utuh subjek dengan kombinasi MOG2 dan Depth Masking."""
    depth_mask = ((depth_cm >= min_z_cm) & (depth_cm <= max_z_cm)).astype(np.uint8) * 255
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 17))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    depth_clean = cv2.morphologyEx(depth_mask, cv2.MORPH_CLOSE, close_kernel)
    depth_clean = cv2.morphologyEx(depth_clean, cv2.MORPH_OPEN, open_kernel)

    mode = seg_mode.strip().upper()
    if mode == "DEPTH_ONLY":
        selected_mask = depth_clean
        candidate = _largest_contour_above_area(selected_mask, min_area_px)
    else:
        raw_fg = mog2.apply(rect_left, learningRate=learning_rate)
        # Nilai 127 pada MOG2 adalah bayangan; hanya nilai 255 yang diambil sebagai foreground
        fg_binary = np.where(raw_fg >= 200, 255, 0).astype(np.uint8)
        fg_clean = cv2.morphologyEx(fg_binary, cv2.MORPH_OPEN, open_kernel)
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, close_kernel)

        if mode == "MOG2_AND_DEPTH":
            selected_mask = cv2.bitwise_and(depth_clean, fg_clean)
            candidate = _largest_contour_above_area(selected_mask, min_area_px)
        elif mode == "HYBRID":
            dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            fg_dilated = cv2.dilate(fg_clean, dilate_kernel)
            hybrid_mask = cv2.bitwise_and(depth_clean, fg_dilated)

            depth_cand = _largest_contour_above_area(depth_clean, min_area_px)
            hybrid_cand = _largest_contour_above_area(hybrid_mask, min_area_px)

            frame_w = rect_left.shape[1]
            # Gunakan hybrid bila menangkap tubuh utuh atau saat latar/lantai ikut masuk depth_mask,
            # namun pertahankan depth_mask jika subjek diam sehingga MOG2 hanya menangkap gerak kecil.
            if hybrid_cand is not None and (
                depth_cand is None
                or depth_cand[1][2] > int(0.65 * frame_w)
                or hybrid_cand[1][3] >= int(0.65 * depth_cand[1][3])
            ):
                selected_mask = hybrid_mask
                candidate = hybrid_cand
            else:
                selected_mask = depth_clean
                candidate = depth_cand
        else:
            raise ValueError(
                f"SUBJECT_SEG_MODE tidak dikenal: '{seg_mode}'. "
                "Gunakan 'HYBRID', 'MOG2_AND_DEPTH', atau 'DEPTH_ONLY'."
            )

    if candidate is None:
        return None, selected_mask

    contour, bbox, _ = candidate
    z_subj = extract_median_depth_in_contour(
        contour,
        bbox,
        depth_cm,
        min_z_cm,
        max_z_cm,
    )
    if z_subj is None:
        return None, selected_mask

    _, _, _, h = bbox
    height_cm = (float(h) * z_subj) / fy
    return {
        "bbox": bbox,
        "z_cm": z_subj,
        "height_cm": height_cm,
    }, selected_mask


def measure_manual_roi(
    bbox: tuple[int, int, int, int],
    depth_cm: np.ndarray,
    fx: float,
    fy: float,
    min_z_cm: float = MIN_VALID_Z_CM,
    max_z_cm: float = MAX_VALID_Z_CM,
    min_valid_pixels: int = MIN_VALID_DEPTH_PIXELS,
) -> dict[str, float | tuple[int, int, int, int]] | None:
    """Menghitung jarak median Z dan ukuran nyata (cm) pada bounding box yang ditandai manual."""
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        return None
    depth_roi = depth_cm[y : y + h, x : x + w]
    valid = (depth_roi >= min_z_cm) & (depth_roi <= max_z_cm)
    valid_depths = depth_roi[valid]
    if valid_depths.size < min_valid_pixels:
        return None

    z_cm = float(np.median(valid_depths))
    width_cm, height_cm = pixels_to_cm(w, h, z_cm, fx, fy)
    return {
        "bbox": bbox,
        "z_cm": z_cm,
        "width_cm": width_cm,
        "height_cm": height_cm,
    }


def select_roi_interactive(title: str, frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Membuka jendela pemilihan kotak manual (ROI) dan mengembalikan (x, y, w, h) jika valid."""
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    roi = cv2.selectROI(title, frame, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)
    x, y, w, h = (int(v) for v in roi)
    if w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


def draw_labeled_box(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    color: tuple[int, int, int],
    lines: list[str],
) -> None:
    """Menggambar bounding box beserta label teks berlatar gelap agar kontras terbaca."""
    x, y, w, h = bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2
    line_heights: list[int] = []
    max_text_w = 0
    for text in lines:
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        max_text_w = max(max_text_w, tw)
        line_heights.append(th)

    pad = 6
    line_gap = 6
    panel_h = sum(line_heights) + line_gap * (len(lines) - 1) + 2 * pad
    panel_w = max_text_w + 2 * pad

    panel_x = max(0, min(x, frame.shape[1] - panel_w - 1))
    panel_y = y - panel_h - 4 if y - panel_h - 4 >= 0 else y + 4

    cv2.rectangle(
        frame,
        (panel_x, panel_y),
        (panel_x + panel_w, min(frame.shape[0] - 1, panel_y + panel_h)),
        (20, 20, 20),
        cv2.FILLED,
    )
    cv2.rectangle(
        frame,
        (panel_x, panel_y),
        (panel_x + panel_w, min(frame.shape[0] - 1, panel_y + panel_h)),
        color,
        1,
    )

    cursor_y = panel_y + pad
    for text, th in zip(lines, line_heights):
        cursor_y += th
        cv2.putText(
            frame,
            text,
            (panel_x + pad, cursor_y),
            font,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        cursor_y += line_gap


def build_evaluation_rows(
    manual_values: dict[str, float],
    recorded_samples: dict[str, list[float]],
) -> list[dict[str, str]]:
    """Menyusun baris tabel evaluasi perbandingan ukuran manual dan hasil program."""
    labels = [
        ("tinggi_subjek", "Tinggi Subjek"),
        ("lebar_objek", "Lebar Objek"),
        ("tinggi_objek", "Tinggi Objek"),
    ]
    rows: list[dict[str, str]] = []

    for key, display_name in labels:
        manual_cm = float(manual_values[key])
        samples = recorded_samples.get(key, [])
        if samples:
            mean_cm = float(np.mean(samples))
            diff_cm = abs(mean_cm - manual_cm)
            error_pct = (diff_cm / manual_cm * 100.0) if manual_cm > 0 else 0.0
            rows.append({
                "Parameter": display_name,
                "Ukuran Manual (cm)": f"{manual_cm:.2f}",
                "Rata-rata Ukuran Program (cm)": f"{mean_cm:.2f}",
                "Selisih (cm)": f"{diff_cm:.2f}",
                "Persentase Error (%)": f"{error_pct:.2f}",
            })
        else:
            rows.append({
                "Parameter": display_name,
                "Ukuran Manual (cm)": f"{manual_cm:.2f}",
                "Rata-rata Ukuran Program (cm)": "N/A",
                "Selisih (cm)": "N/A",
                "Persentase Error (%)": "N/A",
            })

    return rows


def print_and_save_evaluation(
    rows: list[dict[str, str]],
    recorded_samples: dict[str, list[float]],
    csv_path: str,
) -> None:
    """Mencetak tabel evaluasi di terminal dan menyimpannya ke file CSV."""
    headers = [
        "Parameter",
        "Ukuran Manual (cm)",
        "Rata-rata Ukuran Program (cm)",
        "Selisih (cm)",
        "Persentase Error (%)",
    ]

    col_widths = [
        max(len(h), *(len(row[h]) for row in rows))
        for h in headers
    ]

    def fmt_row(values: list[str]) -> str:
        return " | ".join(val.ljust(w) for val, w in zip(values, col_widths))

    separator = "-+-".join("-" * w for w in col_widths)
    print("\nTABEL EVALUASI PENGUKURAN STEREO CAMERA")
    print(separator)
    print(fmt_row(headers))
    print(separator)
    for row in rows:
        print(fmt_row([row[h] for h in headers]))
    print(separator)

    z_subj_list = recorded_samples.get("z_subjek", [])
    z_obj_list = recorded_samples.get("z_objek", [])
    if z_subj_list:
        print(f"Rata-rata jarak subjek (Z) : {np.mean(z_subj_list):.2f} cm ({len(z_subj_list)} frame valid)")
    if z_obj_list:
        print(f"Rata-rata jarak objek  (Z) : {np.mean(z_obj_list):.2f} cm ({len(z_obj_list)} frame valid)")

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Hasil evaluasi disimpan ke '{csv_path}'.")


def run_measurement(
    params_file: str = PARAMS_FILE,
    input_mode: str = INPUT_MODE,
    video_sbs_path: str = VIDEO_SBS_PATH,
    video_left_path: str = VIDEO_LEFT_PATH,
    video_right_path: str = VIDEO_RIGHT_PATH,
    manual_tinggi_subjek_cm: float = MANUAL_TINGGI_SUBJEK_CM,
    manual_lebar_objek_cm: float = MANUAL_LEBAR_OBJEK_CM,
    manual_tinggi_objek_cm: float = MANUAL_TINGGI_OBJEK_CM,
    evaluation_csv_path: str = EVALUATION_CSV_PATH,
    lower_hsv: np.ndarray = LOWER_HSV,
    upper_hsv: np.ndarray = UPPER_HSV,
    enable_hsv_trackbar: bool = ENABLE_HSV_TRACKBAR,
    detection_mode: str = DETECTION_MODE,
    subject_seg_mode: str = SUBJECT_SEG_MODE,
    show_rectification_check: bool = SHOW_RECTIFICATION_CHECK,
    show_mask_debug: bool = SHOW_MASK_DEBUG,
    show_windows: bool = True,
    frame_delay_ms: int = FRAME_DELAY_MS,
) -> list[dict[str, str]]:
    """Menjalankan pipeline pengukuran video stereo dan evaluasi akhir."""
    params = load_stereo_params(params_file)
    fx = float(params["fx"])
    fy = float(params["fy"])
    baseline_cm = float(params["baseline_cm"])
    calib_size = params["image_size"]
    map1_l, map2_l = params["map1_l"], params["map2_l"]
    map1_r, map2_r = params["map1_r"], params["map2_r"]

    print(
        f"Parameter stereo dimuat | f=({fx:.2f}, {fy:.2f}) px | "
        f"Baseline={baseline_cm:.2f} cm | Resolusi={calib_size[0]}x{calib_size[1]}"
    )

    reader = StereoVideoReader(
        input_mode,
        video_sbs_path,
        video_left_path,
        video_right_path,
        calib_size=calib_size,
    )
    writer_sbs: cv2.VideoWriter | None = None
    writer_left: cv2.VideoWriter | None = None
    writer_right: cv2.VideoWriter | None = None
    is_live_mode = input_mode.strip().upper() in ("LIVE_SEPARATE", "LIVE_SIDE_BY_SIDE")
    if is_live_mode and SAVE_LIVE_RECORDING:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        if input_mode.strip().upper() == "LIVE_SIDE_BY_SIDE":
            writer_sbs = cv2.VideoWriter(video_sbs_path, fourcc, 20.0, (calib_size[0] * 2, calib_size[1]))
        else:
            writer_left = cv2.VideoWriter(video_left_path, fourcc, 20.0, calib_size)
            writer_right = cv2.VideoWriter(video_right_path, fourcc, 20.0, calib_size)
    sgbm = create_sgbm_matcher()
    mog2 = cv2.createBackgroundSubtractorMOG2(
        history=MOG2_HISTORY,
        varThreshold=MOG2_VAR_THRESHOLD,
        detectShadows=True,
    )
    tracker = MovingAverageTracker(window_size=MOVING_AVG_WINDOW)

    recorded_samples: dict[str, list[float]] = {
        "tinggi_subjek": [],
        "lebar_objek": [],
        "tinggi_objek": [],
        "z_subjek": [],
        "z_objek": [],
    }

    main_win = "Pengukuran Subjek & Objek (Stereo)"
    disp_win = "Disparity Map (COLORMAP_JET)"
    rect_win = "Rectification Check (Garis Epipolar 40 px)"
    hsv_win = "HSV Calibration"
    mask_win = "Debug Mask (Kiri: Objek HSV | Kanan: Subjek)"

    if show_windows:
        cv2.namedWindow(main_win, cv2.WINDOW_NORMAL)
        cv2.namedWindow(disp_win, cv2.WINDOW_NORMAL)
        if show_rectification_check:
            cv2.namedWindow(rect_win, cv2.WINDOW_NORMAL)
        if enable_hsv_trackbar:
            init_hsv_trackbars(hsv_win, lower_hsv, upper_hsv)
        if show_mask_debug:
            cv2.namedWindow(mask_win, cv2.WINDOW_NORMAL)

    cur_lower_hsv = lower_hsv.copy()
    cur_upper_hsv = upper_hsv.copy()
    cur_det_mode = detection_mode.strip().upper()
    if cur_det_mode not in ("MANUAL", "AUTO"):
        raise ValueError("DETECTION_MODE harus 'MANUAL' atau 'AUTO'.")

    manual_subj_bbox: tuple[int, int, int, int] | None = None
    manual_obj_bbox: tuple[int, int, int, int] | None = None
    paused = False
    frame_idx = 0
    cached_outputs: dict[str, np.ndarray] = {}

    if show_windows:
        print("\nKontrol Pengukuran:")
        print("  [1] : Tandai kotak SUBJEK secara manual (drag lalu ENTER/SPASI)")
        print("  [2] : Tandai kotak OBJEK secara manual (drag lalu ENTER/SPASI)")
        print("  [0] : Hapus tanda kotak manual")
        print("  [t] : Ganti mode MANUAL <-> AUTO")
        print("  [x] : Tukar kamera kiri & kanan (mode LIVE_SEPARATE)")
        print("  [p] : Pause / Resume   [r] : Toggle Rectify Check   [m] : Toggle Mask")
        print("  [q] : Selesai & simpan hasil_evaluasi.csv\n")

    try:
        while True:
            if not paused or not cached_outputs:
                ok, frame_l, frame_r = reader.read()
                if not ok or frame_l is None or frame_r is None:
                    break
                frame_idx += 1

                frame_size = (frame_l.shape[1], frame_l.shape[0])
                if frame_size != calib_size:
                    raise ValueError(
                        f"Resolusi frame video ({frame_size[0]}x{frame_size[1]}) tidak sama "
                        f"dengan resolusi kalibrasi ({calib_size[0]}x{calib_size[1]})."
                    )

                if writer_sbs is not None:
                    writer_sbs.write(np.hstack((frame_l, frame_r)))
                if writer_left is not None and writer_right is not None:
                    writer_left.write(frame_l)
                    writer_right.write(frame_r)

                rect_l = cv2.remap(frame_l, map1_l, map2_l, cv2.INTER_LINEAR)
                rect_r = cv2.remap(frame_r, map1_r, map2_r, cv2.INTER_LINEAR)

                if show_windows and enable_hsv_trackbar:
                    if cv2.getWindowProperty(hsv_win, cv2.WND_PROP_VISIBLE) >= 1:
                        cur_lower_hsv, cur_upper_hsv = read_hsv_trackbars(hsv_win)

                disparity, depth_cm = compute_disparity_and_depth(
                    rect_l,
                    rect_r,
                    sgbm,
                    fx,
                    baseline_cm,
                )

                if cur_det_mode == "MANUAL":
                    obj_res = (
                        measure_manual_roi(manual_obj_bbox, depth_cm, fx, fy)
                        if manual_obj_bbox is not None
                        else None
                    )
                    subj_res = (
                        measure_manual_roi(manual_subj_bbox, depth_cm, fx, fy)
                        if manual_subj_bbox is not None
                        else None
                    )
                    obj_mask = np.zeros(rect_l.shape[:2], dtype=np.uint8)
                    subj_mask = np.zeros(rect_l.shape[:2], dtype=np.uint8)
                    if manual_obj_bbox is not None:
                        ox, oy, ow, oh = manual_obj_bbox
                        obj_mask[oy : oy + oh, ox : ox + ow] = 255
                    if manual_subj_bbox is not None:
                        sx, sy, sw, sh = manual_subj_bbox
                        subj_mask[sy : sy + sh, sx : sx + sw] = 255
                else:
                    obj_res, obj_mask = segment_object_hsv(
                        rect_l,
                        depth_cm,
                        cur_lower_hsv,
                        cur_upper_hsv,
                        fx,
                        fy,
                    )
                    subj_res, subj_mask = segment_subject(
                        rect_l,
                        depth_cm,
                        mog2,
                        fy,
                        seg_mode=subject_seg_mode,
                    )

                z_subj_smooth = tracker.update("z_subjek", subj_res["z_cm"] if subj_res else None)
                h_subj_smooth = tracker.update("tinggi_subjek", subj_res["height_cm"] if subj_res else None)
                z_obj_smooth = tracker.update("z_objek", obj_res["z_cm"] if obj_res else None)
                w_obj_smooth = tracker.update("lebar_objek", obj_res["width_cm"] if obj_res else None)
                h_obj_smooth = tracker.update("tinggi_objek", obj_res["height_cm"] if obj_res else None)

                if subj_res is not None:
                    recorded_samples["z_subjek"].append(float(subj_res["z_cm"]))
                    recorded_samples["tinggi_subjek"].append(float(subj_res["height_cm"]))
                if obj_res is not None:
                    recorded_samples["z_objek"].append(float(obj_res["z_cm"]))
                    recorded_samples["lebar_objek"].append(float(obj_res["width_cm"]))
                    recorded_samples["tinggi_objek"].append(float(obj_res["height_cm"]))

                vis_main = rect_l.copy()
                if subj_res is not None and z_subj_smooth is not None and h_subj_smooth is not None:
                    draw_labeled_box(
                        vis_main,
                        subj_res["bbox"],  # type: ignore[arg-type]
                        (0, 255, 0),
                        [
                            f"Subjek | Z: {z_subj_smooth:.1f} cm",
                            f"Tinggi: {h_subj_smooth:.1f} cm",
                        ],
                    )
                if obj_res is not None and z_obj_smooth is not None and w_obj_smooth is not None and h_obj_smooth is not None:
                    draw_labeled_box(
                        vis_main,
                        obj_res["bbox"],  # type: ignore[arg-type]
                        (0, 255, 255),
                        [
                            f"Objek | Z: {z_obj_smooth:.1f} cm",
                            f"Ukuran: {w_obj_smooth:.1f} x {h_obj_smooth:.1f} cm",
                        ],
                    )

                if cur_det_mode == "MANUAL":
                    hud = (
                        f"Frame:{frame_idx} | Mode:MANUAL | [1] Subjek [2] Objek [0] Reset [t] Auto [q] Selesai"
                    )
                else:
                    hud = (
                        f"Frame:{frame_idx} | Mode:AUTO({subject_seg_mode}) | [1/2] Manual [t] Mode [p] Pause [q] Selesai"
                    )
                (hud_w, hud_h), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                hud_y = vis_main.shape[0] - 10
                cv2.rectangle(vis_main, (6, hud_y - hud_h - 8), (16 + hud_w, hud_y + 6), (20, 20, 20), cv2.FILLED)
                cv2.putText(
                    vis_main,
                    hud,
                    (11, hud_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

                cached_outputs = {
                    "rect_l": rect_l,
                    "main": vis_main,
                    "disp": create_disparity_colormap(disparity),
                    "rect": create_rectification_check_view(rect_l, rect_r),
                    "obj_mask": obj_mask,
                    "mask_pair": np.hstack((obj_mask, subj_mask)),
                }

            elif show_windows and enable_hsv_trackbar and "rect_l" in cached_outputs:
                if cv2.getWindowProperty(hsv_win, cv2.WND_PROP_VISIBLE) >= 1:
                    cur_lower_hsv, cur_upper_hsv = read_hsv_trackbars(hsv_win)
                    hsv_blur = cv2.GaussianBlur(cached_outputs["rect_l"], (5, 5), 0)
                    hsv_img = cv2.cvtColor(hsv_blur, cv2.COLOR_BGR2HSV)
                    cached_outputs["obj_mask"] = cv2.inRange(hsv_img, cur_lower_hsv, cur_upper_hsv)

            if show_windows:
                cv2.imshow(main_win, cached_outputs["main"])
                cv2.imshow(disp_win, cached_outputs["disp"])
                if show_rectification_check:
                    cv2.imshow(rect_win, cached_outputs["rect"])
                if enable_hsv_trackbar and cv2.getWindowProperty(hsv_win, cv2.WND_PROP_VISIBLE) >= 1:
                    cv2.imshow(hsv_win, cached_outputs["obj_mask"])
                if show_mask_debug:
                    cv2.imshow(mask_win, cached_outputs["mask_pair"])

                key = cv2.waitKey(30 if paused else frame_delay_ms) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(main_win, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("p"):
                    paused = not paused
                elif key == ord("r"):
                    show_rectification_check = not show_rectification_check
                    if show_rectification_check:
                        cv2.namedWindow(rect_win, cv2.WINDOW_NORMAL)
                    else:
                        cv2.destroyWindow(rect_win)
                elif key == ord("m"):
                    show_mask_debug = not show_mask_debug
                    if show_mask_debug:
                        cv2.namedWindow(mask_win, cv2.WINDOW_NORMAL)
                    else:
                        cv2.destroyWindow(mask_win)
                elif key == ord("1") and "rect_l" in cached_outputs:
                    roi = select_roi_interactive("Tandai SUBJEK (Drag lalu ENTER/SPASI, C batal)", cached_outputs["rect_l"])
                    if roi is not None:
                        manual_subj_bbox = roi
                        cur_det_mode = "MANUAL"
                        tracker.clear("z_subjek", "tinggi_subjek")
                        print(f"[MANUAL] Kotak Subjek ditandai: {roi}")
                elif key == ord("2") and "rect_l" in cached_outputs:
                    roi = select_roi_interactive("Tandai OBJEK (Drag lalu ENTER/SPASI, C batal)", cached_outputs["rect_l"])
                    if roi is not None:
                        manual_obj_bbox = roi
                        cur_det_mode = "MANUAL"
                        tracker.clear("z_objek", "lebar_objek", "tinggi_objek")
                        print(f"[MANUAL] Kotak Objek ditandai: {roi}")
                elif key == ord("0"):
                    manual_subj_bbox = None
                    manual_obj_bbox = None
                    tracker.clear()
                    print("[RESET] Kotak manual dihapus.")
                elif key == ord("t"):
                    cur_det_mode = "AUTO" if cur_det_mode == "MANUAL" else "MANUAL"
                    tracker.clear()
                    print(f"[MODE] Beralih ke mode {cur_det_mode}")
                elif key == ord("x"):
                    reader.swap_live_cameras()
                elif key == ord("c") and enable_hsv_trackbar:
                    print(
                        f"Nilai HSV saat ini -> LOWER_HSV={cur_lower_hsv.tolist()}, "
                        f"UPPER_HSV={cur_upper_hsv.tolist()}"
                    )
    finally:
        reader.release()
        for writer in (writer_sbs, writer_left, writer_right):
            if writer is not None:
                writer.release()
        if show_windows:
            cv2.destroyAllWindows()

    if enable_hsv_trackbar and show_windows:
        print(
            f"\nNilai HSV terakhir: LOWER_HSV = np.array({cur_lower_hsv.tolist()}, dtype=np.uint8), "
            f"UPPER_HSV = np.array({cur_upper_hsv.tolist()}, dtype=np.uint8)"
        )

    manual_values = {
        "tinggi_subjek": manual_tinggi_subjek_cm,
        "lebar_objek": manual_lebar_objek_cm,
        "tinggi_objek": manual_tinggi_objek_cm,
    }
    rows = build_evaluation_rows(manual_values, recorded_samples)
    print_and_save_evaluation(rows, recorded_samples, evaluation_csv_path)
    return rows


if __name__ == "__main__":
    run_measurement()
