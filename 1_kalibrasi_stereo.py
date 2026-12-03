"""Kalibrasi stereo camera menggunakan papan catur (chessboard) dan OpenCV.

Membaca pasangan gambar kalibrasi kiri-kanan (terpisah atau side-by-side),
melakukan kalibrasi intrinsik dan stereo dengan flag CALIB_FIX_INTRINSIC,
menghitung matriks rektifikasi serta peta remapping, lalu menyimpannya ke
file ``stereo_params.npz``.
"""

import os
import time
import cv2
import numpy as np


# Konfigurasi kalibrasi (sesuaikan dengan setup kamera dan papan catur Anda)
CHESSBOARD_SIZE = (9, 6)       # Jumlah inner corners: (kolom, baris)
SQUARE_SIZE = 25.0             # Ukuran fisik tiap sisi kotak chessboard (mm)

# Pilihan CALIB_INPUT_MODE:
#   "LIVE_SIDE_BY_SIDE" -> Kalibrasi langsung dari 1 kamera stereo side-by-side
#   "LIVE_SEPARATE"     -> Kalibrasi langsung dari 2 kamera terpisah (kiri & kanan)
#   "SEPARATE"          -> Dari folder foto calib_left/ & calib_right/
#   "SIDE_BY_SIDE"      -> Dari folder foto calib_sbs/
CALIB_INPUT_MODE = "LIVE_SEPARATE"

# Pengaturan kamera live (untuk mode LIVE_SIDE_BY_SIDE / LIVE_SEPARATE)
CAM_INDEX_SBS = 0              # Index kamera stereo side-by-side (tekan TAB di jendela live untuk ganti index)
CAM_INDEX_LEFT = 1             # Index kamera kiri (ubah ke 1 jika 0 adalah webcam bawaan laptop)
CAM_INDEX_RIGHT = 2            # Index kamera kanan (ubah ke 2 jika 0 adalah webcam bawaan laptop)
CAMERA_BACKEND = "AUTO"        # "AUTO", "DSHOW", atau "MSMF"
CAMERA_FOURCC = "MJPG"         # "MJPG" (direkomendasikan untuk kamera USB stereo) atau None
LIVE_FRAME_WIDTH = None        # Isi angka (mis. 1280) jika ingin memaksa lebar resolusi kamera, atau None
LIVE_FRAME_HEIGHT = None       # Isi angka (mis. 480) jika ingin memaksa tinggi resolusi kamera, atau None
LIVE_TARGET_PAIRS = 20         # Target jumlah pasangan gambar untuk kalibrasi live
AUTO_CAPTURE_DEFAULT = True    # Otomatis aktifkan mode auto-capture saat mulai
AUTO_START_DELAY_SEC = 3.0     # Jeda persiapan (detik) sebelum auto-capture mulai mengambil gambar
AUTO_CAPTURE_INTERVAL_SEC = 1.8 # Jeda antar pengambilan gambar otomatis (detik)
AUTO_FINISH_ON_TARGET = True   # Otomatis lanjut proses kalibrasi saat target tercapai
SAVE_LIVE_CAPTURES = True      # Simpan frame hasil capture live ke folder calib_sbs/ atau calib_left & calib_right

CALIB_LEFT_DIR = "calib_left"
CALIB_RIGHT_DIR = "calib_right"
CALIB_SBS_DIR = "calib_sbs"
OUTPUT_PARAMS_FILE = "stereo_params.npz"

RECTIFY_ALPHA = -1.0           # -1.0 = default seimbang; 0.0 = crop area hitam tepi; 1.0 = pertahankan semua FOV
MIN_VALID_PAIRS = 10           # Ambang rekomendasi jumlah pasangan gambar valid
SHOW_CORNER_PREVIEW = True     # Tampilkan pratinjau deteksi sudut saat kalibrasi dari folder
SHOW_LIVE_RECTIFY_PREVIEW = True  # Tampilkan kamera stereo hasil rektifikasi secara live setelah kalibrasi selesai
PREVIEW_DELAY_MS = 150         # Jeda tampilan per pasang (ms), 0 untuk tunggu tombol manual

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def list_image_files(directory: str) -> list[str]:
    """Mengembalikan daftar path gambar terurut tanpa duplikasi case-insensitive Windows."""
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Folder kalibrasi tidak ditemukan: '{directory}'")

    files = [
        os.path.join(directory, name)
        for name in sorted(os.listdir(directory))
        if os.path.isfile(os.path.join(directory, name))
        and name.lower().endswith(SUPPORTED_EXTENSIONS)
    ]
    return files


def split_side_by_side(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Membelah satu gambar/frame side-by-side menjadi kiri dan kanan berdimensi identik."""
    height, width = frame.shape[:2]
    if width < 2:
        raise ValueError(f"Lebar gambar side-by-side terlalu kecil: {width} piksel.")
    mid = width // 2
    left = frame[:, :mid].copy()
    right = frame[:, mid : 2 * mid].copy()
    return left, right


def load_calibration_pairs(
    input_mode: str,
    left_dir: str,
    right_dir: str,
    sbs_dir: str,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Memuat seluruh pasangan gambar kalibrasi kiri dan kanan dari direktori target."""
    mode = input_mode.strip().upper()
    pairs: list[tuple[str, np.ndarray, np.ndarray]] = []

    if mode == "SEPARATE":
        left_files = list_image_files(left_dir)
        right_files = list_image_files(right_dir)

        if not left_files or not right_files:
            raise ValueError(
                f"Gambar kalibrasi kosong. Kiri ({left_dir}): {len(left_files)}, "
                f"Kanan ({right_dir}): {len(right_files)}."
            )
        if len(left_files) != len(right_files):
            raise ValueError(
                f"Jumlah gambar kiri ({len(left_files)}) dan kanan ({len(right_files)}) "
                "tidak sama. Pastikan setiap foto berpasangan."
            )

        for path_l, path_r in zip(left_files, right_files):
            img_l = cv2.imread(path_l)
            img_r = cv2.imread(path_r)
            label = f"{os.path.basename(path_l)} | {os.path.basename(path_r)}"
            if img_l is None or img_r is None:
                print(f"[PERINGATAN] Gagal membaca pasangan gambar: {label}")
                continue
            if img_l.shape[:2] != img_r.shape[:2]:
                raise ValueError(
                    f"Resolusi tidak cocok pada {label}: "
                    f"kiri={img_l.shape[:2]} vs kanan={img_r.shape[:2]}"
                )
            pairs.append((label, img_l, img_r))

    elif mode == "SIDE_BY_SIDE":
        sbs_files = list_image_files(sbs_dir)
        if not sbs_files:
            raise ValueError(f"Tidak ada gambar kalibrasi di folder '{sbs_dir}'.")

        for path in sbs_files:
            img = cv2.imread(path)
            label = os.path.basename(path)
            if img is None:
                print(f"[PERINGATAN] Gagal membaca gambar: {label}")
                continue
            img_l, img_r = split_side_by_side(img)
            pairs.append((label, img_l, img_r))
    else:
        raise ValueError(
            f"CALIB_INPUT_MODE tidak dikenal: '{input_mode}'. "
            "Gunakan 'SEPARATE' atau 'SIDE_BY_SIDE'."
        )

    if not pairs:
        raise RuntimeError("Tidak ada pasangan gambar valid yang berhasil dimuat.")
    return pairs


def build_object_points(chessboard_size: tuple[int, int], square_size: float) -> np.ndarray:
    """Membuat koordinat 3D titik sudut chessboard pada bidang Z=0 dalam milimeter."""
    cols, rows = chessboard_size
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= float(square_size)
    return objp


def adaptive_subpix_window(
    corners: np.ndarray,
    chessboard_size: tuple[int, int],
) -> tuple[int, int]:
    """Menentukan half-window cornerSubPix agar selalu lebih kecil dari ukuran kotak papan catur."""
    cols, rows = chessboard_size
    pts = corners.reshape(rows, cols, 2)
    dx = np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=2)
    dy = np.linalg.norm(pts[1:, :] - pts[:-1, :], axis=2)
    step_px = float(min(np.median(dx), np.median(dy)))
    half_win = max(2, min(11, int(step_px * 0.4)))
    return (half_win, half_win)


def align_corner_order(corners_l: np.ndarray, corners_r: np.ndarray) -> np.ndarray:
    """Membalik urutan sudut kanan jika terdeteksi terbalik 180 derajat terhadap kiri."""
    pts_l = corners_l.reshape(-1, 2)
    pts_r = corners_r.reshape(-1, 2)
    vec_l = pts_l[-1] - pts_l[0]
    vec_r = pts_r[-1] - pts_r[0]
    if float(np.dot(vec_l, vec_r)) < 0.0:
        return corners_r[::-1].copy()
    return corners_r


def detect_stereo_corners(
    pairs: list[tuple[str, np.ndarray, np.ndarray]],
    chessboard_size: tuple[int, int],
    square_size: float,
    show_preview: bool = True,
    preview_delay_ms: int = 150,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], tuple[int, int], int]:
    """Mendeteksi dan memperhalus sudut chessboard pada pasangan gambar kiri-kanan."""
    objp_template = build_object_points(chessboard_size, square_size)
    subpix_criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )
    find_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

    objpoints: list[np.ndarray] = []
    imgpoints_l: list[np.ndarray] = []
    imgpoints_r: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None
    preview_active = show_preview

    if preview_active:
        cv2.namedWindow("Deteksi Sudut Chessboard (Tekan Q lewati)", cv2.WINDOW_NORMAL)

    for idx, (label, img_l, img_r) in enumerate(pairs, start=1):
        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
        current_size = (gray_l.shape[1], gray_l.shape[0])

        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            print(
                f"[LEWATI] ({idx}/{len(pairs)}) {label}: ukuran {current_size} "
                f"berbeda dari {image_size}."
            )
            continue

        found_l, corners_l = cv2.findChessboardCorners(gray_l, chessboard_size, find_flags)
        found_r, corners_r = cv2.findChessboardCorners(gray_r, chessboard_size, find_flags)

        if not (found_l and found_r):
            status_l = "OK" if found_l else "GAGAL"
            status_r = "OK" if found_r else "GAGAL"
            print(
                f"[LEWATI] ({idx}/{len(pairs)}) {label}: "
                f"kiri={status_l}, kanan={status_r}"
            )
            continue

        win_l = adaptive_subpix_window(corners_l, chessboard_size)
        win_r = adaptive_subpix_window(corners_r, chessboard_size)
        corners_l = cv2.cornerSubPix(gray_l, corners_l, win_l, (-1, -1), subpix_criteria)
        corners_r = cv2.cornerSubPix(gray_r, corners_r, win_r, (-1, -1), subpix_criteria)
        corners_r = align_corner_order(corners_l, corners_r)

        objpoints.append(objp_template.copy())
        imgpoints_l.append(corners_l)
        imgpoints_r.append(corners_r)
        print(f"[VALID ] ({idx}/{len(pairs)}) {label}")

        if preview_active:
            vis_l = cv2.drawChessboardCorners(img_l.copy(), chessboard_size, corners_l, True)
            vis_r = cv2.drawChessboardCorners(img_r.copy(), chessboard_size, corners_r, True)
            preview = np.hstack((vis_l, vis_r))
            cv2.imshow("Deteksi Sudut Chessboard (Tekan Q lewati)", preview)
            key = cv2.waitKey(preview_delay_ms) & 0xFF
            if key in (ord("q"), 27):
                preview_active = False
                cv2.destroyWindow("Deteksi Sudut Chessboard (Tekan Q lewati)")

    if preview_active:
        cv2.destroyAllWindows()

    if not objpoints or image_size is None:
        raise RuntimeError(
            "Tidak ada satu pun pasangan gambar yang berhasil mendeteksi chessboard "
            f"berukuran {chessboard_size} di kedua kamera."
        )

    if len(objpoints) < MIN_VALID_PAIRS:
        print(
            f"[PERINGATAN] Hanya {len(objpoints)} pasang valid "
            f"(disarankan minimal {MIN_VALID_PAIRS} pasang dari berbagai sudut)."
        )

    return objpoints, imgpoints_l, imgpoints_r, image_size, len(objpoints)


def calibrate_single_camera(
    objpoints: list[np.ndarray],
    imgpoints: list[np.ndarray],
    image_size: tuple[int, int],
    camera_name: str,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Melakukan kalibrasi kamera tunggal untuk memperoleh matriks intrinsik dan distorsi."""
    rms, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        objpoints,
        imgpoints,
        image_size,
        None,
        None,
    )
    print(
        f"Kalibrasi {camera_name:<5} | RMS Error = {rms:.4f} px | "
        f"fx = {camera_matrix[0, 0]:.2f}, fy = {camera_matrix[1, 1]:.2f}"
    )
    return float(rms), camera_matrix, dist_coeffs


def calibrate_stereo_rig(
    objpoints: list[np.ndarray],
    imgpoints_l: list[np.ndarray],
    imgpoints_r: list[np.ndarray],
    k1: np.ndarray,
    d1: np.ndarray,
    k2: np.ndarray,
    d2: np.ndarray,
    image_size: tuple[int, int],
    alpha: float = RECTIFY_ALPHA,
) -> dict[str, np.ndarray]:
    """Menjalankan stereoCalibrate, stereoRectify, dan initUndistortRectifyMap."""
    stereo_criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-6,
    )
    rms_stereo, k1, d1, k2, d2, rot, trans, essential, fundamental = cv2.stereoCalibrate(
        objpoints,
        imgpoints_l,
        imgpoints_r,
        k1,
        d1,
        k2,
        d2,
        image_size,
        criteria=stereo_criteria,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )

    r1, r2, p1, p2, q_mat, roi1, roi2 = cv2.stereoRectify(
        k1,
        d1,
        k2,
        d2,
        image_size,
        rot,
        trans,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=alpha,
    )

    map1_l, map2_l = cv2.initUndistortRectifyMap(k1, d1, r1, p1, image_size, cv2.CV_32FC1)
    map1_r, map2_r = cv2.initUndistortRectifyMap(k2, d2, r2, p2, image_size, cv2.CV_32FC1)

    focal_rect = float(p1[0, 0])
    baseline_mm = abs(float(p2[0, 3]) / focal_rect) if focal_rect != 0.0 else 0.0

    print("-" * 60)
    print(f"Stereo RMS Reprojection Error : {rms_stereo:.4f} piksel")
    print(f"Focal Length Terrektifikasi   : {focal_rect:.2f} piksel")
    print(f"Baseline (|P2[0,3]/P1[0,0]|)  : {baseline_mm:.2f} mm ({baseline_mm / 10.0:.2f} cm)")
    print(f"Vektor Translasi T (mm)       : {trans.ravel().round(3)}")
    if p2[0, 3] > 0:
        print(
            "[PERINGATAN] Nilai P2[0,3] positif. Pastikan kamera kiri dan kanan "
            "tidak tertukar agar disparity tetap bernilai positif."
        )
    print("-" * 60)

    return {
        "K1": k1,
        "D1": d1,
        "K2": k2,
        "D2": d2,
        "R": rot,
        "T": trans,
        "E": essential,
        "F": fundamental,
        "R1": r1,
        "R2": r2,
        "P1": p1,
        "P2": p2,
        "Q": q_mat,
        "validPixROI1": np.array(roi1, dtype=np.int32),
        "validPixROI2": np.array(roi2, dtype=np.int32),
        "map1_l": map1_l,
        "map2_l": map2_l,
        "map1_r": map1_r,
        "map2_r": map2_r,
        "image_size": np.array(image_size, dtype=np.int32),
        "rms_stereo": np.array([rms_stereo], dtype=np.float64),
    }


def _configure_capture(
    cap: cv2.VideoCapture,
    width: int | None,
    height: int | None,
    fourcc: str | None,
) -> None:
    """Mengatur codec FOURCC dan resolusi pada VideoCapture jika ditentukan."""
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    if width is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    if height is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))


def _read_warmup_mean(cap: cv2.VideoCapture, attempts: int = 5) -> float:
    """Membaca beberapa frame awal untuk memastikan stream kamera tidak kosong/hitam."""
    last_mean = -1.0
    for _ in range(attempts):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            last_mean = float(frame.mean())
            if last_mean > 1.0:
                return last_mean
    return last_mean


def open_camera(
    index: int,
    width: int | None = None,
    height: int | None = None,
    backend_pref: str = CAMERA_BACKEND,
    fourcc: str | None = CAMERA_FOURCC,
) -> cv2.VideoCapture:
    """Membuka kamera USB dengan fallback backend DSHOW/MSMF agar tidak menghasilkan layar hitam."""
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
    fallback_label = ""

    for label, api in candidates:
        cap = cv2.VideoCapture(index, api) if api != cv2.CAP_ANY else cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            continue
        _configure_capture(cap, width, height, fourcc)
        mean_val = _read_warmup_mean(cap)
        if mean_val > 1.0:
            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[KAMERA] Index {index} ({label}) aktif: {actual_w}x{actual_h}")
            if fallback_cap is not None:
                fallback_cap.release()
            return cap
        if fallback_cap is None:
            fallback_cap = cap
            fallback_label = label
        else:
            cap.release()

    if fallback_cap is not None:
        actual_w = int(fallback_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(fallback_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(
            f"[PERINGATAN] Kamera index {index} ({fallback_label}, {actual_w}x{actual_h}) "
            "terbuka tetapi frame tampak gelap/hitam. Tekan [TAB] untuk mencoba index kamera lain."
        )
        return fallback_cap

    raise RuntimeError(
        f"Gagal membuka kamera dengan index {index}. "
        "Periksa koneksi kamera atau ubah CAM_INDEX_* di bagian atas skrip."
    )


def _save_captured_pair(
    mode: str,
    pair_idx: int,
    img_l: np.ndarray,
    img_r: np.ndarray,
    left_dir: str,
    right_dir: str,
    sbs_dir: str,
) -> None:
    """Menyimpan frame kalibrasi live ke disk sebagai arsip."""
    if mode == "LIVE_SIDE_BY_SIDE":
        os.makedirs(sbs_dir, exist_ok=True)
        cv2.imwrite(os.path.join(sbs_dir, f"live_sbs_{pair_idx:03d}.png"), np.hstack((img_l, img_r)))
    else:
        os.makedirs(left_dir, exist_ok=True)
        os.makedirs(right_dir, exist_ok=True)
        cv2.imwrite(os.path.join(left_dir, f"live_left_{pair_idx:03d}.png"), img_l)
        cv2.imwrite(os.path.join(right_dir, f"live_right_{pair_idx:03d}.png"), img_r)


def capture_live_calibration_pairs(
    input_mode: str,
    chessboard_size: tuple[int, int],
    square_size: float,
    cam_index_sbs: int = CAM_INDEX_SBS,
    cam_index_left: int = CAM_INDEX_LEFT,
    cam_index_right: int = CAM_INDEX_RIGHT,
    frame_width: int | None = LIVE_FRAME_WIDTH,
    frame_height: int | None = LIVE_FRAME_HEIGHT,
    target_pairs: int = LIVE_TARGET_PAIRS,
    auto_capture_default: bool = AUTO_CAPTURE_DEFAULT,
    auto_start_delay_sec: float = AUTO_START_DELAY_SEC,
    auto_interval_sec: float = AUTO_CAPTURE_INTERVAL_SEC,
    auto_finish_on_target: bool = AUTO_FINISH_ON_TARGET,
    save_captures: bool = SAVE_LIVE_CAPTURES,
    left_dir: str = CALIB_LEFT_DIR,
    right_dir: str = CALIB_RIGHT_DIR,
    sbs_dir: str = CALIB_SBS_DIR,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], tuple[int, int], int]:
    """Menangkap pasangan sudut chessboard secara langsung (live) dari kamera stereo."""
    mode = input_mode.strip().upper()
    cap_sbs: cv2.VideoCapture | None = None
    cap_l: cv2.VideoCapture | None = None
    cap_r: cv2.VideoCapture | None = None

    if mode == "LIVE_SIDE_BY_SIDE":
        cap_sbs = open_camera(cam_index_sbs, frame_width, frame_height)
    elif mode == "LIVE_SEPARATE":
        cap_l = open_camera(cam_index_left, frame_width, frame_height)
        cap_r = open_camera(cam_index_right, frame_width, frame_height)
    else:
        raise ValueError(f"Mode live tidak dikenal: '{input_mode}'")

    objp_template = build_object_points(chessboard_size, square_size)
    subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    live_flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )

    objpoints: list[np.ndarray] = []
    imgpoints_l: list[np.ndarray] = []
    imgpoints_r: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None

    auto_capture = auto_capture_default
    start_time = time.monotonic()
    last_capture_time = 0.0
    flash_until = 0.0
    active_sbs_idx = cam_index_sbs
    win_name = "Kalibrasi Stereo Live"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    print("\nKontrol Kalibrasi Live:")
    print("  [SPASI] / [s] : Ambil pasangan frame saat chessboard terdeteksi")
    print("  [a]           : Aktif/nonaktifkan Auto-Capture")
    print("  [d]           : Hapus capture terakhir")
    print("  [x]           : Tukar kamera kiri & kanan (mode LIVE_SEPARATE)")
    print("  [TAB]         : Ganti index kamera (mode LIVE_SIDE_BY_SIDE)")
    print("  [c] / [ENTER] : Mulai hitung kalibrasi")
    print("  [q] / [ESC]   : Batalkan\n")

    try:
        while True:
            if mode == "LIVE_SIDE_BY_SIDE":
                assert cap_sbs is not None
                ok, frame = cap_sbs.read()
                if not ok or frame is None:
                    raise RuntimeError("Gagal membaca frame dari kamera side-by-side.")
                img_l, img_r = split_side_by_side(frame)
            else:
                assert cap_l is not None and cap_r is not None
                ok_l, img_l = cap_l.read()
                ok_r, img_r = cap_r.read()
                if not ok_l or not ok_r or img_l is None or img_r is None:
                    raise RuntimeError("Gagal membaca frame dari kamera kiri/kanan.")
                if img_l.shape[:2] != img_r.shape[:2]:
                    raise ValueError(
                        f"Resolusi kamera kiri {img_l.shape[:2]} != kanan {img_r.shape[:2]}."
                    )

            gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
            image_size = (gray_l.shape[1], gray_l.shape[0])

            found_l, corners_l = cv2.findChessboardCorners(gray_l, chessboard_size, live_flags)
            found_r, corners_r = cv2.findChessboardCorners(gray_r, chessboard_size, live_flags)
            both_found = bool(found_l and found_r)

            vis_l = img_l.copy()
            vis_r = img_r.copy()
            if found_l:
                cv2.drawChessboardCorners(vis_l, chessboard_size, corners_l, True)
            if found_r:
                cv2.drawChessboardCorners(vis_r, chessboard_size, corners_r, True)

            now = time.monotonic()
            prep_remaining = max(0.0, auto_start_delay_sec - (now - start_time))
            should_capture = False
            if (
                auto_capture
                and both_found
                and prep_remaining <= 0.0
                and (now - last_capture_time) >= auto_interval_sec
            ):
                should_capture = True

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt("Kalibrasi live dibatalkan oleh pengguna.")
            if key == ord("a"):
                auto_capture = not auto_capture
                print(f"Auto-Capture: {'AKTIF' if auto_capture else 'NONAKTIF'}")
            elif key == ord("d") and objpoints:
                objpoints.pop()
                imgpoints_l.pop()
                imgpoints_r.pop()
                print(f"[HAPUS] Capture terakhir dibatalkan. Total tersimpan: {len(objpoints)}")
            elif key == ord("x") and mode == "LIVE_SEPARATE":
                cap_l, cap_r = cap_r, cap_l
                cam_index_left, cam_index_right = cam_index_right, cam_index_left
                print(f"[TUKAR] Kamera kiri={cam_index_left}, kanan={cam_index_right}")
            elif key == 9 and mode == "LIVE_SIDE_BY_SIDE":
                for offset in range(1, 5):
                    next_idx = (active_sbs_idx + offset) % 5
                    try:
                        new_cap = open_camera(next_idx, frame_width, frame_height)
                        if cap_sbs is not None:
                            cap_sbs.release()
                        cap_sbs = new_cap
                        active_sbs_idx = next_idx
                        break
                    except RuntimeError:
                        continue
            elif key in (32, ord("s")):
                if both_found:
                    should_capture = True
                else:
                    print("[INFO] Chessboard belum terdeteksi di kedua kamera.")
            elif key in (ord("c"), 13):
                if len(objpoints) < 3:
                    print("[PERINGATAN] Minimal ambil 3 pasang (disarankan >= 10) sebelum kalibrasi.")
                else:
                    break

            if should_capture and both_found:
                win_l = adaptive_subpix_window(corners_l, chessboard_size)
                win_r = adaptive_subpix_window(corners_r, chessboard_size)
                ref_l = cv2.cornerSubPix(gray_l, corners_l.copy(), win_l, (-1, -1), subpix_criteria)
                ref_r = cv2.cornerSubPix(gray_r, corners_r.copy(), win_r, (-1, -1), subpix_criteria)
                ref_r = align_corner_order(ref_l, ref_r)

                objpoints.append(objp_template.copy())
                imgpoints_l.append(ref_l)
                imgpoints_r.append(ref_r)
                last_capture_time = now
                flash_until = now + 0.15

                if save_captures:
                    _save_captured_pair(
                        mode,
                        len(objpoints),
                        img_l,
                        img_r,
                        left_dir,
                        right_dir,
                        sbs_dir,
                    )
                print(f"[CAPTURE {len(objpoints):02d}/{target_pairs}] Berhasil menangkap sudut chessboard.")
                if auto_finish_on_target and len(objpoints) >= target_pairs:
                    print(f"[SELESAI] Target {target_pairs} pasangan tercapai. Memulai kalibrasi otomatis...")
                    break

            combined = np.hstack((vis_l, vis_r))
            cv2.line(combined, (vis_l.shape[1], 0), (vis_l.shape[1], combined.shape[0] - 1), (180, 180, 180), 1)
            if now < flash_until:
                combined = cv2.addWeighted(combined, 0.7, np.full_like(combined, 255), 0.3, 0)

            status_color = (0, 255, 0) if both_found else (0, 140, 255)
            cam_info = f"Cam:{active_sbs_idx}" if mode == "LIVE_SIDE_BY_SIDE" else f"Cam:{cam_index_left},{cam_index_right}"
            if prep_remaining > 0.0 and auto_capture:
                status_text = f"BERSIAP... {prep_remaining:.1f} dtk | Tersimpan: {len(objpoints)}/{target_pairs}"
            elif both_found:
                status_text = f"SIAP CAPTURE | Tersimpan: {len(objpoints)}/{target_pairs}"
            else:
                status_text = f"Arahkan chessboard ke kedua kamera | Tersimpan: {len(objpoints)}/{target_pairs}"
            auto_text = f"{cam_info} | Auto[a]: {'ON' if auto_capture else 'OFF'}"
            help_text = "[SPASI] Capture | [a] Auto | [d] Undo | [TAB] Ganti Cam | [c/ENTER] Kalibrasi | [q] Batal"

            cv2.rectangle(combined, (0, 0), (combined.shape[1], 62), (20, 20, 20), cv2.FILLED)
            cv2.putText(combined, f"{status_text}   ({auto_text})", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, status_color, 2, cv2.LINE_AA)
            cv2.putText(combined, help_text, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.imshow(win_name, combined)
    finally:
        for cap in (cap_sbs, cap_l, cap_r):
            if cap is not None:
                cap.release()
        cv2.destroyAllWindows()

    if not objpoints or image_size is None:
        raise RuntimeError("Tidak ada pasangan frame yang berhasil ditangkap.")
    if len(objpoints) < MIN_VALID_PAIRS:
        print(
            f"[PERINGATAN] Hanya {len(objpoints)} pasang tertangkap "
            f"(disarankan minimal {MIN_VALID_PAIRS} pasang)."
        )
    return objpoints, imgpoints_l, imgpoints_r, image_size, len(objpoints)


def preview_live_rectified_camera(
    input_mode: str,
    stereo_params: dict[str, np.ndarray],
    cam_index_sbs: int = CAM_INDEX_SBS,
    cam_index_left: int = CAM_INDEX_LEFT,
    cam_index_right: int = CAM_INDEX_RIGHT,
    frame_width: int | None = LIVE_FRAME_WIDTH,
    frame_height: int | None = LIVE_FRAME_HEIGHT,
) -> None:
    """Menampilkan kamera stereo secara langsung setelah kalibrasi dengan garis epipolar 40 px."""
    mode = input_mode.strip().upper()
    cap_sbs: cv2.VideoCapture | None = None
    cap_l: cv2.VideoCapture | None = None
    cap_r: cv2.VideoCapture | None = None

    if mode == "LIVE_SIDE_BY_SIDE":
        cap_sbs = open_camera(cam_index_sbs, frame_width, frame_height)
    elif mode == "LIVE_SEPARATE":
        cap_l = open_camera(cam_index_left, frame_width, frame_height)
        cap_r = open_camera(cam_index_right, frame_width, frame_height)
    else:
        return

    map1_l, map2_l = stereo_params["map1_l"], stereo_params["map2_l"]
    map1_r, map2_r = stereo_params["map1_r"], stereo_params["map2_r"]
    win_name = "Live Camera Terrektifikasi (Tekan Q untuk selesai)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    print("\nMenampilkan kamera stereo hasil rektifikasi secara live. Tekan [q] atau [ESC] untuk menutup.")

    try:
        while True:
            if mode == "LIVE_SIDE_BY_SIDE":
                assert cap_sbs is not None
                ok, frame = cap_sbs.read()
                if not ok or frame is None:
                    break
                img_l, img_r = split_side_by_side(frame)
            else:
                assert cap_l is not None and cap_r is not None
                ok_l, img_l = cap_l.read()
                ok_r, img_r = cap_r.read()
                if not ok_l or not ok_r or img_l is None or img_r is None:
                    break

            rect_l = cv2.remap(img_l, map1_l, map2_l, cv2.INTER_LINEAR)
            rect_r = cv2.remap(img_r, map1_r, map2_r, cv2.INTER_LINEAR)
            combined = np.hstack((rect_l, rect_r))

            for y in range(0, combined.shape[0], 40):
                cv2.line(combined, (0, y), (combined.shape[1] - 1, y), (0, 255, 0), 1)

            cv2.rectangle(combined, (0, 0), (combined.shape[1], 32), (20, 20, 20), cv2.FILLED)
            cv2.putText(
                combined,
                "Live Rectified Stereo | Garis Hijau = Epipolar (40 px) | Tekan [q] untuk selesai",
                (12, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(win_name, combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        for cap in (cap_sbs, cap_l, cap_r):
            if cap is not None:
                cap.release()
        cv2.destroyAllWindows()


def run_calibration(
    chessboard_size: tuple[int, int] = CHESSBOARD_SIZE,
    square_size: float = SQUARE_SIZE,
    input_mode: str = CALIB_INPUT_MODE,
    left_dir: str = CALIB_LEFT_DIR,
    right_dir: str = CALIB_RIGHT_DIR,
    sbs_dir: str = CALIB_SBS_DIR,
    output_file: str = OUTPUT_PARAMS_FILE,
    alpha: float = RECTIFY_ALPHA,
    show_preview: bool = SHOW_CORNER_PREVIEW,
    show_live_rectify_preview: bool = SHOW_LIVE_RECTIFY_PREVIEW,
    preview_delay_ms: int = PREVIEW_DELAY_MS,
) -> dict[str, np.ndarray]:
    """Menjalankan seluruh alur kalibrasi stereo dan menyimpan hasil ke file .npz."""
    mode = input_mode.strip().upper()
    print(f"Memulai kalibrasi stereo | Mode={mode} | Chessboard={chessboard_size} | Kotak={square_size} mm")

    if mode in ("LIVE_SIDE_BY_SIDE", "LIVE_SEPARATE"):
        objpoints, imgpoints_l, imgpoints_r, image_size, valid_count = capture_live_calibration_pairs(
            mode,
            chessboard_size,
            square_size,
            left_dir=left_dir,
            right_dir=right_dir,
            sbs_dir=sbs_dir,
        )
        print(f"Total pasangan tertangkap untuk kalibrasi: {valid_count} (resolusi {image_size[0]}x{image_size[1]})")
    else:
        pairs = load_calibration_pairs(mode, left_dir, right_dir, sbs_dir)
        print(f"Ditemukan {len(pairs)} pasangan gambar kalibrasi.")

        objpoints, imgpoints_l, imgpoints_r, image_size, valid_count = detect_stereo_corners(
            pairs,
            chessboard_size,
            square_size,
            show_preview=show_preview,
            preview_delay_ms=preview_delay_ms,
        )
        print(f"Pasangan valid untuk kalibrasi: {valid_count}/{len(pairs)} (resolusi {image_size[0]}x{image_size[1]})")

    _, k1, d1 = calibrate_single_camera(objpoints, imgpoints_l, image_size, "Kiri")
    _, k2, d2 = calibrate_single_camera(objpoints, imgpoints_r, image_size, "Kanan")

    stereo_params = calibrate_stereo_rig(
        objpoints,
        imgpoints_l,
        imgpoints_r,
        k1,
        d1,
        k2,
        d2,
        image_size,
        alpha=alpha,
    )
    stereo_params["chessboard_size"] = np.array(chessboard_size, dtype=np.int32)
    stereo_params["square_size"] = np.array([square_size], dtype=np.float64)

    np.savez(output_file, **stereo_params)
    print(f"Parameter kalibrasi stereo berhasil disimpan ke '{output_file}'.")

    if show_live_rectify_preview and mode in ("LIVE_SIDE_BY_SIDE", "LIVE_SEPARATE"):
        preview_live_rectified_camera(mode, stereo_params)

    return stereo_params


if __name__ == "__main__":
    run_calibration()
