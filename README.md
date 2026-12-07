# Pengukuran Jarak dan Dimensi Kamera Stereo (OpenCV)

Proyek ini berisi dua skrip Python untuk melakukan kalibrasi kamera stereo serta mengukur jarak (kedalaman `Z`) dan dimensi nyata subjek manusia maupun objek menggunakan OpenCV. Pengukuran bekerja dengan memanfaatkan rektifikasi epipolar, pencocokan *disparity* melalui `StereoSGBM`, dan proyeksi model kamera *pinhole* untuk mengubah ukuran piksel menjadi sentimeter.

## Struktur Berkas

- `1_kalibrasi_stereo.py`: Skrip kalibrasi kamera tunggal dan stereo memakai papan catur (*chessboard*) untuk menghasilkan parameter intrinsik, ekstrinsik, dan peta rektifikasi.
- `2_ukur_subjek_objek.py`: Skrip pengukuran jarak serta tinggi atau lebar subjek dan objek dari video maupun kamera langsung (*live*), lengkap dengan perhitungan galat (*error*) terhadap ukuran manual.
- `calib_left/` dan `calib_right/`: Folder arsip pasangan gambar kalibrasi kamera kiri dan kanan (berisi masing-masing 20 berkas PNG bernama `live_left_001.png` sampai `live_left_020.png` serta `live_right_001.png` sampai `live_right_020.png`).
- `stereo_params.npz`: Berkas parameter hasil kalibrasi stereo (`K1`, `D1`, `K2`, `D2`, `R`, `T`, `P1`, `P2`, `Q`, `map1_l`, `map2_l`, `map1_r`, `map2_r`, `image_size`, dan `rms_stereo`).
- `hasil_evaluasi.csv`: Keluaran tabel evaluasi yang membandingkan ukuran manual dengan rata-rata hasil pengukuran program.
- `Hasil Test Pertama.jpeg`: Dokumentasi gambar hasil pengujian awal.

## Alur Kerja Sistem

### 1. Kalibrasi Stereo (`1_kalibrasi_stereo.py`)

Skrip kalibrasi mendeteksi sudut dalam papan catur berukuran `9x6` dengan ukuran kotak fisik `25.0 mm`. Kalibrasi dapat mengambil masukan dari empat mode yang diatur lewat variabel `CALIB_INPUT_MODE`:

- `LIVE_SEPARATE`: Menangkap pasangan gambar langsung dari dua kamera terpisah (`CAM_INDEX_LEFT` dan `CAM_INDEX_RIGHT`).
- `LIVE_SIDE_BY_SIDE`: Menangkap gambar langsung dari satu kamera stereo *side-by-side* (`CAM_INDEX_SBS`), lalu membelahnya menjadi frame kiri dan kanan.
- `SEPARATE`: Membaca pasangan foto yang sudah tersimpan di folder `calib_left/` dan `calib_right/`.
- `SIDE_BY_SIDE`: Membaca foto *side-by-side* dari folder `calib_sbs/`.

Setelah minimal pasangan sudut terdeteksi dan diperhalus dengan `cornerSubPix`, program menjalankan `calibrateCamera` untuk masing-masing kamera, lalu `stereoCalibrate` dengan flag `CALIB_FIX_INTRINSIC`, `stereoRectify`, dan `initUndistortRectifyMap`. Hasilnya disimpan ke `stereo_params.npz`. Pada mode *live*, program juga dapat menampilkan pratinjau kamera hasil rektifikasi dengan garis epipolar horizontal tiap 40 piksel untuk memastikan kedua kamera sudah sejajar secara vertikal.

### 2. Pengukuran Jarak dan Dimensi (`2_ukur_subjek_objek.py`)

Skrip kedua memuat `stereo_params.npz` dan membaca video atau aliran kamera sesuai `INPUT_MODE` (`LIVE_SEPARATE`, `LIVE_SIDE_BY_SIDE`, `SEPARATE` dari `left.mp4` dan `right.mp4`, atau `SIDE_BY_SIDE` dari `video_sbs.mp4`). Setiap pasang frame direktifikasi terlebih dahulu sebelum dihitung peta *disparity*-nya dengan `StereoSGBM` (`minDisparity=0`, `numDisparities=128`, `blockSize=5`).

Kedalaman tiap piksel dihitung dengan rumus `Z = (fx * baseline_cm) / disparity`, lalu disaring agar hanya nilai dalam rentang `30.0 cm` hingga `800.0 cm` yang dianggap valid. Pengukuran subjek dan objek mendukung dua mode deteksi (`DETECTION_MODE`):

- `MANUAL`: Pengguna menggambar kotak pembatas (ROI) subjek atau objek langsung pada jendela video memakai mouse.
- `AUTO`: Objek dideteksi berdasarkan rentang warna HSV dan operasi morfologi, sedangkan subjek disegmentasi menggunakan kombinasi pengurangan latar belakang `MOG2` dan *depth masking* pada rentang `100.0 cm` sampai `350.0 cm` (mode `HYBRID`, `MOG2_AND_DEPTH`, atau `DEPTH_ONLY`).

Jarak diambil dari nilai median kedalaman di dalam kontur atau kotak ROI, sementara lebar dan tinggi nyata dihitung menggunakan `(ukuran_piksel * Z) / f`. Seluruh angka keluaran distabilkan memakai rata-rata bergerak (*moving average*) sepanjang 20 frame terakhir sebelum ditampilkan pada layar dan dicatat untuk evaluasi akhir.

## Prasyarat dan Instalasi

Kode memakai anotasi tipe gabungan bawaan Python modern (seperti `int | None` dan `tuple[...]`), sehingga membutuhkan Python 3.10 atau versi yang lebih baru beserta pustaka OpenCV dan NumPy.

```bash
pip install opencv-python numpy
```

Pada Windows, fungsi pembuka kamera di kedua skrip mencoba backend `DSHOW` dan `MSMF` secara otomatis dengan codec `MJPG` untuk menghindari frame hitam pada kamera USB.

## Cara Menjalankan

### Langkah 1: Kalibrasi Kamera

Sesuaikan konfigurasi di bagian atas `1_kalibrasi_stereo.py` (seperti `CALIB_INPUT_MODE`, `CHESSBOARD_SIZE`, `SQUARE_SIZE`, dan index kamera), lalu jalankan:

```bash
python 1_kalibrasi_stereo.py
```

Jika menggunakan mode kalibrasi *live*, kontrol papan ketik berikut aktif pada jendela pratinjau:

- `SPASI` atau `s`: Mengambil satu pasang gambar saat papan catur terdeteksi di kedua kamera.
- `a`: Menghidupkan atau mematikan fitur *auto-capture*.
- `d`: Menghapus pasangan gambar terakhir yang baru diambil.
- `x`: Menukar posisi kamera kiri dan kanan pada mode `LIVE_SEPARATE`.
- `TAB`: Berpindah index kamera pada mode `LIVE_SIDE_BY_SIDE`.
- `c` atau `ENTER`: Langsung memulai perhitungan kalibrasi (minimal 3 pasang gambar, disarankan minimal 10 pasang).
- `q` atau `ESC`: Membatalkan proses kalibrasi.

### Langkah 2: Pengukuran dan Evaluasi

Pastikan berkas `stereo_params.npz` sudah tersedia. Atur `INPUT_MODE`, `DETECTION_MODE`, serta nilai acuan manual (`MANUAL_TINGGI_SUBJEK_CM`, `MANUAL_LEBAR_OBJEK_CM`, `MANUAL_TINGGI_OBJEK_CM`) di bagian atas `2_ukur_subjek_objek.py`, lalu jalankan:

```bash
python 2_ukur_subjek_objek.py
```

Selama jendela pengukuran berjalan, gunakan tombol berikut untuk mengatur proses:

- `1`: Menandai kotak subjek secara manual dengan mouse.
- `2`: Menandai kotak objek secara manual dengan mouse.
- `0`: Menghapus kotak manual dan mengosongkan buffer *moving average*.
- `t`: Berpindah antara mode `MANUAL` dan `AUTO`.
- `x`: Menukar kamera kiri dan kanan pada mode `LIVE_SEPARATE`.
- `p`: Menjeda atau melanjutkan tampilan video (*pause/resume*).
- `r`: Menampilkan atau menutup jendela pemeriksa rektifikasi epipolar.
- `m`: Menampilkan atau menutup jendela *debug mask* objek dan subjek.
- `c`: Mencetak nilai *trackbar* HSV yang sedang aktif ke terminal.
- `q` atau `ESC`: Menghentikan program, mencetak tabel evaluasi ke terminal, dan menyimpannya ke `hasil_evaluasi.csv`.

## Hasil Evaluasi Tersimpan

Berkas `hasil_evaluasi.csv` yang ada di repositori mencatat hasil pengukuran berikut:

| Parameter | Ukuran Manual (cm) | Rata-rata Ukuran Program (cm) | Selisih (cm) | Persentase Error (%) |
|---|---:|---:|---:|---:|
| Tinggi Subjek | 170.00 | 192.05 | 22.05 | 12.97 |
| Lebar Objek | 20.00 | 16.07 | 3.93 | 19.65 |
| Tinggi Objek | 7.00 | 12.05 | 5.05 | 72.18 |

Sebagai catatan konfigurasi, nilai default `MANUAL_LEBAR_OBJEK_CM` pada `2_ukur_subjek_objek.py` saat ini tertulis `10.0`, sedangkan hasil yang tersimpan di `hasil_evaluasi.csv` berasal dari pengujian dengan acuan lebar objek `20.00 cm`.
