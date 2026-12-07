# Pengukuran Jarak dan Dimensi Kamera Stereo (OpenCV)

Repositori ini memuat dua skrip Python untuk kalibrasi kamera stereo serta pengukuran jarak (kedalaman `Z`) dan dimensi nyata subjek manusia maupun objek menggunakan OpenCV. Program memproses pasangan gambar melalui rektifikasi epipolar dan pencocokan *disparity* memakai `StereoSGBM`, lalu memproyeksikan hasil piksel ke sentimeter berdasarkan model kamera *pinhole*.

## Struktur Berkas

- `1_kalibrasi_stereo.py`: skrip kalibrasi kamera tunggal dan stereo menggunakan papan catur (*chessboard*) untuk menghasilkan parameter intrinsik, ekstrinsik, dan peta rektifikasi.
- `2_ukur_subjek_objek.py`: skrip pengukuran jarak serta tinggi atau lebar subjek dan objek dari video maupun kamera langsung (*live*), termasuk perhitungan galat (*error*) terhadap ukuran manual.
- `calib_left/` dan `calib_right/`: folder pasangan gambar kalibrasi terbaru (`live_left_001.png` sampai `live_left_020.png` serta `live_right_001.png` sampai `live_right_020.png`).
- `stereo_params.npz`: berkas parameter kalibrasi stereo terbaru (`K1`, `D1`, `K2`, `D2`, `R`, `T`, `P1`, `P2`, `Q`, peta rektifikasi, `image_size`, dan `rms_stereo`).
- `hasil_evaluasi.csv`: berkas keluaran tabel evaluasi terakhir yang membandingkan ukuran manual dengan rata-rata hasil pengukuran program.
- `Arsip Test Pertama/`: folder arsip pengujian awal yang berisi tangkapan layar `Hasil Test Pertama.jpeg` beserta sub-folder `calib_left/` dan `calib_right/` versi awal.
- `Hasil Percobaan Kedua.jpg`: tangkapan layar terminal dari pengujian kedua setelah kalibrasi ulang.
- `Hasil Percobaan Terakhir.jpg`: tangkapan layar terminal dari pengujian terakhir yang angkanya tersimpan pada `hasil_evaluasi.csv`.
- `Referensi Ukuran Objek.jpg`: tangkapan layar spesifikasi ukuran karton Biskuit Khong Guan kemasan 1.600 gram sebagai acuan dimensi objek uji.
- `left.mp4` dan `right.mp4`: berkas video rekaman kamera kiri dan kanan di direktori kerja lokal (dikecualikan dari Git melalui `.gitignore`).

## Alur Kerja Sistem

### 1. Kalibrasi Stereo (`1_kalibrasi_stereo.py`)

Skrip kalibrasi mendeteksi sudut dalam papan catur berukuran `9x6` dengan ukuran kotak fisik `25.0 mm`. Sumber gambar diatur melalui variabel `CALIB_INPUT_MODE` yang menyediakan empat pilihan:

- `LIVE_SEPARATE`: menangkap pasangan gambar langsung dari dua kamera terpisah (`CAM_INDEX_LEFT` default `2` dan `CAM_INDEX_RIGHT` default `1`).
- `LIVE_SIDE_BY_SIDE`: menangkap gambar langsung dari satu kamera stereo berformat bersebelahan (*side-by-side*) pada `CAM_INDEX_SBS`, lalu membelahnya menjadi frame kiri dan kanan.
- `SEPARATE`: membaca pasangan foto yang tersimpan di folder `calib_left/` dan `calib_right/`.
- `SIDE_BY_SIDE`: membaca foto *side-by-side* dari folder `calib_sbs/`.

Setelah pasangan sudut terdeteksi dan diperhalus dengan `cornerSubPix`, skrip menjalankan `calibrateCamera` pada tiap kamera, lalu `stereoCalibrate` dengan flag `CALIB_FIX_INTRINSIC`, `stereoRectify` (`RECTIFY_ALPHA = 0.0` untuk memangkas area hitam tepi), dan `initUndistortRectifyMap`. Berkas `stereo_params.npz` yang aktif di repositori saat ini memiliki ukuran citra `640x480` piksel, *RMS reprojection error* stereo `0.3123` piksel, panjang fokus terrektifikasi `fx = fy = 658.05` piksel, dan *baseline* `102.35 mm` (`10.24 cm`). Pada mode langsung, program juga menampilkan pratinjau rektifikasi dengan garis epipolar horizontal tiap 40 piksel untuk memeriksa kesejajaran vertikal kedua kamera.

### 2. Pengukuran Jarak dan Dimensi (`2_ukur_subjek_objek.py`)

Skrip pengukuran memuat `stereo_params.npz` dan membaca video atau kamera sesuai `INPUT_MODE` (`LIVE_SEPARATE`, `LIVE_SIDE_BY_SIDE`, `SEPARATE` dari `left.mp4` dan `right.mp4`, atau `SIDE_BY_SIDE` dari `video_sbs.mp4`). Pada mode `LIVE_SEPARATE`, indeks kamera default diatur sama dengan skrip kalibrasi (`CAM_INDEX_LEFT = 2` dan `CAM_INDEX_RIGHT = 1`), dengan opsi perekaman otomatis ke `left.mp4` dan `right.mp4` (`SAVE_LIVE_RECORDING = True`).

Setiap pasang frame direktifikasi terlebih dahulu sebelum dihitung peta *disparity* menggunakan `StereoSGBM` (`minDisparity=0`, `numDisparities=128`, `blockSize=5`). Kedalaman tiap piksel dihitung dengan rumus `Z = (fx * baseline_cm) / disparity`, lalu nilai di luar rentang `30.0 cm` sampai `800.0 cm` disaring agar tidak ikut dihitung. Penentuan area ukur mendukung dua mode pada `DETECTION_MODE`:

- `MANUAL`: pengguna menggambar kotak pembatas (*region of interest*, ROI) subjek atau objek pada jendela video memakai mouse.
- `AUTO`: objek disegmentasi memakai rentang warna HSV dan operasi morfologi, sedangkan subjek disegmentasi dengan kombinasi pengurangan latar belakang `MOG2` dan *depth masking* pada rentang `100.0 cm` hingga `350.0 cm` (mode `HYBRID`, `MOG2_AND_DEPTH`, atau `DEPTH_ONLY`).

Jarak `Z` diambil dari nilai median kedalaman di dalam kontur atau kotak ROI, sementara lebar dan tinggi nyata dihitung memakai `(ukuran_piksel * Z) / f`. Seluruh nilai distabilkan memakai rata-rata bergerak (*moving average*) sepanjang 20 frame terakhir sebelum ditampilkan pada layar dan disimpan ke `hasil_evaluasi.csv`.

## Prasyarat dan Instalasi

Kode memakai anotasi tipe gabungan Python modern (seperti `int | None` dan `tuple[...]`), sehingga membutuhkan Python 3.10 atau versi lebih baru bersama pustaka OpenCV dan NumPy.

```bash
pip install opencv-python numpy
```

Pada sistem Windows, fungsi pembuka kamera di kedua skrip mencoba backend `DSHOW` dan `MSMF` secara otomatis dengan codec `MJPG` untuk menghindari tampilan frame hitam pada kamera USB.

## Cara Menjalankan

### Langkah 1: Kalibrasi Kamera

Sesuaikan konfigurasi di bagian atas `1_kalibrasi_stereo.py` sesuai setup kamera dan papan catur yang digunakan (`CALIB_INPUT_MODE`, `CHESSBOARD_SIZE`, `SQUARE_SIZE`, serta indeks kamera), lalu jalankan perintah berikut:

```bash
python 1_kalibrasi_stereo.py
```

Jika memakai mode kalibrasi langsung, kontrol papan ketik berikut tersedia pada jendela pratinjau:

- `SPASI` atau `s`: mengambil satu pasang gambar saat papan catur terdeteksi di kedua kamera.
- `a`: menyalakan atau mematikan mode pengambilan otomatis (*auto-capture*).
- `d`: menghapus pasangan gambar terakhir yang baru diambil.
- `x`: menukar posisi kamera kiri dan kanan pada mode `LIVE_SEPARATE`.
- `TAB`: mengganti indeks kamera pada mode `LIVE_SIDE_BY_SIDE`.
- `c` atau `ENTER`: memulai perhitungan kalibrasi (minimal 3 pasang gambar, disarankan minimal 10 pasang).
- `q` atau `ESC`: membatalkan proses kalibrasi.

### Langkah 2: Pengukuran dan Evaluasi

Pastikan berkas `stereo_params.npz` sudah tersedia sebelum menjalankan pengukuran, lalu atur `INPUT_MODE`, `DETECTION_MODE`, dan nilai acuan manual (`MANUAL_TINGGI_SUBJEK_CM`, `MANUAL_LEBAR_OBJEK_CM`, `MANUAL_TINGGI_OBJEK_CM`) di bagian atas `2_ukur_subjek_objek.py`:

```bash
python 2_ukur_subjek_objek.py
```

Selama jendela pengukuran berjalan, tombol berikut mengatur jalannya pengujian:

- `1`: menandai kotak subjek secara manual dengan mouse.
- `2`: menandai kotak objek secara manual dengan mouse.
- `0`: menghapus kotak manual dan mengosongkan buffer *moving average*.
- `t`: berpindah antara mode `MANUAL` dan `AUTO`.
- `x`: menukar kamera kiri dan kanan pada mode `LIVE_SEPARATE`.
- `p`: menjeda atau melanjutkan tampilan video.
- `r`: menampilkan atau menutup jendela pemeriksa rektifikasi epipolar.
- `m`: menampilkan atau menutup jendela *debug mask* objek dan subjek.
- `c`: mencetak nilai *trackbar* HSV yang sedang aktif ke terminal.
- `q` atau `ESC`: menghentikan program, mencetak tabel evaluasi ke terminal, dan menyimpannya ke `hasil_evaluasi.csv`.

## Riwayat Pengujian dan Hasil Evaluasi

Repositori menyimpan dokumentasi tiga kali pengujian beserta satu gambar referensi objek. Pada percobaan kedua dan terakhir, objek uji mengacu pada karton luar Biskuit Khong Guan kaleng 1.600 gram (isi 6 kaleng) dengan dimensi katalog `445 x 355 x 250 mm` (`44.5 x 35.5 x 25.0 cm`) seperti terlihat pada `Referensi Ukuran Objek.jpg`. Ketiga pengujian tersebut mencatat nilai batas HSV yang sama saat program ditutup, yakni `LOWER_HSV = [95, 110, 70]` dan `UPPER_HSV = [130, 255, 255]`.

Tabel 1 merangkum perbandingan seluruh parameter pengukuran dari ketiga tangkapan layar pengujian yang tersimpan di repositori.

| Tahap Pengujian | Sumber Bukti | Tinggi Subjek: Manual / Program (Error) | Lebar Objek: Manual / Program (Error) | Tinggi Objek: Manual / Program (Error) | Rata-rata Jarak `Z` & Frame Valid |
|---|---|---|---|---|---|
| Test Pertama | `Arsip Test Pertama/Hasil Test Pertama.jpeg` | 170.00 / 192.05 cm (12.97%) | 20.00 / 16.07 cm (19.65%) | 7.00 / 12.05 cm (72.18%) | Subjek: 364.84 cm (583 frame), Objek: 342.18 cm (186 frame) |
| Percobaan Kedua | `Hasil Percobaan Kedua.jpg` | 175.00 / 203.29 cm (16.16%) | 44.50 / 25.55 cm (42.57%) | 35.50 / 35.78 cm (0.78%) | Subjek: 419.61 cm (2112 frame), Objek: 305.76 cm (687 frame) |
| Percobaan Terakhir | `Hasil Percobaan Terakhir.jpg` dan `hasil_evaluasi.csv` | 175.00 / 188.54 cm (7.74%) | 44.50 / 27.17 cm (38.94%) | 35.50 / 35.07 cm (1.20%) | Subjek: 388.93 cm (1649 frame), Objek: 325.07 cm (846 frame) |

Tabel 2 menampilkan isi lengkap berkas `hasil_evaluasi.csv` dari percobaan terakhir.

| Parameter | Ukuran Manual (cm) | Rata-rata Ukuran Program (cm) | Selisih (cm) | Persentase Error (%) |
|---|---:|---:|---:|---:|
| Tinggi Subjek | 175.00 | 188.54 | 13.54 | 7.74 |
| Lebar Objek | 44.50 | 27.17 | 17.33 | 38.94 |
| Tinggi Objek | 35.50 | 35.07 | 0.43 | 1.20 |

Jika dibandingkan dengan percobaan kedua, galat pengukuran tinggi subjek pada percobaan terakhir turun dari `16.16%` menjadi `7.74%`, dan galat lebar objek turun dari `42.57%` menjadi `38.94%`. Pengukuran tinggi objek tetap berada di sekitar angka acuan `35.50 cm` dengan selisih di bawah `0.5 cm` pada kedua pengujian terbaru (`0.78%` pada percobaan kedua dan `1.20%` pada percobaan terakhir).

Sebagai catatan konfigurasi kode saat ini, nilai default pada `2_ukur_subjek_objek.py` tertulis `MANUAL_TINGGI_SUBJEK_CM = 175.0`, `MANUAL_LEBAR_OBJEK_CM = 33.5`, dan `MANUAL_TINGGI_OBJEK_CM = 44.5`, sedangkan `hasil_evaluasi.csv` serta tangkapan layar percobaan kedua dan terakhir menggunakan acuan `44.50 cm` untuk lebar objek dan `35.50 cm` untuk tinggi objek.

### Dokumentasi Tangkapan Layar

Referensi dimensi objek (`Referensi Ukuran Objek.jpg`):

![Referensi Ukuran Objek](Referensi%20Ukuran%20Objek.jpg)

Hasil pengujian pertama (`Arsip Test Pertama/Hasil Test Pertama.jpeg`):

![Hasil Test Pertama](Arsip%20Test%20Pertama/Hasil%20Test%20Pertama.jpeg)

Hasil percobaan kedua (`Hasil Percobaan Kedua.jpg`):

![Hasil Percobaan Kedua](Hasil%20Percobaan%20Kedua.jpg)

Hasil percobaan terakhir (`Hasil Percobaan Terakhir.jpg`):

![Hasil Percobaan Terakhir](Hasil%20Percobaan%20Terakhir.jpg)
