# PRD: Sistem Absensi Wajah Berbasis Web (Open-Set Face Recognition) — v2.1

> Acuan utama pengembangan. Baca seluruh dokumen sebelum menulis kode.
> v2 menyamakan PRD dengan proposal PKM-AI final (4 anggota, sumber probe unknown, protokol evaluasi, kriteria keberhasilan).
> Jika PRD ini bertentangan dengan proposal, proposal yang berlaku; tanyakan ke developer sebelum mengubah perilaku.
> **v2.1** menambahkan keputusan developer setelah peninjauan PRD; semuanya ditandai **"Keputusan v2.1"** di bagian terkait.
> Jika desain di `docs/design/*.png` berbeda dengan PRD, **PRD yang menang** (lihat §12).

## 1. Ringkasan

Project mata kuliah Artificial Intelligence. Aplikasi web yang memakai webcam untuk absensi otomatis. Sistem mengenali **4 anggota kelompok** yang terdaftar dan menandai wajah lain sebagai **unknown** (open-set recognition).

Ekstraksi fitur wajah memakai embedding pretrained dari **DeepFace** (tidak melatih CNN). Bagian yang dikembangkan sendiri:

- Registrasi wajah dan pengumpulan dataset
- Logika pencocokan dengan threshold (dikenal vs unknown) dan konfirmasi multi-frame
- Evaluasi performa (FAR, FRR, EER, latensi) untuk memilih model, detector, dan threshold
- Aplikasi web: halaman absensi, registrasi, dashboard admin, log, dan export

## 2. Konteks Developer dan Cara Bekerja

- Satu developer, satu komputer (PC Windows, CPU). Developer menguasai Python tingkat menengah (paham OOP, pernah membuat script), tetapi **belum pernah membuat API/backend**.
- Deadline demo ±4 minggu. Prioritaskan versi yang berjalan end-to-end, baru dipoles.

Aturan kerja pengembangan:

1. Sebelum memulai setiap fase, jelaskan singkat dalam Bahasa Indonesia apa yang akan dibuat dan alasannya.
2. Kerjakan bertahap. Setelah setiap langkah selesai, jalankan kodenya (tes atau server) dan tunjukkan cara developer mengujinya sendiri.
3. Saat konsep baru pertama kali muncul (endpoint API, embedding, cosine distance, threshold, session cookie, lifespan, dependency injection), jelaskan dalam 2–3 kalimat.
4. Jangan menambah fitur di luar dokumen ini tanpa bertanya terlebih dahulu.
5. Kode, nama variabel, dan komentar dalam bahasa Inggris. Penjelasan ke developer, teks UI, dan README dalam bahasa Indonesia.
6. Perbarui `README.md` setiap kali satu fase selesai (cara install, cara menjalankan, keputusan teknis).
7. Jika terjadi error instalasi (terutama TensorFlow), jelaskan penyebabnya sebelum mencoba perbaikan.
8. **Jangan pernah mengarang angka** FAR, FRR, EER, akurasi, atau latensi. Angka hanya dari keluaran `scripts/evaluate.py` atau pengukuran nyata.
9. **Jangan membuka atau menampilkan isi foto** di `data/`. Kerjakan lewat path file saja.

## 3. Lingkungan Pengembangan

- PC **Windows** (x64), hanya CPU, tanpa GPU. Git Bash dan PowerShell tersedia.
- **Keputusan v2.1 (mesin):** satu-satunya mesin pengembangan adalah PC Windows ini; tidak ada dukungan macOS/Apple Silicon. Spesifikasi (dicatat untuk README dan laporan): AMD Ryzen 7 9800X3D (8 core, 16 thread), RAM 32 GB, Windows 11 Pro 64-bit; seluruh inferensi di CPU tanpa akselerasi GPU.
- **Python 3.11** (`py -3.11`), virtual environment `.venv`; panggil `.venv/Scripts/python` secara langsung.
- **Keputusan v2.3 (MacBook):** selain PC Windows, proyek juga dijalankan di MacBook developer untuk registrasi anggota dan demo (Python 3.11, `.venv/bin/python`, versi paket dari `requirements.lock.txt`). Angka evaluasi dan latensi untuk laporan tetap diukur di PC Windows di atas. Pada satu waktu hanya satu mesin yang memegang data utama (`app.db` + `data/`); data disalin utuh, tidak digabung.
- Gunakan `pathlib` dan path relatif terhadap root proyek; buka file teks dengan `encoding="utf-8"`.
- Jika instalasi TensorFlow gagal karena path terlalu panjang, aktifkan Windows Long Paths atau pindahkan proyek ke path yang lebih pendek; jika gagal memuat DLL, pasang Microsoft Visual C++ Redistributable terbaru.
- Periksa versi DeepFace yang terpasang dan sesuaikan pemanggilan API dengan versi tersebut. TensorFlow versi baru membutuhkan paket `tf-keras` untuk DeepFace.

## 4. Stack

| Lapisan | Pilihan |
|---|---|
| Backend | FastAPI + Uvicorn |
| Face recognition | DeepFace (embedding pretrained) + OpenCV |
| Perhitungan | NumPy |
| Database | SQLite dengan modul bawaan `sqlite3` (tanpa ORM, agar SQL-nya terlihat dan mudah dipelajari) |
| Frontend | HTML, CSS, dan JavaScript biasa di `app/static/`, disajikan oleh FastAPI (satu origin, tanpa CORS, tanpa framework) |
| Autentikasi | Satu akun admin, password di-hash dengan bcrypt, session cookie bertanda tangan (itsdangerous). **Keputusan v2.1:** cookie `httponly` dan `SameSite=Lax`; proteksi CSRF penuh di luar cakupan karena aplikasi berjalan lokal (catat di README). |
| Export | CSV (modul `csv`) dan XLSX (openpyxl) |
| Evaluasi | pandas + matplotlib |
| Testing | pytest + httpx |
| Deploy | Lokal terlebih dahulu; Dockerfile dan docker-compose disiapkan di M4 |

Konfigurasi melalui `.env` (sertakan `.env.example`): `MODEL_NAME`, `DETECTOR_BACKEND`, `THRESHOLD`, `GALLERY_STRATEGY`, `CONFIRM_FRAMES`, `ADMIN_USERNAME`, `ADMIN_PASSWORD_HASH`, `SECRET_KEY`, `DB_PATH`.

## 5. Arsitektur

```
Browser (webcam)
   │  frame JPEG lebar ±640 px setiap ±1 detik
   ▼
FastAPI ── POST /api/recognize
   │
   ├─ DeepFace: deteksi wajah → alignment → embedding 512-d
   ├─ Matcher: cosine distance ke embedding galeri
   │     jarak terkecil < threshold → kandidat anggota
   │     selain itu                → unknown
   ├─ Konfirmasi 3 frame berturut-turut
   └─ SQLite: catat absensi / event unknown
   │
   ▼
Browser menampilkan hasil (nama + skor / "Tidak dikenal" / "Wajah tidak terdeteksi")
```

Aturan pengenalan:

1. Frame dikirim sekitar 640 px (lebar), JPEG. Browser tidak mengirim frame baru sebelum respons sebelumnya diterima.
2. Tidak ada wajah → status `no_face`. Lebih dari satu wajah → proses wajah dengan bounding box terbesar.
3. Jarak = cosine distance (1 − cosine similarity). Jarak ke seorang anggota = **jarak minimum** ke seluruh embedding galerinya (pembanding: rata-rata 3 jarak terkecil, `top3`). Cocok hanya jika `jarak < threshold`.
4. **Konfirmasi multi-frame:** penghitung bertambah jika kandidat sama dengan frame sebelumnya, kembali ke 1 jika kandidat berganti, kembali ke 0 jika `unknown` atau `no_face`. Absensi dicatat saat penghitung mencapai N (default 3).
   - **Keputusan v2.1 (penghitung global):** penghitung konfirmasi bersifat global untuk server (satu kiosk saja), bukan per klien. Tulis ini sebagai asumsi di README.
   - **Keputusan v2.1 (event unknown):** satu event per *rangkaian* unknown. Event dicatat saat unknown muncul `CONFIRM_FRAMES` (3) frame berturut-turut, dengan `nearest_distance` = jarak terkecil selama rangkaian itu. Event berikutnya baru boleh dicatat setelah rangkaian terputus, yaitu ada frame `no_face` atau seorang anggota dikenali (`confirming`/`recognized`).
5. Satu orang hanya tercatat satu kali per sesi (UNIQUE di DB + cek di logika). Anggota yang sudah tercatat tetap ditampilkan namanya.
6. Model dimuat satu kali saat server start (FastAPI lifespan, warm-up), bukan setiap request. Galeri dimuat ke memori dan di-refresh setelah registrasi atau penghapusan.
   - **Keputusan v2.1 (blocking):** endpoint yang memanggil DeepFace ditulis sebagai `def` biasa (bukan `async def`) agar dijalankan di threadpool dan tidak memblokir event loop. Untuk uji kiosk, jalankan server **tanpa** `--reload`; `--reload` hanya saat mengubah frontend (reload memuat ulang model TensorFlow).
7. Respons `/api/recognize`: `{status: "recognized"|"confirming"|"unknown"|"no_face"|"no_session", name?, nim?, distance?, threshold, count?, recorded?, already_recorded?, latency_ms}`.
   - **Keputusan v2.1 (arti status):**
     - `confirming` = kandidat cocok, `count < CONFIRM_FRAMES`.
     - `recognized` = `count` sudah mencapai `CONFIRM_FRAMES`. `recorded=true` hanya disertakan pada frame saat absensi baru di-insert; `already_recorded=true` jika anggota itu sudah tercatat di sesi ini.

## 6. Dataset

```
data/                          # seluruhnya di .gitignore
  import/members.csv           # nim,name (untuk impor awal M1)
  import/<nim>/*.jpg           # foto galeri awal (M1, sebelum registrasi web ada)
  faces/<person_id>/*.jpg      # foto galeri resmi (hasil registrasi web atau impor)
  eval/known/<nim>/*.jpg       # probe dikenal: ≥10 foto per anggota, sesi berbeda, tidak tumpang tindih dengan galeri
  eval/unknown/local/*.jpg     # orang di luar kelompok yang memberi izin
  eval/unknown/lfw/*.jpg       # subset Labeled Faces in the Wild (citra asli berwarna)
  eval/unknown/imsfd/*.jpg     # subset Indonesian Muslim Student Face Dataset (CC BY-NC 3.0)
app.db                         # database SQLite (gitignored)
```

- Galeri: 15–20 foto per anggota, 5 pose bergantian (menghadap lurus, menoleh sedikit ke kiri, menoleh sedikit ke kanan, tersenyum, memakai kacamata opsional).
  - **Keputusan v2.2 (urutan pose):** tiap pose dikunjungi sekali, 4 foto berurutan per pose dengan variasi kecil (biasa, maju sedikit, mundur sedikit, dagu turun sedikit), bukan berganti pose tiap foto. Jumlah tetap 15–20 foto.
- Sumber publik: LFW http://vis-www.cs.umass.edu/lfw/ · IMSFD https://doi.org/10.17632/f6f3y6ndgw.1
- Semua pemilik wajah sudah memberi persetujuan. Foto orang unknown saat sistem berjalan tidak disimpan.

## 7. Fitur Versi 1

### F1. Registrasi wajah via web (khusus admin)
- Admin mengisi nama, NIM, dan mencentang persetujuan pemilik wajah; halaman memandu 15–20 foto dengan instruksi pose bergantian dan progres n/20.
- Frame tanpa wajah atau dengan lebih dari satu wajah ditolak dengan pesan jelas.
- Embedding disimpan ke DB beserta `model_name`. Foto disimpan di `data/faces/<person_id>/` agar embedding dapat dihitung ulang jika model diganti.
- Admin dapat menghapus orang dan melakukan registrasi ulang.
- **Keputusan v2.2 (ambil foto otomatis):** selain tombol, foto dapat diambil otomatis. Server lalu juga mengecek ukuran dan posisi wajah, cahaya, ketajaman, dan bahwa wajah itu tidak lebih mirip anggota lain. Arah kepala, senyum, dan kacamata tidak dapat dicek oleh detector; tombol manual tetap tersedia.
- **Selesai jika:** 4 anggota dapat didaftarkan dan orang yang baru didaftarkan langsung dikenali di halaman absensi.

### F2. Halaman absensi (mode kiosk)
- Meminta izin webcam, menampilkan preview, mengirim frame berkala.
- Menampilkan nama + NIM + jarak vs threshold, konfirmasi n/3, "Tidak dikenal", atau "Wajah tidak terdeteksi"; notifikasi "Absensi tercatat"; daftar yang sudah hadir di sesi ini.
- Hanya aktif jika ada sesi yang dibuka admin; jika tidak, tampilkan pesan.
- Pesan jelas saat izin kamera ditolak, server tidak merespons, atau model belum siap.
- Opsional: kotak di sekitar wajah.
- **Selesai jika:** anggota terdaftar tercatat < 5 detik; orang tidak terdaftar tampil "Tidak dikenal" dan tidak tercatat.

### F3. Sesi, log absensi, dan export
- Admin membuka dan menutup sesi (nama mata kuliah/pertemuan, waktu mulai, waktu selesai); maksimal satu sesi terbuka.
- Absensi dicatat dengan sesi, orang, waktu, dan jarak.
- Event unknown dicatat (waktu dan jarak terdekat) **tanpa foto**, satu event per rangkaian unknown (aturan di §5 butir 4, Keputusan v2.1).
- **Keputusan v2.1 (nama sesi):** nama sesi cukup satu teks bebas, mis. "Kecerdasan Buatan – Pertemuan 7". Tidak ada kolom mata kuliah atau ruang; skema tetap 5 tabel.
- Export rekap per sesi ke CSV dan XLSX (anggota yang tidak hadir ikut tercantum).

### F4. Login dan dashboard admin
- Login satu akun admin; seluruh halaman dan endpoint admin tidak dapat diakses tanpa login.
- Dashboard: sesi aktif (buka/tutup), rekap kehadiran, daftar orang terdaftar (jumlah foto, tanggal daftar, hapus, registrasi ulang), log unknown, tombol export, konfigurasi aktif (model, detector, threshold, strategi galeri).
- **Keputusan v2.1 (menu sidebar):** Dashboard, Sesi Absensi, Registrasi Wajah (memuat daftar anggota + hapus/registrasi ulang), Rekap Kehadiran, Log Unknown. Tidak ada menu Anggota, Evaluasi Model, dan Pengaturan. Rute halaman untuk Sesi Absensi dan Log Unknown belum ditetapkan di §9; tanyakan dulu saat Prompt 11.
- **Keputusan v2.1 (konfigurasi):** konfigurasi model hanya ditampilkan (read-only dari `.env`); tidak ada tombol "Ubah konfigurasi".
- **Keputusan v2.1 (aktivitas):** panel "Absensi Terbaru" diambil dari tabel `attendance` saja.

### F5. Evaluasi (script, wajib — inti nilai akademis)
- `scripts/evaluate.py --model --detector --strategy`.
- Galeri dari `data/faces/`, probe dikenal dari `data/eval/known/`, probe unknown dari `data/eval/unknown/*`. Cache embedding di `reports/cache/`.
- Sapuan threshold 0,00–1,00 langkah 0,01. Per probe dikenal: diterima dengan identitas benar = benar; ditolak = false rejection; diterima dengan identitas salah = **salah identitas** (tidak masuk FRR, dicatat di confusion matrix). Per probe unknown: diterima = false acceptance.
- FAR = FA / jumlah probe unknown; FRR = FR / jumlah probe dikenal; EER = titik FAR = FRR (interpolasi linear).
- Laporkan juga threshold dengan FAR terendah beserta FRR-nya, dan perbandingan strategi `min` vs `top3`.
- Latensi per frame (ekstraksi + pencocokan): rata-rata ± standar deviasi.
- 4 konfigurasi: {Facenet512, ArcFace} × {opencv atau yunet, retinaface}.
- Keluaran di `reports/`: CSV per konfigurasi, grafik FAR/FRR terhadap threshold, confusion matrix pada threshold EER, dan `summary.csv` (model, detector, strategi, n_known, n_unknown, threshold_eer, eer, far, frr, threshold_far_min, far_min, frr_at_far_min, latency_mean, latency_sd).
- Konfigurasi final = EER terendah di antara konfigurasi dengan latensi rata-rata < 1,5 detik; threshold EER-nya dipakai di `.env`.
- **Keputusan v2.2 (metode evaluasi):** probe yang wajahnya tidak terdeteksi dihitung **ditolak** (probe dikenal → false rejection; probe unknown → tidak diterima) dan jumlahnya dilaporkan terpisah. Probe lebih lebar dari 640 px diperkecil ke lebar 640 px seperti frame kiosk (tidak pernah diperbesar); foto galeri tetap ukuran asli. Bila FAR = FRR pada beberapa threshold berurutan, threshold EER = titik tengahnya; bila tidak pernah berpotongan, EER dibiarkan kosong. `far`/`frr` di `summary.csv` dihitung tepat pada `threshold_eer`.
- **Keputusan v2.1 (retinaface):** `retinaface` tetap dijalankan sebagai pembanding walaupun kemungkinan gugur karena latensi; itu temuan yang sah untuk laporan.
- **Keputusan v2.1 (Keterbatasan evaluasi):** dicatat sebagai bagian "Keterbatasan" yang masuk ke `docs/HASIL_UNTUK_LAPORAN.md`:
  1. Probe dikenal sedikit (±4 anggota × ≥10 foto), sehingga EER kasar.
  2. Threshold dipilih dan dilaporkan pada data yang sama (tanpa data uji terpisah).
  3. Evaluasi per foto, bukan per konfirmasi 3 frame, sehingga FAR/FRR sistem nyata dapat berbeda.

## 8. Konfigurasi Model Awal

| Parameter | Nilai awal | Catatan |
|---|---|---|
| Model | Facenet512 | Alternatif ArcFace; final dari F5 |
| Detector | `opencv` (atau `yunet`) | Cepat di CPU; pembanding `retinaface`. **Keputusan v2.1:** aplikasi mulai dengan `opencv`. Saat Prompt 3, cek apakah `yunet` didukung DeepFace yang terpasang; jika ya, bandingkan singkat dan beri rekomendasi, tetapi jangan mengganti tanpa bertanya. |
| Metric | cosine | |
| Threshold | Bawaan DeepFace: Facenet512 0,30; ArcFace 0,68 | Diganti hasil F5 |
| Strategi galeri | `min` | Pembanding `top3` |
| Frame konfirmasi | 3 | |

## 9. Endpoint API

| Method | Path | Fungsi | Auth |
|---|---|---|---|
| GET | `/` | Halaman absensi (kiosk) | – |
| POST | `/api/recognize` | Terima frame, kembalikan hasil | – |
| GET | `/api/kiosk/today` | Nama + jam yang sudah hadir di sesi terbuka | – |
| GET | `/api/health` | Status server dan model siap | – |
| GET | `/admin/login`, `/admin`, `/admin/register`, `/admin/rekap` | Halaman admin | admin (kecuali login) |
| POST | `/api/auth/login`, `/api/auth/logout` | Login/logout | – |
| GET / POST / DELETE | `/api/persons` | Daftar, tambah, hapus orang | admin |
| POST | `/api/persons/{id}/faces` | Upload frame registrasi | admin |
| GET / POST | `/api/sessions`, `/api/sessions/{id}/close` | Kelola sesi | admin |
| GET | `/api/sessions/{id}/attendance` | Rekap absensi | admin |
| GET | `/api/sessions/{id}/export?format=csv\|xlsx` | Export | admin |
| GET | `/api/unknown-events` | Log unknown | admin |

Boleh disesuaikan jika ada alasan jelas; catat perubahannya di README.

## 10. Model Data (5 tabel, sesuai proposal)

- `persons`: id, name, nim (UNIQUE), created_at
- `face_embeddings`: id, person_id, model_name, embedding (BLOB float32), image_path, created_at
- `sessions`: id, name, started_at, ended_at, is_open
- `attendance`: id, session_id, person_id, timestamp, distance — UNIQUE(session_id, person_id)
- `unknown_events`: id, session_id, timestamp, nearest_distance

Konfigurasi aktif dibaca dari `.env`, bukan tabel.

## 11. Struktur Folder

```
presensi-wajah/
├── app/
│   ├── main.py            # FastAPI app, lifespan, mount static
│   ├── config.py          # baca .env
│   ├── db.py              # koneksi + init tabel
│   ├── auth.py            # bcrypt, session cookie, require_admin
│   ├── face/
│   │   ├── engine.py      # wrapper DeepFace: load model, embed, wajah terbesar
│   │   └── matcher.py     # cosine distance, galeri, threshold, konfirmasi multi-frame (murni numpy)
│   ├── metrics.py         # FAR, FRR, EER (fungsi murni)
│   ├── routers/           # recognize, persons, sessions, auth
│   └── static/            # index.html, admin/, css/, js/
├── scripts/
│   ├── make_password_hash.py
│   ├── register_from_folder.py
│   ├── identify_one.py
│   └── evaluate.py
├── data/                  # gitignored
├── reports/               # hasil evaluasi (cache/ gitignored)
├── tests/
├── docs/                  # PRD, PROMPTS, desain UI
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── requirements.txt
└── README.md
```

## 12. Desain UI

Acuan: `docs/design/1_Halaman_Absensi_Kiosk.png`, `2_Dashboard_Admin.png`, `3_Registrasi_Wajah.png`, `4_Rekap_Kehadiran.png`.
Gaya: header putih, sidebar admin biru `#1572C4`, kartu peran `#0B2742`, aksen oranye (`#B35A00` teks/tombol, `#F28C00` dekorasi), latar `#F4F5F7`, kartu putih ber-border `#E3E6EA`, font Open Sans. Nama produk "PresensiWajah"; jangan pakai logo atau nama BINUSMAYA.

**Keputusan v2.1 (desain vs PRD):** PRD yang menang. Ikuti tampilan dan warna gambar, dengan pengecualian:
- Kartu peran hanya menampilkan "Admin", tanpa tombol GANTI. Tidak ada lonceng notifikasi.
- Menu sidebar sesuai §7 F4 (tanpa Anggota, Evaluasi Model, Pengaturan).
- Konfigurasi model read-only; tanpa tombol "Ubah konfigurasi".
- Tanpa filter mata kuliah dan ruang; nama sesi satu teks bebas. Skema tetap 5 tabel.
- "Aktivitas Terbaru" diganti "Absensi Terbaru" dari tabel `attendance`.
- Data pribadi (nama/NIM) di gambar desain dianggap aman karena repo bersifat privat.

## 13. Di Luar Cakupan Versi 1

- Anti-spoofing (dibahas sebagai keterbatasan di laporan)
- CCTV, multi-kamera, integrasi BINUSMAYA
- Melatih atau fine-tune CNN, GPU
- Multi-role (admin, dosen, asisten)
- Framework frontend (React, Next.js)

## 14. Kebutuhan Non-Fungsional

- **Latensi:** < 1,5 detik per frame di PC pengembangan. Catat spesifikasi CPU dan RAM PC ini di README karena laporan perlu menyebutkannya.
- **Privasi:** `data/` dan file database di `.gitignore`. Foto unknown tidak disimpan.
- **Webcam:** hanya jalan di `localhost` atau HTTPS; jelaskan di README.
- **Docker:** Docker Desktop di Windows (backend WSL 2). Bobot model diunduh saat build image.
- **Testing:** unit test matcher (threshold, top3, konfirmasi multi-frame) dan metrik (FAR/FRR/EER) dengan data buatan; tes endpoint dengan engine di-mock.

## 15. Milestone (±4 minggu)

| Fase | Hari | Hasil |
|---|---|---|
| M1 | 1–4 | Setup environment. Script CLI: impor folder foto → embedding → uji satu foto (dikenal atau unknown) |
| M2 | 5–10 | FastAPI + SQLite + `/api/recognize` + halaman absensi dengan webcam |
| M3 | 11–17 | Login, sesi, log, export, registrasi via web, dashboard admin |
| M4 | 18–23 | Script evaluasi, pemilihan model dan threshold final, Dockerfile |
| M5 | 24–28 | Perbaikan, README lengkap, bahan laporan, latihan demo |

Jika waktu tidak cukup, urutan pengorbanan: kotak wajah di video → perbandingan detector → tampilan dashboard. **F5 tidak boleh dikorbankan.**

## 16. Kriteria Keberhasilan (Tabel 5 proposal) / Definition of Done

| No | Kriteria | Target | Cara uji |
|---|---|---|---|
| 1 | Registrasi anggota | 4 anggota terdaftar lewat halaman web | Uji fungsional |
| 2 | Pencatatan anggota | Tercatat < 5 detik | Ukur sejak wajah tampil sampai notifikasi |
| 3 | Penolakan wajah lain | "Tidak dikenal", tidak tercatat | Uji dengan orang di luar galeri |
| 4 | Latensi | < 1,5 detik per frame | Ukur di laptop pengembangan |
| 5 | Keamanan dashboard | Tidak dapat diakses tanpa login | Buka halaman admin tanpa login |
| 6 | Export rekap | CSV dan XLSX terunduh | Uji fungsional |
| 7 | Evaluasi | Tabel perbandingan, grafik FAR/FRR, EER, threshold terpilih di `reports/` | Cek keluaran script |
| 8 | Deployment | Berjalan via `docker compose up` | Jalankan di mesin pengembangan |

Ditambah: README menjelaskan instalasi, cara menjalankan, cara evaluasi, dan keputusan teknis.
