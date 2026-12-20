## PresensiWajah

Sistem absensi berbasis web dengan *open-set face recognition* (proyek mata kuliah Artificial Intelligence, BINUS @Malang).
Webcam mengenali **3 anggota terdaftar** dan menandai wajah lain sebagai `unknown` berdasarkan jarak (*distance threshold*)
pada *face embedding* dari model DeepFace yang sudah dilatih (**tidak melatih CNN dari nol**). Anggota keempat (Efraim Marvel Oentoro)
tidak didaftarkan dan fotonya dipakai sebagai probe unknown.

Atas permintaan dosen pendamping juga dicoba **training tambahan**: satu lapisan linear 512 × 512 di atas Facenet512 yang dibekukan,
dilatih dengan triplet loss pada data LFW/IMSFD (`scripts/prepare_train_data.py`, `scripts/train_head.py`). Hasilnya tidak lebih baik
dari tanpa training, sehingga aplikasi tetap memakai model asli. Rinciannya ada di Lampiran 7 laporan.

- Acuan pengembangan: [docs/PRD.md](docs/PRD.md)

## Status

| Fase | Isi | Status |
|---|---|---|
| M1 | Lingkungan, engine wajah, matcher, impor galeri, uji satu foto | selesai |
| M2 | Server, `/api/recognize`, halaman absensi (kiosk) | selesai |
| M3 | Login admin, sesi, rekap, export, registrasi via web, dashboard | selesai |
| M4 | Evaluasi FAR/FRR/EER dan pemilihan model/threshold, Docker | evaluasi selesai (3 konfigurasi, `reports/`); final ArcFace + yunet, threshold 0,47; training tambahan dicoba; Docker dilewati |
| M5 | Finalisasi, bahan laporan | selesai |

Angka FAR, FRR, EER, dan latensi ada di `reports/summary.csv` (diukur di PC Windows, CPU). Sejak 18 Des 2026 aplikasi memakai
ArcFace + `yunet` dengan threshold 0,47 (bukan bawaan DeepFace 0,68, yang pada evaluasi menerima terlalu banyak orang asing).

## Prasyarat

- Windows 64-bit **atau macOS** (MacBook dipakai untuk registrasi dan demo; lihat *Menjalankan di macOS*), **Python 3.11**, Git. Hanya CPU (tanpa GPU).
- Spesifikasi PC pengembangan (untuk laporan): AMD Ryzen 7 9800X3D (8 core, 16 thread), RAM 32 GB, Windows 11 Pro 64-bit.
- Webcam. Browser hanya mengizinkan kamera di `http://localhost` atau HTTPS, jadi buka aplikasi lewat `http://localhost:8000`
  (alamat IP seperti `http://192.168.x.x:8000` memblokir kamera).
- Koneksi internet saat pertama kali menjalankan: DeepFace mengunduh bobot model (Facenet512 ±91 MB) dan file Haar cascade ke
  `C:\Users\<nama>\.deepface\`.

## Instalasi

Semua perintah dijalankan di PowerShell dari folder proyek (`presensi-wajah`).

```bash
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.lock.txt
Copy-Item .env.example .env
```

Isi `.env`:

1. `ADMIN_PASSWORD_HASH`: jalankan `.venv\Scripts\python scripts\make_password_hash.py`, ketik password dua kali, salin barisnya.
2. `SECRET_KEY`: string acak yang panjang (mis. `.venv\Scripts\python -c "import secrets; print(secrets.token_urlsafe(48))"`).
3. Sisanya boleh dibiarkan. `THRESHOLD` kosong berarti memakai nilai bawaan model.

| Variabel | Arti | Bawaan |
|---|---|---|
| `MODEL_NAME` | model embedding (`Facenet512`, `ArcFace`); dipakai `ArcFace` sejak 18 Des 2026. **Setelah mengganti, jalankan `scripts/reembed_gallery.py --from-model <model lama>`** | `Facenet512` |
| `DETECTOR_BACKEND` | detector wajah (`opencv`, `retinaface`, `yunet`); dipakai `yunet` sejak 18 Des 2026. **Setelah mengganti, jalankan `scripts/reembed_gallery.py`** | `opencv` |
| `THRESHOLD` | batas jarak cosine; kosong = bawaan model | kosong |
| `GALLERY_STRATEGY` | `min` (jarak terkecil) atau `top3` (rata-rata 3 terkecil) | `min` |
| `CONFIRM_FRAMES` | jumlah frame berturut-turut sebelum absensi tercatat | `3` |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD_HASH` | akun admin (hash bcrypt) | `admin` / kosong |
| `SECRET_KEY` | kunci penanda tangan cookie sesi | wajib diganti |
| `DB_PATH` / `FACES_DIR` | file database SQLite / folder foto galeri | `app.db` / `data/faces` |

## Menjalankan di macOS

1. Pasang Python 3.11.x dari https://www.python.org/downloads/macos/, lalu jalankan sekali *Applications → Python 3.11 → Install Certificates.command*
   (tanpa ini model tidak bisa diunduh).
2. Salin folder proyek ke Mac (tanpa `.venv`). Salin juga **data** dari mesin yang sedang memegang data utama: `app.db` dan folder `data/`
   (lewat flashdisk atau Google Drive berakses terbatas, bukan Git; hentikan server dulu sebelum menyalin `app.db`).
3. Di Terminal, dari folder proyek: `bash scripts/setup_mac.sh` (membuat `.venv`, memasang versi yang sama dengan PC Windows, menjalankan tes).
4. Isi `.env` (password admin dan `SECRET_KEY`, sama seperti di Windows), lalu jalankan `.venv/bin/python -m uvicorn app.main:app --port 8000`.
5. Izinkan kamera untuk browser di *System Settings → Privacy & Security → Camera*.
6. Detector `yunet` memakai bobot `face_detection_yunet_2023mar.onnx` (±230 KB) dan model ArcFace memakai `arcface_weights.h5`.
   Salin keduanya dari `~/.deepface/weights/` di PC ke folder yang sama di Mac bila Mac tidak bisa mengunduhnya sendiri.

Semua perintah lain sama, dengan `.venv/bin/python` menggantikan `.venv\Scripts\python`. **Hanya satu mesin memegang data utama pada satu waktu**:
setelah anggota mendaftar di Mac, salin `app.db` dan `data/` kembali ke PC sebelum evaluasi. Dua salinan yang diubah bersamaan tidak bisa digabung.

## Menjalankan

```bash
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

Tunggu sampai muncul `Uvicorn running on http://127.0.0.1:8000`. Model dimuat di latar belakang (±5–10 detik); kiosk
menampilkan "Memuat model…" sampai siap. **Jangan memakai `--reload` untuk uji kiosk**: setiap perubahan file memuat ulang model TensorFlow.
Hentikan server dengan `Ctrl+C`.

| Halaman | Alamat |
|---|---|
| Kiosk absensi (publik) | http://localhost:8000 |
| Login admin | http://localhost:8000/admin/login |
| Dashboard | http://localhost:8000/admin |
| Registrasi wajah | http://localhost:8000/admin/register |
| Rekap kehadiran | http://localhost:8000/admin/rekap |

## Cara memakai

1. **Daftarkan anggota.** Login → *Registrasi Wajah* → isi nama, NIM, centang persetujuan → ambil 15–20 foto dalam 5 pose
   (lurus, menoleh kiri, menoleh kanan, tersenyum, berkacamata bila ada), 4 foto per pose. Tekan *Ambil otomatis* agar foto diambil sendiri
   saat wajah, posisi, cahaya, dan ketajaman sudah sesuai, atau *Ambil foto* untuk satu per satu. Frame tanpa wajah atau dengan lebih dari satu wajah ditolak; wajah kecil di latar (orang lalu-lalang) diabaikan, lihat *Keputusan teknis*.
   Anggota langsung dikenali di kiosk tanpa memulai ulang server.
   *Alternatif untuk uji awal:* taruh `members.csv` (`nim,name`) dan foto di `data/import/<nim>/`, lalu
   `.venv\Scripts\python scripts\register_from_folder.py data/import`.
2. **Buka sesi.** Dashboard → kartu *Sesi Aktif* → isi nama sesi → *Buka sesi*. Maksimal satu sesi terbuka.
3. **Absensi.** Buka halaman kiosk. Anggota tercatat setelah wajah yang sama dikenali pada 3 frame berturut-turut; wajah lain tampil
   "Tidak dikenal" dan hanya dicatat sebagai kejadian unknown (waktu + jarak terdekat, **tanpa foto**).
4. **Tutup sesi dan lihat rekap.** *Rekap Kehadiran* → pilih sesi → *Export CSV* atau *Export XLSX*. Anggota yang tidak hadir tetap tercantum
   sebagai "Tidak hadir".
5. **Uji satu foto lewat terminal:** `.venv\Scripts\python scripts\identify_one.py <path-foto>`.
6. **Mengganti detector atau model.** Embedding disimpan bersama nama model, tetapi **tidak** bersama nama detector, padahal detector menentukan
   potongan wajah. Setelah mengubah `DETECTOR_BACKEND` (atau `MODEL_NAME`) di `.env`: hentikan server, lalu
   `.venv\Scripts\python scripts\reembed_gallery.py --dry-run` (cek saja) dan `.venv\Scripts\python scripts\reembed_gallery.py`
   (database dicadangkan otomatis ke `app-backup-<tanggal-jam>.db`). Bila ada satu foto galeri tanpa wajah, database tidak diubah sama sekali.
   Setelah mengubah `MODEL_NAME`, model baru belum punya embedding galeri (embedding tidak dibandingkan antar-model), jadi pakai
   `scripts\reembed_gallery.py --from-model <model lama>`: embedding model baru dibuat dari foto galeri yang sama dan **ditambahkan**;
   embedding model lama tetap ada, sehingga kembali ke model lama cukup dengan mengubah `.env` lagi.

Dashboard menampilkan rekap kehadiran per anggota, sesi aktif (buka/tutup), konfigurasi model (hanya-baca; ubah lewat `.env`),
kejadian unknown, absensi terbaru, daftar anggota (registrasi ulang, hapus), dan riwayat sesi.
Anggota yang pernah hadir **tidak bisa dihapus** (riwayatnya ikut hilang); pakai *Registrasi ulang* untuk mengganti fotonya.

## Pengujian

```bash
.venv\Scripts\python -m pytest -q -m "not slow"   # cepat: model DeepFace tidak dimuat (engine di-mock)
.venv\Scripts\python -m pytest -q                 # semua, termasuk tes yang memuat model asli
```

## Evaluasi (FAR, FRR, EER, latensi)

Siapkan foto (semuanya di luar Git, tanpa foto yang sama dengan galeri):

```
data/eval/known/<nim>/*.jpg        minimal 10 foto per anggota, hari berbeda dari foto galeri
data/eval/unknown/local/*.jpg      orang di luar kelompok yang memberi izin
data/eval/unknown/lfw/*.jpg        subset LFW (gambar asli berwarna, bukan versi scikit-learn)
data/eval/unknown/imsfd/*.jpg      subset IMSFD (CC BY-NC 3.0)
```

Jalankan satu konfigurasi (strategi `min` dan `top3` sekaligus):

```bash
.venv\Scripts\python scripts\evaluate.py --model Facenet512 --detector opencv
```

Script **berhenti tanpa menulis hasil** bila ada anggota tanpa galeri atau probe, NIM yang tidak terdaftar, tidak ada probe unknown,
file yang tidak bisa dibaca, atau foto yang sama dipakai dua kali (galeri dan probe, atau dikenal dan unknown; dicek dengan SHA-256).
Kekurangan jumlah foto hanya diberi peringatan. Embedding disimpan di `reports/cache/<model>_<detector>.npz`, sehingga jalan berikutnya
hanya menghitung foto yang baru atau berubah.

| File di `reports/` | Isi |
|---|---|
| `summary.csv` | satu baris per model + detector + strategi (kolom sesuai PRD); baris lama untuk konfigurasi yang sama diganti |
| `<model>_<detector>_<strategi>.csv` | FAR, FRR, jumlah FA/FR/salah identitas/benar untuk threshold 0,00–1,00, plus FAR per sumber unknown |
| `<model>_<detector>_<strategi>.png` | grafik FAR/FRR terhadap threshold, garis di threshold EER |
| `<model>_<detector>_<strategi>_confusion.csv` | confusion matrix pada threshold EER (baris: identitas asli; kolom: prediksi atau "ditolak") |
| `<model>_<detector>_<strategi>_info.json` | jumlah foto, wajah tak terdeteksi, >1 wajah, peringatan, versi, mesin, sidik jari data |

Metode: diterima hanya jika `jarak < threshold`; anggota yang diterima sebagai anggota lain dihitung **salah identitas** (tidak masuk FRR);
foto tanpa wajah terdeteksi dihitung **ditolak**; probe lebih lebar dari 640 px diperkecil ke 640 px seperti frame kiosk; wajah terbesar yang dipakai;
EER dengan interpolasi linear (titik tengah bila FAR = FRR di beberapa threshold, kosong bila tidak berpotongan); FAR terendah: seri → FRR terendah →
threshold terkecil; latensi = ekstraksi + pencocokan per probe (rata-rata ± SD), diukur saat embedding dihitung.
Jarak per foto (dengan nama file) hanya disimpan di `reports/cache/`, yang tidak ikut Git.

## API

Semua endpoint admin mengembalikan 401 tanpa login. Perubahan dari tabel PRD §9 ditandai ⚑.

| Method | Path | Fungsi | Auth |
|---|---|---|---|
| GET | `/` | halaman kiosk | – |
| POST | `/api/recognize` | terima satu frame (multipart `frame`), kembalikan hasil pengenalan | – |
| GET | `/api/kiosk/today` | sesi terbuka, yang sudah hadir, semua anggota (nama + jam), konfigurasi tampilan | – |
| GET | `/api/health` | status server dan `model_ready` | – |
| GET | `/admin/login` | halaman login | – |
| GET | `/admin`, `/admin/register`, `/admin/rekap` | halaman admin (dialihkan ke login bila belum masuk) | admin |
| POST | `/api/auth/login`, `/api/auth/logout` | masuk / keluar | – |
| GET | `/api/auth/me` ⚑ | siapa yang login | admin |
| GET | `/api/config` ⚑ | konfigurasi aktif (hanya-baca) | admin |
| GET / POST | `/api/persons` | daftar / tambah anggota (persetujuan wajib) | admin |
| DELETE | `/api/persons/{id}` | hapus anggota tanpa riwayat hadir (409 bila ada) | admin |
| POST | `/api/persons/{id}/faces` | unggah satu frame registrasi (tepat 1 wajah, maks. 20); `?strict=true` ⚑ juga mengecek kualitas dan identitas | admin |
| DELETE | `/api/persons/{id}/faces` ⚑ | registrasi ulang: hapus semua foto, riwayat tetap | admin |
| GET / POST | `/api/sessions` | daftar sesi / buka sesi (409 bila masih ada yang terbuka) | admin |
| POST | `/api/sessions/{id}/close` | tutup sesi | admin |
| GET | `/api/sessions/{id}/attendance` | rekap satu sesi | admin |
| GET | `/api/sessions/{id}/export?format=csv\|xlsx` | export rekap | admin |
| GET | `/api/attendance/summary` ⚑ | hadir / total sesi per anggota (grafik dashboard) | admin |
| GET | `/api/unknown-events?session_id=&limit=` | log kejadian unknown | admin |

Respons `/api/recognize`: `status` ∈ `recognized`, `confirming`, `unknown`, `no_face`, `no_session`, plus `name`, `nim`, `distance`, `threshold`,
`count`, `recorded`, `already_recorded`, `area` (posisi wajah di frame, untuk kotak di video), dan `latency_ms`.
Saat model masih dimuat, `/api/recognize` menjawab HTTP 503 `model_not_ready`.

## Struktur folder

```
app/
  main.py            FastAPI, lifespan (memuat model di latar belakang), router, file statis
  config.py          pembacaan .env
  db.py              SQLite (5 tabel), pemuat galeri
  auth.py            bcrypt + cookie sesi bertanda tangan (itsdangerous), require_admin
  face/engine.py     pembungkus DeepFace (muat model sekali, embed, wajah terbesar)
  face/quality.py    cek kualitas frame registrasi otomatis (ukuran, posisi, cahaya, ketajaman)
  face/matcher.py    jarak cosine, galeri, keputusan threshold, konfirmasi multi-frame (murni numpy)
  routers/           recognize, auth, pages (halaman admin terlindungi), sessions, persons, config_info
  static/            index.html (kiosk), admin/*.html, css/, js/
  metrics.py         FAR, FRR, EER, confusion matrix (fungsi murni)
scripts/             make_password_hash, register_from_folder, identify_one, evaluate, reembed_gallery
tests/               pytest (engine di-mock; foto sungguhan tidak dipakai)
data/                foto dan galeri (di .gitignore, tidak ikut Git)
reports/             hasil evaluasi (M4)
docs/                PRD, urutan prompt, desain UI
```

## Keputusan teknis dan asumsi

- **Pengenalan:** jarak cosine ke seluruh embedding galeri; cocok hanya jika `jarak < threshold` (jarak persis sama dengan threshold = unknown).
  Strategi `min` memakai jarak terkecil per anggota; `top3` memakai rata-rata 3 jarak terkecil.
- **Konfirmasi multi-frame bersifat global** untuk server (satu kiosk), bukan per klien. Itu asumsi desain: dua kiosk bersamaan
  akan saling mengacaukan penghitung.
- **Event unknown:** satu event per rangkaian 3 frame unknown berturut-turut (jarak = nilai terkecil rangkaian); rangkaian terputus oleh
  frame tanpa wajah atau anggota yang dikenali. Foto orang tidak dikenal tidak pernah disimpan.
- **Satu orang satu kali per sesi** dijaga dua lapis: pengecekan di kode dan `UNIQUE(session_id, person_id)` di database.
  **Satu sesi terbuka** juga dijaga dua lapis (kode + indeks unik di database).
- **Model dimuat sekali** saat start, di thread latar; endpoint yang memanggil DeepFace berupa `def` biasa (threadpool) dengan satu kunci,
  sehingga event loop tidak terblokir dan dua frame tidak diproses bersamaan.
- **Embedding disimpan bersama `model_name`**; galeri hanya memuat embedding model aktif, dan embedding antar-model tidak pernah dibandingkan.
  Foto asli disimpan di `data/faces/<id>/` agar embedding bisa dihitung ulang jika model diganti.
- **Wajah di latar saat registrasi:** hanya wajah dengan luas kotak ≥ 25% wajah terbesar yang dihitung (`BACKGROUND_FACE_RATIO`
  di `app/routers/persons.py`), dan yang disimpan selalu wajah terbesar. Orang yang lewat ±2× lebih jauh dari kamera (luas ±¼) diabaikan,
  sehingga registrasi bisa dilakukan di kelas; orang yang berdiri sejajar tetap membuat foto ditolak. Wajah kedua yang lebih sempit dari
  12% lebar frame (batas `MIN_FACE_WIDTH` mode otomatis) juga diabaikan: di uji MacBook, `opencv` kadang tidak menemukan wajah asli dan
  malah menemukan 2 kotak palsu ±55 px di latar. Angka 25% dan 12% adalah parameter desain, bukan hasil evaluasi.
- **Anggota baru setelah sesi berakhir** tidak dianggap "Tidak hadir" di rekap sesi lama.
- **Keamanan:** satu akun admin; password di-hash bcrypt; cookie sesi `HttpOnly`, `SameSite=Lax`, berlaku 8 jam, ditandatangani `SECRET_KEY`
  (berhenti berlaku jika `SECRET_KEY`, username, atau hash password diganti). Folder `app/static/admin/` sengaja tidak disajikan sebagai
  file statis, supaya halaman admin tidak bisa dibuka tanpa login. Export CSV/XLSX menetralkan nama yang diawali `=`, `+`, `-`, `@` (formula injection).

## Keterbatasan

- Proteksi CSRF penuh **di luar cakupan** (aplikasi berjalan lokal); cookie `SameSite=Lax` adalah satu-satunya mitigasi.
- Tidak ada pembatasan percobaan login. Logout hanya menghapus cookie di browser; cookie yang sudah tersalin tetap berlaku sampai kedaluwarsa.
- Tidak ada anti-spoofing (foto/layar ponsel bisa mengelabui), tidak ada dukungan CCTV atau banyak kamera, dan hanya satu role (admin).
- Detector `opencv` (Haar cascade) cepat tetapi lemah untuk wajah miring atau kecil. Sejak 18 Des 2026 aplikasi memakai `yunet`
  (hasil evaluasi di `reports/summary.csv`); `retinaface` tidak dievaluasi. Catatan lama tentang `opencv`:
  Di ruangan dengan jendela/tirai bergaris, `opencv` pernah mendeteksi "wajah" palsu yang **lebih besar** dari wajah asli; kiosk lalu memproses
  kotak palsu itu (hasil "Tidak dikenal"). Aturan ukuran di atas tidak menolong kasus ini, dan skor keyakinan `opencv` tidak cukup membedakan.
- Mode *Ambil otomatis* tidak bisa memastikan arah kepala, senyum, atau kacamata (hanya kotak wajah yang dipakai). Batas kualitasnya
  di `app/face/quality.py` disetel dengan `opencv` dan merupakan penyetelan awal, bukan hasil evaluasi. Penjaga identitasnya hanya mengenali anggota yang sudah punya foto galeri.
- Jangan menjalankan `register_from_folder.py` lagi setelah registrasi lewat web: skrip itu mengganti embedding anggota dengan foto di `data/import`.
- Hasil evaluasi (PC Windows, `reports/`) memakai probe dikenal sedikit (50 foto, 3 anggota) dan threshold dipilih pada data yang sama.
  Dengan Facenet512, probe Fariel dikenali sebagai Christofer (10 dari 11 pada evaluasi YuNet); dengan ArcFace tidak ada salah identitas.

## Docker

Dilewati atas keputusan developer (18 Des 2026): Docker Desktop tidak dipasang di PC pengembangan, sehingga
kriteria keberhasilan 8 (deployment via `docker compose up`) tidak terpenuhi. Aplikasi dijalankan langsung dengan Python (lihat di atas).
