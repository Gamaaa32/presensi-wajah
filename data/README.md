# Folder data (tidak di-commit)

```
data/
  import/members.csv           # nim,name (4 baris) — untuk impor awal M1
  import/<nim>/*.jpg           # 3–20 foto awal per anggota
  faces/<person_id>/*.jpg      # dibuat otomatis oleh registrasi/impor
  eval/known/<nim>/*.jpg       # ≥10 foto per anggota, hari berbeda dari galeri
  eval/unknown/local/*.jpg     # orang luar kelompok yang memberi izin
  eval/unknown/lfw/*.jpg       # subset LFW (citra asli berwarna)
  eval/unknown/imsfd/*.jpg     # subset IMSFD (CC BY-NC 3.0)
```

- LFW: http://vis-www.cs.umass.edu/lfw/ — jangan pakai `fetch_lfw_people` scikit-learn (sudah dipotong dan abu-abu).
- IMSFD: https://doi.org/10.17632/f6f3y6ndgw.1
- Simpan bukti persetujuan setiap orang yang fotonya dipakai. Cadangkan folder ini di Google Drive dengan akses terbatas.
