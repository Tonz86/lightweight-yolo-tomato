# Lightweight YOLO + Data Augmentation untuk Ketahanan Deteksi Penyakit Daun Tomat

Tugas Citra dan Visi Komputer

**Nama :** Toni Akbar Sebastiansyah
**NIM :** 242410102004

## Deskripsi
Menguji apakah data augmentation (termasuk augmentasi cuaca sintetis: kabut, hujan, cahaya kuat, cahaya redup, blur) meningkatkan ketahanan model YOLO ringan (YOLO11n, sekitar 2,6 juta parameter) terhadap kondisi lingkungan nyata. Tiga eksperimen dibandingkan: `baseline` (tanpa augmentasi), `aug` (augmentasi standar), dan `aug_weather` (augmentasi standar + gambar bercuaca sintetis).

## Isi repository
| File | Keterangan |
|---|---|
| `weather_aug.py` | membuat test set 5 kondisi gangguan dan data train bercuaca |
| `train_eval.py` | melatih dan mengevaluasi 3 eksperimen, hasil ke `results.csv` |
| `tomato_yolo_colab_final.ipynb` | notebook Colab lengkap dengan output |
| `results.csv` | hasil evaluasi (18 baris) |
| `hasil_eksperimen_tomato_yolo.xlsx` | tabel dan grafik ringkasan hasil |

## Dataset
[ISI LINK DATASET ROBOFLOW] (format YOLOv8: train/valid/test). Dataset tidak diupload ke repo ini.

## Cara menjalankan
1. Buka `tomato_yolo_colab_final.ipynb` di Google Colab dan aktifkan GPU T4.
2. Unduh dataset dari link di atas, lalu siapkan `weather_aug.py`, `train_eval.py`, dan `tomato.zip` di folder `tomato_project` pada Google Drive.
3. Jalankan sel dari atas ke bawah.

Atau lewat terminal:
```
pip install ultralytics opencv-python-headless pyyaml
python weather_aug.py --root datasets/tomato --out datasets/tomato_weather
python train_eval.py --root datasets/tomato --aug-root datasets/tomato_weather --model yolo11n.pt --epochs 50
```

## Hasil (mAP50)
| Eksperimen | clean | fog | strong_light | low_light | rain | blur | rata-rata 5 gangguan |
|---|---|---|---|---|---|---|---|
| baseline | 0,9671 | 0,7795 | 0,8935 | 0,9172 | 0,9556 | 0,8555 | 0,8803 |
| aug | 0,9898 | 0,9742 | 0,9596 | 0,9781 | 0,9810 | 0,9487 | 0,9683 |
| aug_weather | 0,9911 | 0,9878 | 0,9806 | 0,9875 | 0,9889 | 0,9785 | 0,9847 |

Baseline turun paling besar pada kabut dan blur. Augmentasi standar dan terutama augmentasi cuaca mengurangi penurunan itu tanpa menurunkan akurasi pada data bersih.

## Keterbatasan
- Gangguan pada data uji dibuat dengan fungsi yang sama dengan augmentasi cuaca di data train, jadi belum tentu sama dengan foto cuaca asli.
- Satu kali run dan satu seed.
- Akurasi data bersih sangat tinggi; dataset mungkin relatif mudah.

## Estimasi dukungan kode terhadap topik: sekitar 50%
Augmentasi (sekitar 90%), ketahanan kondisi nyata (sekitar 80%), lightweight YOLO (sekitar 20%, memakai model nano bawaan Ultralytics tanpa modifikasi arsitektur).

## Referensi
[ISI daftar paper]
