# Deteksi Penggunaan Helm pada Pengendara Motor

Proyek kelompok **IS794 Deep Learning** yang membandingkan YOLO26m dan RT-DETR-L untuk mendeteksi penggunaan helm pada pengendara motor. Demo Streamlit menggunakan YOLO26m untuk menggambar kotak deteksi dan menampilkan label `helmet` atau `nohelmet` pada foto dan webcam.

## Demo Streamlit

[Buka demo deteksi helm](https://nama-app.streamlit.app)

- **Webcam live** — Klik **Start** dan izinkan kamera. Preview dicerminkan seperti cermin, dan hasil deteksi diperbarui selama video berjalan.
- **Unggah foto** — Pilih gambar JPG atau PNG untuk melihat hasil deteksi pada satu foto.

## Poster Penelitian

Poster kelompok merangkum tujuan penelitian, alur pengolahan dataset, dan perbandingan hasil YOLO26m dengan RT-DETR-L.

![Poster penelitian IS794 tentang deteksi penggunaan helm pada pengendara motor](assets/poster-is794.png)
<img width="890" height="1268" alt="image" src="https://github.com/user-attachments/assets/aaefdbd9-0496-4ef5-a615-5d42a1badcb3" />

## Dataset dan evaluasi

Foto asli disimpan di Google Drive dan digunakan untuk eksplorasi data (EDA). Ekspor berlabel **Roboflow v11** digunakan untuk training, validation, dan test. Dari 400 gambar, **280** digunakan untuk training, **60** untuk validation, dan **60** untuk test. Dataset penelitian dan API key Roboflow tersimpan terpisah dari repo deployment.

Checkpoint kedua model utama dipilih menggunakan validation set. Resolusi inferensi **640 piksel** digunakan untuk perbandingan utama, dengan **800 piksel** sebagai uji tambahan pada bobot yang sama.

| Model pada 640 piksel | mAP50 | mAP50–95 |
| --- | ---: | ---: |
| YOLO26m | 81,44% | 44,62% |
| RT-DETR-L | 80,48% | 41,33% |

Angka di atas berasal dari test set pada notebook penelitian. Di demo webcam, ambang confidence **0,75 untuk `helmet`** masih merupakan pengaturan uji coba untuk menyaring sebagian prediksi helm yang salah. Ambang **`nohelmet` tetap 0,23**. Angka evaluasi di tabel berasal dari protokol penelitian sebelum penyesuaian ambang per kelas di demo.

## Struktur repo

```text
.
├── app.py
├── best.pt                 # Bobot YOLO26m
├── config.json             # Konfigurasi yang dipasangkan dengan bobot
├── requirements.txt        # Dependensi Python
├── packages.txt            # Dependensi Linux untuk Streamlit Community Cloud
├── README.md
└── assets/
    └── poster-is794.png
```

## Jalankan secara lokal

1. Taruh `best.pt` dan `config.json` dari folder `YOLO26m/deploy/` di samping `app.py`. Gunakan pasangan file dari ekspor 640 piksel yang sama.
2. Buka terminal di folder repo dan jalankan perintah berikut.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Di Streamlit Community Cloud, gunakan `app.py` sebagai **Main file path**. Jika webcam berhenti di **Connecting**, cek izin kamera browser. Beberapa jaringan memerlukan relay TURN yang dapat dikonfigurasi melalui menu **Secrets** aplikasi.
