# IS794 | Deteksi Penggunaan Helm

Demo Streamlit untuk mendeteksi kelas `helmet` dan `nohelmet` pada foto pengendara. Pengguna bisa mengunggah JPG/PNG atau mengambil satu foto lewat kamera.

## Model

Aplikasi memakai YOLO26m dengan ukuran inferensi 640 piksel. Confidence default 0.23 dipilih melalui grid search pada validation set. Gunakan `best.pt` dan `config.json` dari folder `YOLO26m/deploy/` pada run yang sama. Letakkan keduanya di samping `app.py`.

## Dataset penelitian

- Ekspor Roboflow v11 dipakai untuk training, validation, dan test.
- Foto asli di Google Drive dipakai untuk EDA.
- Inferensi memakai bobot terlatih dan foto dari pengguna. Dataset penelitian dan API key Roboflow tersimpan terpisah dari aplikasi.

## Jalankan di laptop

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy

Pilih repo ini di Streamlit Community Cloud dan isi main file path dengan `app.py`. Setelah app terbuka, uji satu foto dan pastikan tampilan menunjukkan **YOLO26m · 640 px · confidence 0.23**.
