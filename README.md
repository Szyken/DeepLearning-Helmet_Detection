# IS794 | Deteksi Penggunaan Helm

Demo Streamlit untuk mendeteksi kelas `helmet` dan `nohelmet`. Pilih **Webcam live**, klik **Start**, dan izinkan kamera untuk melihat deteksi terus-menerus. Pilih **Unggah foto** untuk menguji JPG atau PNG.

## Model

Aplikasi memakai YOLO26m dengan ukuran inferensi 640 piksel. Confidence default 0.23 dipilih melalui grid search pada validation set. Gunakan `best.pt` dan `config.json` dari folder `YOLO26m/deploy/` pada run yang sama. Letakkan keduanya di samping `app.py`.

## Dataset penelitian

- Ekspor Roboflow v11 dipakai untuk training, validation, dan test.
- Foto asli di Google Drive dipakai untuk EDA.
- Inferensi memakai bobot terlatih dan gambar dari foto atau webcam. Dataset penelitian dan API key Roboflow tersimpan terpisah dari aplikasi.

## Jalankan di laptop

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy

Pilih repo ini di Streamlit Community Cloud dan isi main file path dengan `app.py`. Uji webcam dan unggah foto. Pastikan tampilan menunjukkan **YOLO26m · 640 px · confidence 0.23**.

Jika koneksi video berhenti di **Connecting**, cek izin kamera. Sebagian jaringan memerlukan relay TURN. Bila punya kredensial TURN sementara, tambahkan ke menu **Secrets** aplikasi Streamlit:

```toml
[webrtc_turn]
urls = ["turn:host.example.com:3478"]
username = "username-sementara"
credential = "credential-sementara"
```

Gunakan nilai dari penyedia TURN. Simpan konfigurasi TURN di Secrets dan jangan commit ke GitHub.
