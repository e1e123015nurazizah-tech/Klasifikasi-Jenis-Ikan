# Identifikasi Ikan Pelagis: ViT-B/16 vs ResNet50

Dashboard Streamlit untuk mengidentifikasi tiga jenis ikan pelagis (ruma-ruma, layang, cakalang)
dan membandingkan dua model: Vision Transformer (ViT-B/16) dan ResNet50.

## Struktur

| Folder / file | Isi |
|---|---|
| `app.py` | Aplikasi dashboard |
| `notebook/` | Notebook training dan evaluasi |
| `model/` | `model_config.json` (bobot `.pth` diunduh dari GitHub Releases) |
| `hasil/` | Hasil prediksi test, riwayat training, konfigurasi |
| `aset/ikan/` | Foto contoh tiap jenis |
| `.streamlit/config.toml` | Tema tampilan |

## Menjalankan di komputer

```
pip install -r requirements.txt
python -m streamlit run app.py
```

Letakkan `ViT_B16_best.pth` dan `ResNet50_best.pth` di folder `model/`.
