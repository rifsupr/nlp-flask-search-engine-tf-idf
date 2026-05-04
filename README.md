# 🔎 Flask Search Engine (TF-IDF & Inverted Index)

Proyek ini adalah implementasi mesin pencarian sederhana menggunakan Python, Flask, dan teknik NLP (Natural Language Processing) yaitu **TF-IDF** serta **Inverted Index**. Mesin pencari ini memungkinkan pengguna untuk mencari dokumen berdasarkan relevansi kata kunci.

## 🚀 Fitur
- **Preprocessing Teks**: Pembersihan data (lowercase, removal of non-alphabetic characters).
- **Inverted Index**: Mempercepat proses pencarian kata kunci.
- **TF-IDF Vectorization**: Menghitung bobot kata dalam dokumen.
- **Cosine Similarity**: Mengukur tingkat kemiripan antara query dan dokumen untuk perangkian (ranking).
- **Web Interface**: Antarmuka berbasis Flask yang responsif.

## 🛠️ Instalasi

Pastikan Anda memiliki Python terinstal. Kemudian, instal library yang dibutuhkan:

```bash
pip install flask pandas scikit-learn
```

## 📂 Struktur Dataset
Project ini menggunakan dataset dalam format CSV (`datasets/dataset.csv`). Dataset harus memiliki kolom:
- `title`: Judul dokumen/berita.
- `content`: Isi konten dokumen.

Jika kolom berbeda, sistem akan mencoba mendeteksi kolom teks secara otomatis.

## 🏃 Cara Menjalankan

1. **Build Index & Jalankan Server**:
   Jalankan file `main.py`. Pada saat pertama kali dijalankan, script akan otomatis membangun index dari dataset.
   
   ```bash
   python main.py
   ```

2. **Akses Aplikasi**:
   Buka browser dan akses:
   [http://127.0.0.1:5000](http://127.0.0.1:5000)

## 💡 Troubleshooting
Jika Anda menemui error `ValueError: empty vocabulary`, pastikan:
1. Dataset tidak kosong.
2. Kolom dataset yang dibaca mengandung teks (bukan hanya angka atau simbol).
3. Fungsi `preprocess` tidak menghapus seluruh isi teks dokumen.

---
*Dibuat untuk tugas mata kuliah NLP.*
