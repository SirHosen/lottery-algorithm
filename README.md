# ALGORITMA ANGKA — Analisis Keacakan & Model Probabilistik 4-Digit

Proyek Python murni (tanpa dependensi eksternal / pure Python stdlib) untuk:
1. **Menguji apakah data keluaran 4-digit benar-benar acak (uniform) atau memiliki bias/pola** secara matematis.
2. **Mendeteksi jenis anomali**: bias frekuensi digit global/posisi, pola struktural (`ABAB`, `AABB`, `AAAA`, `AS==KOP`), bigram, duplikat, autokorelasi, ketergantungan Markov, hingga pencarian rumus deterministik (`LCG mod 10000` & modular linier).
3. **Menghitung probabilitas periode berikutnya** menggunakan model **Hierarchical Bayesian Dirichlet + Structural Mixture + Recency Decay** yang sudah divalidasi lewat *walk-forward out-of-sample backtest*.
4. **Mengevaluasi angka baru secara real-time** setiap kali keluaran baru muncul (skor *surprise* dalam bit, ranking 1–10.000, hit per posisi, lalu auto-update prediksi berikutnya).

## Struktur Proyek

```
ALGORITMA ANGKA/
├── rekap angka.md          # Data historis keluaran
├── main.py                 # Entry point CLI
├── src/
│   ├── parser.py           # Pembaca & penulis aman untuk rekap angka.md
│   ├── stats_math.py       # Matematika statistik eksak (Chi-Square, Binomial, Entropy, MI)
│   ├── randomness.py       # Suite uji keacakan & deteksi pola
│   ├── model.py            # Model probabilistik 10.000 kombinasi, backtest, & evaluator
│   ├── report.py           # Formatter laporan terminal
│   └── web.py              # Server Web Dashboard lokal & JSON REST API
├── web/
│   ├── index.html          # UI Dashboard interaktif
│   ├── styles.css          # Tema gelap analytics profesional
│   └── app.js              # Visualisasi SVG, heatmap, timer jadwal HH:15, & kontrol live
└── tests/
    └── test_algoritma.py   # Automated unit & integration tests
```

## Cara Menjalankan

Jalankan dari direktori proyek:

```bash
cd "/home/hosea/Projects/001/ALGORITMA ANGKA"

# 0. Jalankan Web Analytics Dashboard UI di browser (rekomendasi!)
python3 main.py ui

# 1. Laporan lengkap (uji keacakan + backtest out-of-sample + perhitungan periode berikutnya)
python3 main.py report

# 2. Uji keacakan & pola saja
python3 main.py analyze

# 3. Backtest walk-forward (validasi apakah model benar-benar mengungguli acak)
python3 main.py backtest

# 4. Perhitungan probabilitas periode berikutnya saja
python3 main.py predict --top 20

# 5. Evaluasi angka baru TANPA mengubah rekap angka.md
python3 main.py eval 6120

# 6. Evaluasi angka baru, SIMPAN ke rekap angka.md, lalu hitung ulang periode selanjutnya
python3 main.py add 6120

# 7. Mode interaktif (tinggal ketik 4 digit setiap jam di menit :15: 00:15, 01:15, ..., 23:15)
python3 main.py interactive

# 8. Jalankan automated tests
python3 -m unittest discover -s tests -v
```

## Ringkasan Metode Perhitungan Model

Model utama (`Hier-Pos + Structural + Recency`) membangun distribusi probabilitas eksak $\sum_{v=0000}^{9999} P(v) = 1$:

1. **Peluruhan Waktu (Recency Decay $\gamma = 0.99$)**:
   Periode ke-$i$ diberi bobot $w_i = \gamma^{N - 1 - i}$ agar model tetap adaptif bila distribusi bergeser.
2. **Bias Digit Global (Level 1)**:
   $$p_{\text{global}}(d) = \frac{\sum_{i,p} w_i \mathbb{I}(d_{i,p}=d) + \alpha_0}{4W + 10\alpha_0}$$
3. **Hierarchical Shrinkage Per Posisi (Level 2)**:
   Karena uji homogenitas menunjukkan keempat posisi berbagi pola bias global yang serupa namun tetap punya kecenderungan posisi tersendiri, probabilitas posisi disusutkan (*shrunk*) ke bias global:
   $$p_{\text{pos}}(p, d) = \frac{\sum_i w_i \mathbb{I}(d_{i,p}=d) + M_{\text{pos}} \cdot p_{\text{global}}(d)}{W + M_{\text{pos}}}$$
4. **Lapisan Pola Struktural (Level 3)**:
   - Memodelkan kelebihan peluang `AS == KOP` ($d_0 = d_1$) secara ternormalisasi pada distribusi 2D depan $p_{01}(d_0, d_1)$.
   - Menambahkan komponen campuran (*mixture*) untuk kelebihan `ABAB/AAAA` ($d_0=d_2, d_1=d_3$) dan `AABB` ($d_0=d_1, d_2=d_3$) yang telah terbukti lolos kontrol Monte Carlo.
