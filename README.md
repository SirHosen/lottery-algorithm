# ALGORITMA ANGKA v2.0 — Audit Keacakan Edisi 2.0 & Adaptive BMA (4-Digit)

Proyek Python murni (**zero external dependency**, pure Python stdlib) yang dibangun untuk mengikuti standar metodologis *Analisis Matematis Hasil Undian Numerik Edisi 2.0*:

1. **Audit Data & Reproduksibilitas (Lampiran B & E)**: validasi string 4 digit (nol awal terjaga), deteksi celah/duplikasi periode, baris rusak, dan hash **SHA-256** dataset.
2. **Suite Uji Keacakan Edisi 2.0**:
   - Tabel koreksi pengujian berganda **Bonferroni**, **Holm (1979)**, dan **Benjamini–Hochberg / FDR (1995)**.
   - **Wilson 95% CI** & interval kredibel **Bayesian Beta** per digit.
   - **Cohen's w**, daya uji Chi-Square non-sentral, dan **MDE** (efek minimum terdeteksi pada daya 80%).
   - **Faktor Bayes Dirichlet–Multinomial (`BF01` / `BF10`)** beserta uji sensitivitas prior ($\alpha_0 \in \{0.5, 1, 5, 10, 50\}$).
   - Distribusi eksak **jumlah digit** (6 kelas vs konvolusi eksak), **pola multiset** (Tabel 3.3), **ganjil–genap**, **besar–kecil**.
   - **Wald–Wolfowitz Runs test**, **Ljung–Box Q** (indikator biner nominal-invarian), **transisi 10×10 lag-1 Monte Carlo**, dan **Mutual Information terkoreksi bias Miller–Madow (bit)**.
   - Cek **modulo bias 8-bit**, peluang eksak **Paradoks Ulang Tahun**, analisis **Shift Jam (`HH:15`)**, serta **Detektor Regime Shift** per blok 20 periode.
3. **Model Adaptive BMA (Fixed-Share Bayesian Model Averaging)**:
   - Menggabungkan 5 *expert* secara dinamis (`Uniform Random`, `Pooled+Struct(1.00)`, `Hier(100)+Struct(0.99)`, `Hier(100)+Struct(0.93)`, `Pooled(0.90)`) berdasarkan log-loss historis murni.
   - Saat terjadi *regime shift* (seperti `GWIN - 404` s/d `414`), bobot `Uniform` dan *fast-decay* otomatis naik untuk mencegah *overfitting*.
4. **Evaluasi Proper Scoring, Benchmark Strategi & Pre-Draw Ledger**:
   - Walk-forward *out-of-sample* dengan **Log-Loss (bits) ± 95% CI**, **Brier score multi-kelas** (baseline `0.90`), **kalibrasi (reliability)**, sensitivitas $\alpha_{\text{mix}}$, dan benchmark strategi komunitas (**Overdue / Cold / Hot** vs **BMA**).
   - **Kalkulator Nilai Harapan (EV)** & titik impas hipotetis (Tabel 10.2).
   - **Pre-Draw Prediction Ledger** (`prediction_ledger.jsonl`) untuk mengunci prediksi ber-cap waktu & SHA-256 *sebelum* angka keluar lalu diselesaikan otomatis saat result dicatat.

## Struktur Proyek

```
ALGORITMA ANGKA-lottery/
├── Analisis_Matematis_Undian_Numerik_Edisi_2.0.pdf  # Referensi penelitian
├── Analisis_Matematis_Undian_Numerik_Edisi_2.0.txt  # Ekstraksi teks untuk audit kepatuhan
├── rekap angka.md               # Sumber pertama, tetap utuh setelah merge
├── rekap angka 2.md             # Sumber lanjutan, tetap utuh setelah merge
├── rekap angka aktif.md         # Dataset aktif gabungan, dibuat oleh merge-data
├── prediction_ledger.jsonl      # Ledger append-only prediksi pre-draw (dibuat saat --lock)
├── main.py                      # Entry point CLI v2.0
├── src/
│   ├── parser.py                # Parser aman, sanitasi TSV, SHA-256, & audit kualitas data
│   ├── stats_math.py            # Matematika eksak (Chi2, Wilson, BH/Holm, Power, BF01, Runs, LB, MI, EV)
│   ├── randomness.py            # Suite audit Edisi 2.0 & deteksi pola / LCG / modulo bias
│   ├── model.py                 # Hierarchical Bayes + Structural + Adaptive BMA + Full Backtest Suite
│   ├── integrated.py            # Pipeline 2D/3D/4D, prior Dirichlet, CSV, audit plan & penilaian
│   ├── data_merge.py            # Audit+merge atomik native dengan snapshot SHA-256 sumber
│   ├── ledger.py                # Append-only hash-chain; snapshot PMF+dataset per model
│   ├── report.py                # Formatter laporan terminal v2.0
│   └── web.py                   # Server Web Dashboard lokal & JSON REST API
├── web/
│   ├── index.html               # Dashboard 6-tab interaktif
│   ├── styles.css               # Tema gelap quantitative analytics
│   └── app.js                   # Visualisasi SVG, CI bars, BMA trajectory, ledger, & timer HH:15
└── tests/
    ├── test_algoritma.py        # Baseline unit, math-exactness, & API integration
    ├── test_pdf_compliance.py   # Oracle dan regression test dari contoh numerik penelitian
    ├── test_dataset_merge.py    # Merge sumber utuh, periode konflik/celah, dataset aktif
    └── test_integrated_research.py # Kontrak pipeline/CLI 2D/3D/4D, CSV, praregistrasi
```

## Merge Data Native GWIN

Kedua file sumber dapat diaudit dan digabung menjadi `rekap angka aktif.md` tanpa menulis ulang sumbernya:

```bash
python3 main.py merge-data "rekap angka.md" "rekap angka 2.md"
```

`src/data_merge.py` menolak baris rusak, konflik periode, periode hilang, serta output yang sama dengan sumber. Hasil sementara diverifikasi sebelum diaktifkan secara atomik; SHA-256 masing-masing sumber dibandingkan sebelum dan sesudah proses. Nomor urut dibuat ulang di file aktif, sedangkan hasil dan metadata periode tidak diubah. `DEFAULT_DATA_PATH` menunjuk ke `rekap angka aktif.md`, sehingga `predict`, `add`, `audit`, dan `ui` berikutnya memakai dataset hasil merge secara default.

Untuk mengulang dengan file output lain, tambahkan `--output nama-baru.md`. Untuk memakai file lain sementara waktu, berikan `--data path-ke-file.md` sebelum nama perintah. Ledger tetap menyimpan snapshot dataset/PMF masing-masing; ia tidak dinilai ulang dari model yang berubah setelah penggabungan.

## Pipeline Penelitian Terpadu 2D/3D/4D

Selain jalur GWIN 4D yang sudah ada, `src/integrated.py` menyediakan pipeline yang sama untuk dataset berformat CSV Lampiran B. Kolom yang diterima:

```text
draw_id, draw_datetime, source, format, result_string,
rules_version, mechanism, collected_at, notes
```

- `format` berisi `2D`, `3D`, atau `4D`; `result_string` selalu dibaca sebagai teks agar nol awal tidak hilang.
- Waktu harus ISO-8601 dengan zona. Duplikat `draw_id`, campuran format/mekanisme, dan campuran `rules_version` dalam satu prediksi ditolak. Kelompok aturan dapat dipisahkan melalui `group_by_rules_version`.
- Satu posterior Dirichlet per posisi membentuk distribusi gabungan; 2D/3D turunan adalah **suffix marginal eksak** dari distribusi yang sama.
- `AuditPlan` menyimpan hipotesis, arah dua sisi, alpha/FDR, seed, banyak simulasi, dan hash pra-registrasi. Penulisan plan memakai mode eksklusif (`x`) agar tidak tertimpa.
- Pipeline mencakup sparse-cell Monte Carlo (+1 correction dan standard error), koreksi Bonferroni/Holm/BH, power, walk-forward, CI, serta manifest dataset/kode.

Contoh:

```bash
python3 main.py predict --research-data data/undian.csv --top 10 --exploration-size 400 --json-out hasil.json
```

`--lock` hanya untuk ledger GWIN/native 4D. CSV non-GWIN tidak dipaksakan ke periode GWIN. Mengunci dua prediksi berbeda model pada periode yang sama diperbolehkan karena masing-masing menyimpan PMF sendiri; mengunci ulang prediksi yang identik ditolak. Resolution adalah event baru, bukan rewrite lock, dan dapat diverifikasi melalui `src.ledger.verify_ledger_chain`.

Dua fitur tambahan yang tersedia dari modul terpadu adalah `rejection_sample_digits` untuk modulo bias dan `monte_carlo_replications(p, epsilon)` untuk menargetkan presisi simulasi, bukan menebak jumlah replikasi universal.

## Cara Menjalankan

```bash
cd "/home/hosea/Projects/001/ALGORITMA ANGKA-lottery"

# 0. Jalankan Web Analytics Dashboard v2.0 di browser (rekomendasi)
python3 main.py ui

# 1. Laporan audit lengkap Edisi 2.0 (data quality + multiple testing + daya + BF01 + backtest)
python3 main.py audit

# 2. Prediksi next periode dengan Adaptive BMA (+ --lock untuk simpan ke ledger pre-draw)
python3 main.py predict --mode bma --lock

# 3. Prediksi mode manual tunable (mis. fokus tren terbaru decay 0.90)
python3 main.py predict --mode manual --decay 0.90 --m-pos 100

# 4. Backtest out-of-sample, benchmark Overdue/Hot/Cold, kalibrasi & EV
python3 main.py backtest

# 5. Evaluasi angka baru tanpa mengubah rekap
python3 main.py eval 6120

# 6. Evaluasi angka baru, simpan ke rekap, auto-resolve ledger, lalu hitung next periode
python3 main.py add 6120

# 7. Lihat riwayat & performa live di Pre-Draw Prediction Ledger
python3 main.py ledger

# 8. Mode interaktif (tutup :00, undi :15, tayang ±:20–:35)
python3 main.py interactive

# 9. Jalankan seluruh automated tests
python3 -m unittest discover -s tests -v
```

> **Catatan Metodologis (Edisi 2.0)**: Sistem ini adalah instrumen **audit statistik dan pembelajaran probabilistik**, bukan panduan taruhan dan bukan jaminan hasil. Meskipun data historis GWIN menunjukkan penyimpangan kuat dari distribusi seragam pada periode awal, tidak ditemukan rumus deterministik maupun ketergantungan Markov lag-1, dan pada skenario pembayaran di bawah *odds* adil nilai harapan tetap negatif tanpa keunggulan *out-of-sample* yang melampaui titik impas $p^* = 1/(1+b)$.
