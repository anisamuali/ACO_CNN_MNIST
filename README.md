# ACO_CNN_MNIST

Implementasi ACO untuk optimasi 8 hyperparameter CNN (H1-H8) pada MNIST (JPG, Kaggle), sesuai proposal Kelompok 7.

## Fungsi tiap file
| File | Fungsi |
|---|---|
| main.py | Alur lengkap: 3 seed x ACO (20 semut x 5 iterasi) -> latih model terbaik 50 epoch -> CSV, grafik, verifikasi |
| config.py | Semua parameter (Tabel 3.3), ruang pencarian H1-H8, path |
| data_loader.py | Baca JPG -> 28x28x3, /255, stratified split 80:20 (SPLIT_SEED tetap), cetak jumlah & distribusi kelas |
| cnn_model.py | Arsitektur dasar Tabel 3.2, kompilasi (optimizer H7 LR bawaan, loss H8), format label sparse/one-hot, metrik akurasi eksplisit |
| aco_optimizer.py | Matriks feromon 8x8, probabilitas (2.4a), roulette wheel, best global, evaporasi lalu deposit semut terbaik |
| evaluator.py | Evaluasi kandidat 5 epoch (try/except, fitness 0 jika gagal), pelatihan akhir 50 epoch tanpa early stopping |
| visualization.py | 6 grafik PNG dari CSV |

## Instalasi
    python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
    pip install -r requirements.txt

## Dataset
Unduh "MNIST as .jpg" (Kaggle, scolianni) dan letakkan **trainingSet** (testSet tidak dipakai):
    link : https://www.kaggle.com/datasets/scolianni/mnistasjpg
    dataset/trainingSet/trainingSet/0 ... 9/*.jpg     (struktur asli Kaggle)
    atau dataset/trainingSet/0 ... 9/*.jpg

## Menjalankan
    python main.py --smoke    # uji cepat (3 semut, 2 iterasi, 1 epoch; folder *_smoke; BUKAN hasil penelitian)
    python main.py            # eksperimen penuh
    python main.py --verify   # cek jumlah baris hasil yang sudah ada

Hasil lama di results/ otomatis dipindah ke results/backup_<waktu>/ sebelum run baru.
CSV ditulis per kandidat/iterasi/seed, jadi hasil tidak hilang bila program terhenti.

## Verifikasi 300 evaluasi + 3 pelatihan akhir
1. Log: penghitung "evaluasi n/300" dan "pelatihan akhir" tiap seed.
2. aco_candidates.csv = 300 baris (100 per seed, 20 per seed-iterasi).
3. aco_iterations.csv = 15 baris; valid + gagal = 20 di setiap baris.
4. final_training_history.csv = 150 baris (3 seed x epoch 1..50).
5. models/ berisi 3 file best_model_seed*.keras.
6. `python main.py --verify` memeriksa semuanya (OK/GAGAL).
Tidak ada caching, jadi konfigurasi yang muncul ulang tetap dilatih ulang.

## Catatan
- Seed 42, 123, 2024 adalah pilihan implementasi (proposal tidak menetapkan nilainya); ubah di config.py bila perlu.
- Simpangan baku memakai n-1 (STD_DDOF di config.py).
- best_validation_accuracy di best_configurations.csv = fitness 5 epoch; akurasi epoch ke-50 ada di experiment_summary.csv.
- Kandidat dianggap gagal hanya karena error atau akurasi tidak finit (sesuai proposal). Loss NaN dengan akurasi finit tetap valid dan loss-nya dicatat apa adanya.
- Hasil pada GPU tidak sepenuhnya deterministik walau seed sama.
- Estimasi waktu: batch 16 pada 33.600 data = ~2.100 langkah/epoch, jadi satu kandidat bisa lama; total 303 pelatihan bisa berjam-jam di CPU.

## Perbandingan 10 vs 20 semut
Hanya jumlah semut yang berbeda; parameter lain, seed (42, 123, 2024), pembagian data, dan epoch sama.

    # 1) Pindahkan hasil 20 semut yang sudah ada (sekali saja)
    git mv results results_ants20
    git mv plots plots_ants20
    git mv models models_ants20          # (jika folder models berisi file yang dilacak git)

    # 2) Jalankan 10 semut (150 kandidat + 3 pelatihan akhir = 153 proses)
    python main.py --ants 10
    python main.py --ants 10 --resume    # bila terhenti
    python main.py --ants 10 --verify

    # 3) Bandingkan
    python compare.py                    # keluaran di comparison/

Hasil tiap kondisi ada di results_ants<N>/, models_ants<N>/, plots_ants<N>/.
Perbandingan: akurasi validasi epoch terakhir, fitness terbaik pencarian, konvergensi per iterasi, waktu, kandidat valid/gagal,
dan selisih berpasangan per seed (seed yang sama). Waktu pencarian di compare.py dihitung seragam
(jumlah waktu evaluasi kandidat) untuk semua kondisi.

Keterbatasan yang perlu ditulis: anggaran evaluasi berbeda (50 vs 100 kandidat per seed), hanya 3 seed (deskriptif, bukan uji signifikansi),
dan pada iterasi 1 kedua kondisi memakai pilihan semut yang sama untuk semut ke-1..10 karena seed sama.
