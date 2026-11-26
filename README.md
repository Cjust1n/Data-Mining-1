# Conference Popularity and Association Pattern Mining Using DBLP Dataset

Project Data Mining: analisis popularitas konferensi dan pola asosiasi antar-konferensi dari
riwayat publikasi peneliti di DBLP (inproceedings 2015–2025), menggunakan Apriori dan FP-Growth
yang diimplementasikan sendiri.

## Struktur

```
data/raw/            dblp.xml.gz, dblp.dtd, dblp.xml.gz.md5   (unduh dari https://dblp.org/xml/)
data/interim/        inproceedings_raw.parquet, record_type_counts.json   (hasil src/extract.py)
src/extract.py       ekstraksi streaming XML DBLP -> parquet
src/preprocess.py    preprocessing + pembentukan transactional database
src/fpm.py           Apriori, FP-Growth, association rules (implementasi sendiri)
tests/               validasi Apriori/FP-Growth terhadap mlxtend
notebooks/project_dblp.ipynb   seluruh Task 1-6, bagian E dan H, beserta output dan grafik
output/figures/      grafik (PNG)
output/tables/       tabel hasil (CSV)
output/results.json  ringkasan angka yang dipakai di laporan
```

## Cara menjalankan

```bash
pip install -r requirements.txt
# unduh data (~1,1 GB)
curl -L -o data/raw/dblp.xml.gz https://dblp.org/xml/dblp.xml.gz
curl -L -o data/raw/dblp.dtd    https://dblp.org/xml/dblp.dtd
python src/extract.py                       # sekali, membuat data/interim/*.parquet
python tests/test_fpm_vs_mlxtend.py         # opsional: uji kebenaran algoritma
jupyter nbconvert --to notebook --execute --inplace notebooks/project_dblp.ipynb
```

Notebook juga bisa dijalankan langsung dari VS Code / Jupyter ("Run All"); total sekitar 2,5 menit
setelah ekstraksi. Waktu eksekusi algoritma (Task 6) bervariasi antar-run sesuai beban mesin;
semua angka lain deterministik.

Seluruh proses deterministik (tanpa sampling acak); hasil dapat direproduksi dengan dump DBLP yang sama.
