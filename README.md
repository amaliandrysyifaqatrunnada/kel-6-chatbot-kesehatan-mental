# Pekan 4 - Persiapan data dan rancangan metode (Kelompok 6)
- `python preprocess.py` : membersihkan data/intents_asli.json, menulis data/intents_bersih.json dan data/dataset_siap.csv, serta mencetak ringkasan pembersihan.
- `python stats.py`      : statistik data, ukuran matriks TF-IDF, dan uji kelayakan pembagian data.
- `python fuzzy_design.py`: hitung prioritas respons (fuzzy Mamdani, centroid) untuk urgensi 0-10.
Dependensi: numpy, scikit-learn (stats.py). Sumber data: intents.json (Kaggle: mental-health-conversational-data).
