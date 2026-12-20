"""Pekan 4 - Persiapan data: pembersihan intents.json + pipeline prapemrosesan teks.
Jalankan: python preprocess.py   (membaca intents_asli.json, menulis intents_bersih.json & dataset_siap.csv)"""
import json, re, csv, collections

# ---------- 1. Pembersihan data ----------
KOREKSI = {  # perbaikan typo yang ditemukan saat pemeriksaan (Pekan 3-4)
    "I have insominia": "I have insomnia",
    "Than you very much": "Thank you very much",
}
HAPUS_DARI_TAG = {("casual", "not really")}  # duplikat lintas tag; dipertahankan pada no-approach

KATEGORI = {  # usulan pemetaan 80 tag -> 6 kategori (Pekan 3)
 "Sapaan dan percakapan umum": "greeting morning afternoon evening night goodbye thanks no-response neutral-response casual done ask jokes something-else".split(),
 "Identitas dan interaksi dengan chatbot": "about skill creation name location help repeat wrong stupid hate-you hate-me understand user-advice".split(),
 "Ekspresi emosi dan masalah pribadi": "sad stressed worthless depressed happy anxious scared not-talking friends problem default no-approach learn-more user-agree meditation user-meditation pandora-useful".split(),
 "Tidur dan kelelahan": ["sleep"],
 "Sinyal bahaya dan duka": ["suicide", "death"],
 "Informasi kesehatan mental": ["learn-mental-health", "mental-health-fact"] + [f"fact-{i}" for i in range(1, 33) if i != 4],
}
TAG2KAT = {t: k for k, ts in KATEGORI.items() for t in ts}

def bersihkan(path="data/intents_asli.json"):
    data = json.load(open(path, encoding="utf-8"))["intents"]
    log = collections.Counter(); baris = []
    for it in data:
        for p in it["patterns"]:
            asli = p
            p = p.strip()
            if p == "":
                log["pola_kosong_dihapus"] += 1; continue
            if (it["tag"], p.lower()) in HAPUS_DARI_TAG:
                log["duplikat_lintas_tag_dihapus"] += 1; continue
            if p in KOREKSI:
                p = KOREKSI[p]; log["typo_diperbaiki"] += 1
            if p != asli and p == asli.strip(): log["spasi_pinggir_dirapikan"] += 1
            baris.append({"tag": it["tag"], "kategori": TAG2KAT[it["tag"]], "pola": p})
    return data, baris, log

# ---------- 2. Prapemrosesan teks (NLP) ----------
# daftar stopword dasar; kata negasi SENGAJA tidak dibuang
STOPWORD = set("a an the is am are was were be been being i me my myself you your yours he she it its we our they them their "
               "this that these those to of in on at for with about as by from up down out over under again then once here there "
               "and or but so if because while do does did doing have has had having will would can could should may might must "
               "just very too also than s t".split())
NEGASI = {"no", "not", "nor", "never", "none", "nothing", "nobody", "neither", "cannot", "dont", "cant", "wont", "isnt", "arent",
          "wasnt", "werent", "doesnt", "didnt", "havent", "hasnt", "hadnt", "wouldnt", "couldnt", "shouldnt", "tidak", "bukan", "belum"}
STOPWORD -= NEGASI

def case_folding(t): return t.lower()
def bersih(t):
    t = t.replace("'", "").replace("\u2019", "")        # don't -> dont (negasi tetap utuh)
    return re.sub(r"[^a-z0-9\s]", " ", t)
def tokenisasi(t): return t.split()
def hapus_stopword(tokens): return [w for w in tokens if w not in STOPWORD]

def prapemrosesan(teks):
    return hapus_stopword(tokenisasi(bersih(case_folding(teks))))

if __name__ == "__main__":
    data, baris, log = bersihkan()
    for b in baris: b["pola_bersih"] = " ".join(prapemrosesan(b["pola"]))
    json.dump({"intents": [{**{k: v for k, v in it.items() if k != "patterns"},
              "patterns": [b["pola"] for b in baris if b["tag"] == it["tag"]]} for it in data]},
              open("data/intents_bersih.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open("data/dataset_siap.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["tag", "kategori", "pola", "pola_bersih"]); w.writeheader(); w.writerows(baris)
    print("Ringkasan pembersihan:", dict(log))
    print("Pola setelah dibersihkan:", len(baris), "| tag berpola:", len({b['tag'] for b in baris}))
