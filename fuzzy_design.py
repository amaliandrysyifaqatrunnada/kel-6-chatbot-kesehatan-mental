"""Rancangan Fuzzy Logic Mamdani (urgensi 0-10 -> prioritas respons 0-10). Implementasi numpy murni."""
import numpy as np
X = np.linspace(0, 10, 1001)
def trap(x, a, b, c, d):
    return np.clip(np.minimum((x - a) / (b - a + 1e-12) if b > a else np.ones_like(x),
                              (d - x) / (d - c + 1e-12) if d > c else np.ones_like(x)), 0, 1)
def tri(x, a, b, c): return np.clip(np.minimum((x - a) / (b - a), (c - x) / (c - b)), 0, 1)
HIMPUNAN = {"rendah": lambda x: trap(x, 0, 0, 2, 4), "sedang": lambda x: tri(x, 2, 5, 8), "tinggi": lambda x: trap(x, 6, 8, 10, 10)}
ATURAN = [("rendah", "rendah"), ("sedang", "sedang"), ("tinggi", "tinggi")]   # IF urgensi A THEN prioritas B

def prioritas(urgensi):
    agregat = np.zeros_like(X)
    for a, b in ATURAN:
        kekuatan = float(HIMPUNAN[a](np.array([urgensi]))[0])              # fuzzifikasi
        agregat = np.maximum(agregat, np.minimum(kekuatan, HIMPUNAN[b](X)))  # implikasi min, agregasi max
    return float((X * agregat).sum() / agregat.sum()) if agregat.sum() > 0 else 0.0  # centroid

def label(nilai):
    d = {k: float(f(np.array([nilai]))[0]) for k, f in HIMPUNAN.items()}
    return max(d, key=d.get)

if __name__ == "__main__":
    for u in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
        p = prioritas(u); print(u, round(p, 2), label(p))
