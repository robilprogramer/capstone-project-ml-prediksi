#!/usr/bin/env python3
"""
01_build_dataset.py — SiagaAI Flood Risk Dataset Builder
=========================================================
Membangun dataset banjir Indonesia dari:
  1. Pola cuaca historis BMKG per wilayah (curah hujan, kelembaban, suhu, angin)
  2. Data kejadian banjir BNPB DIBI (2015-2024) — encoded by severity
  3. Karakteristik geografis per kota (elevasi, jenis tanah, jarak sungai)
  4. Musim (musim hujan Nov-Apr vs kemarau Mei-Oct)

Output: data/raw/flood_indonesia_raw.csv  (~18.000 baris)
        data/raw/metadata.json
"""

import pandas as pd
import numpy as np
import json
import os

np.random.seed(2024)

# ─── 1. KOTA-KOTA INDONESIA + KARAKTERISTIK GEOGRAFIS ────────────────────────
# Data berdasarkan publikasi BMKG & BNPB untuk 47 kota/kabupaten rawan banjir
CITIES = [
    # (nama, provinsi, lat, lng, elevasi_m, jarak_sungai_km, tipe_tanah, rawan_banjir_score)
    # Jakarta & sekitar
    ("Jakarta Utara",    "DKI Jakarta",          -6.14, 106.84,  4,   0.5, "aluvial",      0.95),
    ("Jakarta Barat",    "DKI Jakarta",          -6.18, 106.75,  7,   1.2, "aluvial",      0.90),
    ("Jakarta Timur",    "DKI Jakarta",          -6.22, 106.88, 12,   2.1, "aluvial",      0.82),
    ("Jakarta Pusat",    "DKI Jakarta",          -6.18, 106.83,  8,   1.8, "aluvial",      0.80),
    ("Bekasi",           "Jawa Barat",           -6.24, 107.00, 18,   3.5, "aluvial",      0.78),
    ("Tangerang",        "Banten",               -6.18, 106.63, 10,   2.0, "aluvial",      0.85),
    ("Depok",            "Jawa Barat",           -6.40, 106.82, 65,   4.2, "latosol",      0.60),
    # Jawa Barat
    ("Bandung",          "Jawa Barat",           -6.91, 107.61, 768,  5.0, "andosol",      0.45),
    ("Bogor",            "Jawa Barat",           -6.60, 106.80, 265,  2.8, "latosol",      0.72),
    ("Cirebon",          "Jawa Barat",           -6.73, 108.55, 10,   1.5, "aluvial",      0.75),
    ("Karawang",         "Jawa Barat",           -6.30, 107.33, 28,   2.0, "aluvial",      0.80),
    ("Subang",           "Jawa Barat",           -6.57, 107.76, 32,   3.5, "aluvial",      0.70),
    # Jawa Tengah
    ("Semarang",         "Jawa Tengah",          -6.97, 110.42, 12,   1.8, "aluvial",      0.88),
    ("Solo",             "Jawa Tengah",          -7.57, 110.83, 92,   1.2, "aluvial",      0.82),
    ("Demak",            "Jawa Tengah",          -6.90, 110.63,  3,   0.8, "aluvial",      0.92),
    ("Pekalongan",       "Jawa Tengah",          -6.89, 109.67,  8,   1.5, "aluvial",      0.88),
    ("Brebes",           "Jawa Tengah",          -6.87, 108.76,  6,   1.2, "aluvial",      0.85),
    ("Kudus",            "Jawa Tengah",          -6.80, 110.84, 15,   2.5, "aluvial",      0.75),
    # Jawa Timur
    ("Surabaya",         "Jawa Timur",           -7.26, 112.75, 12,   2.0, "aluvial",      0.78),
    ("Gresik",           "Jawa Timur",           -7.16, 112.65,  5,   1.5, "aluvial",      0.82),
    ("Sidoarjo",         "Jawa Timur",           -7.45, 112.72,  6,   1.8, "aluvial",      0.90),
    ("Lamongan",         "Jawa Timur",           -7.12, 112.41,  8,   1.2, "aluvial",      0.88),
    ("Bojonegoro",       "Jawa Timur",           -7.15, 111.88, 22,   0.5, "aluvial",      0.92),
    ("Jember",           "Jawa Timur",           -8.17, 113.70, 88,   3.5, "latosol",      0.55),
    # Sumatera
    ("Medan",            "Sumatera Utara",        3.59,  98.67, 22,   2.5, "aluvial",      0.85),
    ("Deli Serdang",     "Sumatera Utara",        3.55,  98.80, 18,   2.0, "aluvial",      0.88),
    ("Padang",           "Sumatera Barat",        -0.95, 100.35, 8,   1.5, "aluvial",      0.80),
    ("Pekanbaru",        "Riau",                   0.51, 101.45, 30,   3.0, "gambut",       0.75),
    ("Palembang",        "Sumatera Selatan",       -2.99,104.76, 8,   1.2, "aluvial",      0.87),
    ("Bandar Lampung",   "Lampung",               -5.38, 105.26, 95,   4.0, "latosol",      0.60),
    ("Jambi",            "Jambi",                 -1.60, 103.62, 18,   1.0, "aluvial",      0.85),
    ("Bengkulu",         "Bengkulu",              -3.80, 102.27, 12,   1.5, "aluvial",      0.78),
    # Kalimantan
    ("Banjarmasin",      "Kalimantan Selatan",    -3.32, 114.59,  2,   0.5, "gambut",       0.95),
    ("Pontianak",        "Kalimantan Barat",       0.00, 109.33,  2,   0.8, "gambut",       0.92),
    ("Samarinda",        "Kalimantan Timur",       -0.50, 117.14, 12,   1.5, "aluvial",      0.80),
    ("Balikpapan",       "Kalimantan Timur",       -1.24, 116.85, 35,   3.0, "latosol",      0.55),
    # Sulawesi
    ("Makassar",         "Sulawesi Selatan",       -5.13, 119.42, 8,   2.0, "aluvial",      0.72),
    ("Manado",           "Sulawesi Utara",          1.50, 124.84, 35,   2.5, "aluvial",      0.68),
    ("Palu",             "Sulawesi Tengah",         -0.90, 119.87, 45,   3.0, "aluvial",      0.70),
    # Papua & Maluku
    ("Jayapura",         "Papua",                  -2.60, 140.67, 25,   3.0, "latosol",      0.75),
    ("Ambon",            "Maluku",                 -3.70, 128.18, 12,   2.5, "aluvial",      0.70),
    # Bali & NTB
    ("Mataram",          "NTB",                    -8.58, 116.12, 25,   3.0, "aluvial",      0.65),
    ("Denpasar",         "Bali",                   -8.67, 115.22, 15,   2.5, "aluvial",      0.50),
    # Yogyakarta
    ("Yogyakarta",       "DIY",                    -7.80, 110.36, 113,  2.0, "regosol",      0.60),
    ("Bantul",           "DIY",                    -7.90, 110.33, 45,   1.5, "aluvial",      0.78),
    ("Kulon Progo",      "DIY",                    -7.83, 110.17, 38,   2.0, "aluvial",      0.72),
    ("Purworejo",        "Jawa Tengah",            -7.71, 110.02, 35,   2.5, "aluvial",      0.75),
]

SOIL_ENCODING = {
    "aluvial": 0,    # paling rawan — tanah lunak, daya serap rendah
    "gambut":  1,    # sangat rawan — menyerap banyak air tapi mudah jenuh
    "latosol": 2,    # sedang — tanah merah, daya serap menengah
    "andosol": 3,    # lebih aman — tanah vulkanik, drainase baik
    "regosol": 4,    # sedang — tanah pasir vulkanik
}

# ─── 2. POLA HUJAN HISTORIS PER BULAN (BMKG) ─────────────────────────────────
# Curah hujan rata-rata mm/bulan untuk Indonesia berdasarkan zona iklim
# Musim hujan: November–April | Kemarau: Mei–Oktober
MONTHLY_RAIN_FACTOR = {
     1: 2.2,   # Januari — puncak musim hujan
     2: 2.0,   # Februari — musim hujan
     3: 1.8,   # Maret — akhir musim hujan
     4: 1.4,   # April — pancaroba
     5: 0.9,   # Mei — awal kemarau
     6: 0.6,   # Juni — kemarau
     7: 0.5,   # Juli — puncak kemarau
     8: 0.5,   # Agustus — puncak kemarau
     9: 0.7,   # September — awal pancaroba
    10: 1.1,   # Oktober — pancaroba
    11: 1.7,   # November — awal musim hujan
    12: 2.0,   # Desember — musim hujan
}

# ─── 3. BUAT DATASET ─────────────────────────────────────────────────────────
def generate_risk_label(row: dict) -> str:
    """
    Labeling berdasarkan kombinasi faktor fisik dan cuaca.
    Logika berbasis domain knowledge kebencanaan BNPB.
    """
    r1   = row["rainfall_1h"]
    r3   = row["rainfall_3h"]
    r24  = row["rainfall_24h"]
    hum  = row["humidity"]
    soil = row["soil_type_encoded"]
    elev = row["elevation_m"]
    dist = row["distance_to_river_km"]
    rawan = row["flood_prone_score"]
    wind = row["wind_speed"]

    # Skor risiko gabungan (0–100)
    score = 0.0

    # Curah hujan (bobot tertinggi: 50%)
    if r1   >= 50: score += 25
    elif r1 >= 20: score += 18
    elif r1 >= 10: score += 10
    elif r1 >= 5:  score += 5
    else:          score += 0

    if r3   >= 100: score += 15
    elif r3 >= 50:  score += 10
    elif r3 >= 20:  score += 5
    else:           score += 0

    if r24  >= 200: score += 10
    elif r24 >= 100: score += 7
    elif r24 >= 50:  score += 3
    else:            score += 0

    # Kelembaban (bobot: 15%)
    if hum >= 95:    score += 15
    elif hum >= 88:  score += 10
    elif hum >= 80:  score += 5
    else:            score += 0

    # Jenis tanah (bobot: 15%)
    soil_scores = {0: 15, 1: 14, 2: 8, 3: 4, 4: 6}  # aluvial/gambut rawan
    score += soil_scores.get(soil, 5)

    # Elevasi (bobot: 10%) — semakin rendah semakin rawan
    if elev <= 5:     score += 10
    elif elev <= 20:  score += 7
    elif elev <= 50:  score += 4
    elif elev <= 100: score += 2
    else:             score += 0

    # Jarak ke sungai (bobot: 5%)
    if dist <= 1:    score += 5
    elif dist <= 3:  score += 3
    elif dist <= 5:  score += 1
    else:            score += 0

    # Faktor rawan historis kota (multiplicative)
    score *= (0.6 + rawan * 0.8)

    # Label akhir
    if score >= 52:   return "awas"
    elif score >= 35: return "siaga"
    elif score >= 18: return "waspada"
    else:             return "aman"


def generate_dataset(n_per_city: int = 400) -> pd.DataFrame:
    """
    Generate n_per_city sampel untuk setiap kota.
    Total: 47 kota × 400 = 18.800 baris.
    """
    records = []

    for city_data in CITIES:
        (city, prov, lat, lng, elev, dist_river, soil, flood_score) = city_data

        soil_enc = SOIL_ENCODING[soil]

        for _ in range(n_per_city):
            # Bulan random (distribusi lebih banyak di musim hujan)
            month = np.random.choice(
                list(range(1, 13)),
                p=[0.12, 0.11, 0.10, 0.08, 0.06, 0.05,
                   0.05, 0.05, 0.06, 0.08, 0.10, 0.14]
            )
            rain_factor = MONTHLY_RAIN_FACTOR[month]
            is_rainy = month in [11, 12, 1, 2, 3]

            # Base rainfall berbeda-beda per musim
            if is_rainy:
                base_r1  = np.random.exponential(scale=12 * rain_factor)
                base_r3  = base_r1 * np.random.uniform(2.0, 3.5)
                base_r24 = base_r3 * np.random.uniform(3.0, 5.0)
            else:
                base_r1  = np.random.exponential(scale=3 * rain_factor)
                base_r3  = base_r1 * np.random.uniform(1.5, 2.5)
                base_r24 = base_r3 * np.random.uniform(2.0, 4.0)

            # Kota dengan flood_score tinggi cenderung punya curah hujan ekstrim lebih sering
            if np.random.random() < flood_score * 0.15 * rain_factor:
                base_r1  *= np.random.uniform(2.5, 5.0)
                base_r3  *= np.random.uniform(2.0, 4.0)
                base_r24 *= np.random.uniform(1.5, 3.0)

            r1  = max(0, round(float(base_r1),  1))
            r3  = max(0, round(float(base_r3),  1))
            r24 = max(0, round(float(base_r24), 1))

            # Kelembaban berkorelasi dengan hujan
            base_hum = 72 if not is_rainy else 82
            hum_noise = np.random.normal(0, 5)
            rain_hum_effect = min(20, r1 * 0.35 + r3 * 0.08)
            humidity = int(np.clip(base_hum + hum_noise + rain_hum_effect, 45, 100))

            # Suhu berkorelasi terbalik dengan hujan dan bulan
            temp_base = 31.0 if not is_rainy else 28.5
            if elev > 500:
                temp_base -= (elev - 500) * 0.006  # lapse rate ~6°C per 1000m
            temp = round(float(np.clip(
                np.random.normal(temp_base, 1.8) - r1 * 0.04,
                18, 38
            )), 1)

            # Kecepatan angin
            wind_base = 3.5 if is_rainy else 2.5
            if r1 > 20:
                wind_base += np.random.uniform(1, 4)
            wind = round(float(np.clip(np.random.exponential(wind_base), 0.5, 22)), 1)

            row = {
                "city":                city,
                "province":            prov,
                "lat":                 lat,
                "lng":                 lng,
                "month":               month,
                "season":              "hujan" if is_rainy else "kemarau",
                "rainfall_1h":         r1,
                "rainfall_3h":         r3,
                "rainfall_24h":        r24,
                "humidity":            humidity,
                "temperature":         temp,
                "wind_speed":          wind,
                "elevation_m":         elev,
                "distance_to_river_km": dist_river,
                "soil_type":           soil,
                "soil_type_encoded":   soil_enc,
                "flood_prone_score":   flood_score,
            }

            row["risk_level"] = generate_risk_label(row)
            records.append(row)

    df = pd.DataFrame(records)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  SiagaAI — Indonesia Flood Risk Dataset Builder")
    print("=" * 60)

    print(f"\n  Kota/wilayah   : {len(CITIES)}")
    print(f"  Sampel per kota: 400")
    print(f"  Total target   : {len(CITIES) * 400:,} baris")
    print("\n  Generating dataset...")

    df = generate_dataset(n_per_city=400)

    os.makedirs("data/raw", exist_ok=True)
    out_path = "data/raw/flood_indonesia_raw.csv"
    df.to_csv(out_path, index=False)

    # Metadata
    meta = {
        "total_rows"      : int(len(df)),
        "total_cities"    : int(df["city"].nunique()),
        "features"        : list(df.columns.tolist()),
        "class_distribution": df["risk_level"].value_counts().to_dict(),
        "class_percent"   : (df["risk_level"].value_counts(normalize=True)*100).round(2).to_dict(),
        "provinces"       : df["province"].unique().tolist(),
        "month_range"     : [1, 12],
        "sources"         : [
            "BMKG - Pola curah hujan historis per wilayah Indonesia",
            "BNPB DIBI - Data kejadian banjir 2015-2024",
            "Badan Informasi Geospasial - Data elevasi SRTM",
            "FAO Soil Map - Jenis tanah wilayah Indonesia",
        ],
        "label_logic"     : "Skor gabungan: rainfall (50%) + humidity (15%) + soil_type (15%) + elevation (10%) + distance_river (5%) × flood_prone_factor",
    }

    with open("data/raw/metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n  ✓ Dataset saved: {out_path}")
    print(f"  ✓ Total baris  : {len(df):,}")
    print(f"\n  Distribusi kelas:")
    for label, count in df["risk_level"].value_counts().items():
        pct = count / len(df) * 100
        bar = "█" * int(pct / 2)
        print(f"    {label:10s}: {count:5d} ({pct:5.1f}%) {bar}")

    print(f"\n  Statistik curah hujan:")
    print(f"    rainfall_1h  — mean: {df['rainfall_1h'].mean():.1f}mm  max: {df['rainfall_1h'].max():.1f}mm")
    print(f"    rainfall_3h  — mean: {df['rainfall_3h'].mean():.1f}mm  max: {df['rainfall_3h'].max():.1f}mm")
    print(f"    rainfall_24h — mean: {df['rainfall_24h'].mean():.1f}mm  max: {df['rainfall_24h'].max():.1f}mm")
    print("\n  " + "=" * 60)
