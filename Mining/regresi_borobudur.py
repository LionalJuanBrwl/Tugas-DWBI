import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from sqlalchemy import create_engine, text
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ==============================================================================
# 1. KONFIGURASI KONEKSI DATABASE MYSQL (SESUAIKAN JIKA ADA PASSWORD)
# ==============================================================================
DB_HOST = "127.0.0.1"
DB_PORT = 3307
DB_USER = "root"
DB_PASS = ""
DB_NAME = "dw_borobudur"

engine = create_engine(
    f"mysql+pymysql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# ==============================================================================
# 2. AMBIL DATA AKTUAL & TABEL DIMENSI DARI DATA WAREHOUSE
# ==============================================================================
print("Mengambil data dari database dw_borobudur...")

df_fact = pd.read_sql("SELECT * FROM fact_kunjungan WHERE fk_skenario_pred = 1", engine)
df_per  = pd.read_sql("SELECT * FROM dim_periode", engine)
df_kat  = pd.read_sql("SELECT * FROM dim_kategori", engine)
df_me   = pd.read_sql("SELECT * FROM dim_musim_event", engine)
df_rke  = pd.read_sql("SELECT * FROM ref_kalender_event", engine)
df_kpi  = pd.read_sql("SELECT * FROM dim_target_kpi ORDER BY kpi_key", engine)

# Gabungkan tabel fakta dengan dimensi periode & musim/event
base = (
    df_fact
    .merge(df_per, left_on="fk_periode", right_on="sk_periode")
    .merge(df_me, left_on="fk_musim_event", right_on="sk_musim_event")
)

# ==============================================================================
# 3. PERSIAPAN DATASET & FEATURE ENGINEERING
# ==============================================================================
# Agregasi unik per (tahun, bulan, asal_turis) karena 4 minggu & 4 tipe tiket identik
df_m = (
    base.groupby(
        [
            "tahun", "bulan", "fk_asal_turis", "flag_covid", "sk_musim_event",
            "is_libur_musim_panas", "is_libur_akhir_tahun", "is_event_waisak"
        ],
        as_index=False
    )["jumlah_kunjungan"].first()
    .sort_values(["fk_asal_turis", "tahun", "bulan"])
    .reset_index(drop=True)
)

# Fitur lag 12 bulan (kunjungan bulan yang sama tahun sebelumnya) & tren waktu
df_m["lag_12"] = df_m.groupby("fk_asal_turis")["jumlah_kunjungan"].shift(12)
df_m["lag_12_covid"] = df_m.groupby("fk_asal_turis")["flag_covid"].shift(12)
df_m["is_post_covid"] = (df_m["tahun"] >= 2022).astype(int)
df_m["tahun_norm"] = df_m["tahun"] - 2016

# Saring periode COVID-19 (flag_covid = 1) agar tidak merusak koefisien regresi
sub_clean = df_m[
    (df_m["flag_covid"] == 0) &
    (df_m["lag_12"].notna()) &
    (df_m["lag_12_covid"] == 0)
].copy()

fitur_x = [
    "lag_12",
    "tahun_norm",
    "is_post_covid",
    "is_libur_musim_panas",
    "is_libur_akhir_tahun"
]

def hitung_metrik(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true > 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return r2, mae, rmse, mape

# ==============================================================================
# 4. PELATIHAN & EVALUASI MODEL (SPLIT 80% LATIH / 20% UJI)
# ==============================================================================
daftar_model = [
    (2, "Regresi Linear", LinearRegression, {}),
    (3, "Regresi Ridge", Ridge, {"alpha": 1.0})
]

hasil_evaluasi = []
prediksi_bulanan_2026 = {}

for sk_id, nama_model, kelas_model, params in daftar_model:
    all_true, all_pred = [], []
    prediksi_bulanan_2026[sk_id] = {}

    for asal, label_asal in [(1, "Domestik"), (2, "Mancanegara")]:
        s = sub_clean[sub_clean["fk_asal_turis"] == asal].sort_values(["tahun", "bulan"]).reset_index(drop=True)

        # Split 80% Data Latih & 20% Data Uji
        # (Jika ingin split kronologis tanpa acak, ganti random_state=42 menjadi shuffle=False)
        train_df, test_df = train_test_split(s, test_size=0.2, random_state=42)

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("reg", kelas_model(**params))
        ])

        # Latih pada 80% data latih, evaluasi pada 20% data uji
        pipe.fit(train_df[fitur_x], train_df["jumlah_kunjungan"])
        y_pred_test = np.maximum(0, np.round(pipe.predict(test_df[fitur_x])))

        r2, mae, rmse, mape = hitung_metrik(test_df["jumlah_kunjungan"].values, y_pred_test)
        hasil_evaluasi.append({
            "Model": nama_model,
            "Segmen": label_asal,
            "Data_Latih": len(train_df),
            "Data_Uji": len(test_df),
            "R2": round(r2, 3),
            "MAE": round(mae, 1),
            "RMSE": round(rmse, 1),
            "MAPE (%)": round(mape, 2)
        })
        all_true.extend(test_df["jumlah_kunjungan"].values)
        all_pred.extend(y_pred_test)

        # Refit pada 100% data bersih untuk meramal tahun 2026
        pipe.fit(s[fitur_x], s["jumlah_kunjungan"])

        p26 = df_rke[df_rke["tahun"] == 2026].merge(df_me, on="sk_musim_event").sort_values("bulan").copy()
        s25 = df_m[(df_m["fk_asal_turis"] == asal) & (df_m["tahun"] == 2025)][["bulan", "jumlah_kunjungan"]]
        s25 = s25.rename(columns={"jumlah_kunjungan": "lag_12"})

        p26 = p26.merge(s25, on="bulan")
        p26["tahun_norm"] = 2026 - 2016
        p26["is_post_covid"] = 1
        p26["pred_kunjungan"] = np.maximum(0, np.round(pipe.predict(p26[fitur_x]))).astype(int)

        prediksi_bulanan_2026[sk_id][asal] = p26[["bulan", "sk_musim_event", "pred_kunjungan"]].copy()

    r2_g, mae_g, rmse_g, mape_g = hitung_metrik(np.array(all_true), np.array(all_pred))
    hasil_evaluasi.append({
        "Model": nama_model,
        "Segmen": "Gabungan",
        "Data_Latih": len(train_df) * 2,
        "Data_Uji": len(test_df) * 2,
        "R2": round(r2_g, 3),
        "MAE": round(mae_g, 1),
        "RMSE": round(rmse_g, 1),
        "MAPE (%)": round(mape_g, 2)
    })

print("\n=== HASIL EVALUASI MODEL (SPLIT 80% LATIH / 20% UJI) ===")
print(pd.DataFrame(hasil_evaluasi).to_string(index=False))

# ==============================================================================
# 5. EKSPANSI PREDIKSI 2026 KE 48 MINGGU x 8 KATEGORI TIKET (384 BARIS / MODEL)
# ==============================================================================
per26 = df_per[df_per["tahun"] == 2026].sort_values("sk_periode").copy()
act25_map = base[base["tahun"] == 2025].groupby(["bulan", "fk_kategori"])["jumlah_kunjungan"].first().to_dict()

baris_fakta_2026 = []
for sk_id, _, _, _ in daftar_model:
    for _, prow in per26.iterrows():
        sk_per = int(prow["sk_periode"])
        bln = int(prow["bulan"])
        for _, krow in df_kat.iterrows():
            sk_kat = int(krow["sk_kategori"])
            asal = 1 if krow["asal_wisatawan"] == "Domestik" else 2
            tarif = int(krow["tarif_satuan"])

            mrow = prediksi_bulanan_2026[sk_id][asal]
            mrow_b = mrow[mrow["bulan"] == bln].iloc[0]

            sk_me = int(mrow_b["sk_musim_event"])
            qty = int(mrow_b["pred_kunjungan"])
            rev = qty * tarif
            avg_tx = float(tarif) if qty > 0 else None

            prev_qty = act25_map[(bln, sk_kat)]
            yoy = round(((qty - prev_qty) / prev_qty) * 100.0, 2) if prev_qty > 0 else None

            baris_fakta_2026.append({
                "fk_periode": sk_per,
                "fk_kategori": sk_kat,
                "fk_musim_event": sk_me,
                "fk_asal_turis": asal,
                "fk_skenario_pred": sk_id,
                "jumlah_kunjungan": qty,
                "nilai_transaksi": rev,
                "rata2_transaksi_per_turis": avg_tx,
                "pertumbuhan_persen": yoy
            })

df_fact26 = pd.DataFrame(baris_fakta_2026)

# ==============================================================================
# 6. SIMPAN HASIL PREDIKSI KE MYSQL & CSV
# ==============================================================================
with engine.begin() as conn:
    conn.execute(text("DELETE FROM fact_kunjungan WHERE fk_skenario_pred IN (2, 3)"))

df_fact26.to_sql("fact_kunjungan", con=engine, if_exists="append", index=False)
df_fact26.to_csv("hasil_prediksi_2026.csv", index=False)
print(f"\nBerhasil menyimpan {len(df_fact26)} baris prediksi ke tabel fact_kunjungan & hasil_prediksi_2026.csv!")

# ==============================================================================
# 7. EVALUASI 6 KPI 2026 DIBANDING AKTUAL 2025
# ==============================================================================
m25 = base[base["tahun"] == 2025]
tot_kunj_25 = m25["jumlah_kunjungan"].sum()
rev_akhir_25 = m25[m25["is_libur_akhir_tahun"] == 1]["nilai_transaksi"].sum()
kunj_waisak_25 = m25[m25["is_event_waisak"] == 1]["jumlah_kunjungan"].sum()

for sk_id, nama_model, _, _ in daftar_model:
    f26 = (
        df_fact26[df_fact26["fk_skenario_pred"] == sk_id]
        .merge(df_per, left_on="fk_periode", right_on="sk_periode")
        .merge(df_me, left_on="fk_musim_event", right_on="sk_musim_event")
    )
    tot_kunj_26 = f26["jumlah_kunjungan"].sum()
    kunj_panas_26 = f26[f26["is_libur_musim_panas"] == 1]["jumlah_kunjungan"].sum()
    rev_panas_26 = f26[f26["is_libur_musim_panas"] == 1]["nilai_transaksi"].sum()
    dom_akhir_26 = f26[(f26["is_libur_akhir_tahun"] == 1) & (f26["fk_asal_turis"] == 1)]["jumlah_kunjungan"].sum()
    rev_akhir_26 = f26[f26["is_libur_akhir_tahun"] == 1]["nilai_transaksi"].sum()
    kunj_waisak_26 = f26[f26["is_event_waisak"] == 1]["jumlah_kunjungan"].sum()

    nilai_kpi = [
        (tot_kunj_26 - tot_kunj_25) / tot_kunj_25 * 100,
        (kunj_panas_26 / tot_kunj_26) * 100,
        dom_akhir_26,
        (rev_akhir_26 - rev_akhir_25) / rev_akhir_25 * 100,
        rev_panas_26 / kunj_panas_26,
        (kunj_waisak_26 - kunj_waisak_25) / kunj_waisak_25 * 100
    ]

    print(f"\n=== RINGKASAN 6 KPI 2026: {nama_model} (Skenario {sk_id}) ===")
    for idx, r_kpi in df_kpi.iterrows():
        v = nilai_kpi[idx]
        tgt = float(r_kpi["nilai_target"])
        status = "TERCAPAI" if v >= tgt else "TIDAK TERCAPAI"
        print(f"  {r_kpi['kode_kpi']} | {v:12,.2f} {r_kpi['satuan']:6s} | Target >= {tgt:10,.2f} | {status}")

# ==============================================================================
# 8. VISUALISASI GRAFIK (GARIS NYAMBUNG AKTUAL -> GARIS PUTUS-PUTUS PREDIKSI)
# ==============================================================================
act_monthly = (
    base.groupby(["tahun", "bulan"], as_index=False)["jumlah_kunjungan"].sum()
    .sort_values(["tahun", "bulan"])
)
act_monthly["date"] = pd.to_datetime(
    act_monthly["tahun"].astype(str) + "-" + act_monthly["bulan"].astype(str).str.zfill(2) + "-01"
)

f26_lin = (
    df_fact26[df_fact26["fk_skenario_pred"] == 2]
    .merge(df_per, left_on="fk_periode", right_on="sk_periode")
    .groupby(["tahun", "bulan"], as_index=False)["jumlah_kunjungan"].sum()
)
f26_lin["date"] = pd.to_datetime(
    f26_lin["tahun"].astype(str) + "-" + f26_lin["bulan"].astype(str).str.zfill(2) + "-01"
)

f26_rid = (
    df_fact26[df_fact26["fk_skenario_pred"] == 3]
    .merge(df_per, left_on="fk_periode", right_on="sk_periode")
    .groupby(["tahun", "bulan"], as_index=False)["jumlah_kunjungan"].sum()
)
f26_rid["date"] = pd.to_datetime(
    f26_rid["tahun"].astype(str) + "-" + f26_rid["bulan"].astype(str).str.zfill(2) + "-01"
)

last_act = act_monthly.iloc[[-1]]
lin_plot = pd.concat([last_act, f26_lin], ignore_index=True)
rid_plot = pd.concat([last_act, f26_rid], ignore_index=True)

plt.figure(figsize=(13, 5))
plt.plot(act_monthly["date"], act_monthly["jumlah_kunjungan"], color="#1f4e78", lw=2, label="Aktual (2016–2025)")
plt.plot(lin_plot["date"], lin_plot["jumlah_kunjungan"], color="#d95f02", lw=2.2, ls="--", label="Prediksi 2026 - Regresi Linear")
plt.plot(rid_plot["date"], rid_plot["jumlah_kunjungan"], color="#1b9e77", lw=2.2, ls=":", label="Prediksi 2026 - Regresi Ridge")
plt.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-12-31"), color="#cccccc", alpha=0.35, label="Periode COVID-19")
plt.title("Tren Kunjungan Candi Borobudur: Aktual (2016–2025) vs Prediksi 2026", fontweight="bold")
plt.ylabel("Total Kunjungan / Bulan")
plt.gca().yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("grafik_prediksi_borobudur_2026.png", dpi=150)
print("\nGrafik tersimpan sebagai: grafik_prediksi_borobudur_2026.png")
plt.show()

# ==============================================================================
# 9. GRAFIK DETEKSI BULAN TURUN (AKTUAL 2025 VS PREDIKSI 2026)
# ==============================================================================
m25_bulanan = (
    base[base["tahun"] == 2025]
    .groupby(["bulan", "nama_bulan"], as_index=False)["jumlah_kunjungan"]
    .sum()
    .rename(columns={"jumlah_kunjungan": "Aktual_2025"})
)

m26_lin = f26_lin[["bulan", "jumlah_kunjungan"]].rename(columns={"jumlah_kunjungan": "Pred_Linear_2026"})
m26_rid = f26_rid[["bulan", "jumlah_kunjungan"]].rename(columns={"jumlah_kunjungan": "Pred_Ridge_2026"})

comp = (
    m25_bulanan
    .merge(m26_lin, on="bulan")
    .merge(m26_rid, on="bulan")
    .sort_values("bulan")
)
comp["Selisih_Lin"] = comp["Pred_Linear_2026"] - comp["Aktual_2025"]
comp["YoY_Lin_%"] = (comp["Selisih_Lin"] / comp["Aktual_2025"]) * 100
comp["Status_Lin"] = np.where(comp["Selisih_Lin"] < 0, "TURUN", "NAIK")

print("\n=== TABEL PERBANDINGAN BULANAN (2025 vs 2026) ===")
print(comp[["nama_bulan", "Aktual_2025", "Pred_Linear_2026", "YoY_Lin_%", "Status_Lin"]].to_string(index=False))

# Buat grafik 2 panel
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [1.1, 1]})
x = np.arange(len(comp))
bulan_lbl = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agt", "Sep", "Okt", "Nov", "Des"]

# Panel atas: Garis Aktual 2025 vs Prediksi 2026 + titik merah bulan turun
ax1.plot(x, comp["Aktual_2025"], marker="o", color="#1f4e78", lw=2.2, label="Aktual 2025")
ax1.plot(x, comp["Pred_Linear_2026"], marker="s", color="#d95f02", lw=2.2, ls="--", label="Prediksi 2026 (Regresi Linear)")
ax1.plot(x, comp["Pred_Ridge_2026"], marker="^", color="#1b9e77", lw=1.8, ls=":", label="Prediksi 2026 (Regresi Ridge)")

turun = comp[comp["Selisih_Lin"] < 0]
ax1.scatter(turun["bulan"] - 1, turun["Pred_Linear_2026"], color="#d62728", s=110, zorder=5, label="Bulan Turun (Linear vs 2025)")

ax1.set_xticks(x)
ax1.set_xticklabels(bulan_lbl)
ax1.set_title("Perbandingan Kunjungan Bulanan: Aktual 2025 vs Prediksi 2026 (Jan–Des)", fontweight="bold")
ax1.set_ylabel("Total Kunjungan")
ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
ax1.grid(True, alpha=0.3)
ax1.legend(loc="upper right", ncol=2)

# Panel bawah: Bar chart % perubahan (Merah = Turun, Hijau = Naik)
warna = ["#d62728" if v < 0 else "#2ca02c" for v in comp["YoY_Lin_%"]]
bars = ax2.bar(x, comp["YoY_Lin_%"], color=warna, width=0.6, edgecolor="#333333", linewidth=0.6)
ax2.axhline(0, color="#333333", linewidth=1.0)

for idx, bar in enumerate(bars):
    val = comp["YoY_Lin_%"].iloc[idx]
    va = "bottom" if val >= 0 else "top"
    offset = 0.8 if val >= 0 else -0.8
    ax2.text(
        bar.get_x() + bar.get_width() / 2, val + offset, f"{val:+.1f}%",
        ha="center", va=va, fontsize=9, fontweight="bold",
        color="#b2182b" if val < 0 else "#1b7837"
    )

ax2.set_xticks(x)
ax2.set_xticklabels(bulan_lbl)
ax2.set_title("Persentase Perubahan Bulanan (YoY): Prediksi 2026 (Linear) vs Aktual 2025 — Merah = Turun, Hijau = Naik", fontweight="bold")
ax2.set_ylabel("Perubahan (%)")
ax2.set_ylim(comp["YoY_Lin_%"].min() - 5, comp["YoY_Lin_%"].max() + 6)
ax2.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("grafik_bulan_turun_2026.png", dpi=150)
print("Grafik deteksi bulan turun tersimpan sebagai: grafik_bulan_turun_2026.png")