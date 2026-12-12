import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sqlalchemy import create_engine, text
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Dashboard DWBI Borobudur 2026", layout="wide")

# ==============================================================================
# 1. KONEKSI DATABASE MYSQL
# ==============================================================================
@st.cache_resource
def get_engine():
    return create_engine("mysql+pymysql://root:@127.0.0.1:3307/dw_borobudur")

engine = get_engine()

def load_data():
    df_fact = pd.read_sql("SELECT * FROM fact_kunjungan", engine)
    df_per  = pd.read_sql("SELECT * FROM dim_periode", engine)
    df_kat  = pd.read_sql("SELECT * FROM dim_kategori", engine)
    df_me   = pd.read_sql("SELECT * FROM dim_musim_event", engine)
    df_rke  = pd.read_sql("SELECT * FROM ref_kalender_event", engine)
    df_kpi  = pd.read_sql("SELECT * FROM dim_target_kpi ORDER BY kpi_key", engine)
    return df_fact, df_per, df_kat, df_me, df_rke, df_kpi

def hitung_metrik(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true > 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return r2, mae, rmse, mape

# ==============================================================================
# 2. FUNGSI TRAINING REGRESI (80/20) & UPDATE PREDIKSI 2026 KE MYSQL
# ==============================================================================
def jalankan_regresi(df_fact, df_per, df_kat, df_me, df_rke, simpan_db=False):
    base = (
        df_fact[df_fact["fk_skenario_pred"] == 1]
        .merge(df_per, left_on="fk_periode", right_on="sk_periode")
        .merge(df_me, left_on="fk_musim_event", right_on="sk_musim_event")
    )

    df_m = (
        base.groupby(
            ["tahun", "bulan", "fk_asal_turis", "flag_covid", "sk_musim_event",
             "is_libur_musim_panas", "is_libur_akhir_tahun", "is_event_waisak"],
            as_index=False
        )["jumlah_kunjungan"].first()
        .sort_values(["fk_asal_turis", "tahun", "bulan"]).reset_index(drop=True)
    )

    df_m["lag_12"] = df_m.groupby("fk_asal_turis")["jumlah_kunjungan"].shift(12)
    df_m["lag_12_covid"] = df_m.groupby("fk_asal_turis")["flag_covid"].shift(12)
    df_m["is_post_covid"] = (df_m["tahun"] >= 2022).astype(int)
    df_m["tahun_norm"] = df_m["tahun"] - 2016

    sub_clean = df_m[
        (df_m["flag_covid"] == 0) & (df_m["lag_12"].notna()) & (df_m["lag_12_covid"] == 0)
    ].copy()

    fitur_x = ["lag_12", "tahun_norm", "is_post_covid", "is_libur_musim_panas", "is_libur_akhir_tahun"]
    daftar_model = [
        (2, "Regresi Linear", LinearRegression, {}),
        (3, "Regresi Ridge", Ridge, {"alpha": 1.0})
    ]

    hasil_eval = []
    pred_bulanan = {}

    for sk_id, nama_model, kelas_model, params in daftar_model:
        all_t, all_p = [], []
        pred_bulanan[sk_id] = {}

        for asal, lbl in [(1, "Domestik"), (2, "Mancanegara")]:
            s = sub_clean[sub_clean["fk_asal_turis"] == asal].sort_values(["tahun", "bulan"]).reset_index(drop=True)
            tr, te = train_test_split(s, test_size=0.2, random_state=42)

            pipe = Pipeline([("scaler", StandardScaler()), ("reg", kelas_model(**params))])
            pipe.fit(tr[fitur_x], tr["jumlah_kunjungan"])
            y_pred = np.maximum(0, np.round(pipe.predict(te[fitur_x])))

            r2, mae, rmse, mape = hitung_metrik(te["jumlah_kunjungan"].values, y_pred)
            hasil_eval.append({
                "Model": nama_model,
                "Segmen": lbl,
                "Latih (80%)": len(tr),
                "Uji (20%)": len(te),
                "R2": round(r2, 4),
                "R2 (%)": round(r2 * 100, 2),
                "MAE": round(mae, 1),
                "RMSE": round(rmse, 1),
                "MAPE (%)": round(mape, 2),
                "Akurasi (%)": round(100 - mape, 2)
            })
            all_t.extend(te["jumlah_kunjungan"].values)
            all_p.extend(y_pred)

            # Refit penuh untuk proyeksi 2026
            pipe.fit(s[fitur_x], s["jumlah_kunjungan"])
            p26 = df_rke[df_rke["tahun"] == 2026].merge(df_me, on="sk_musim_event").sort_values("bulan").copy()
            s25 = df_m[(df_m["fk_asal_turis"] == asal) & (df_m["tahun"] == 2025)][["bulan", "jumlah_kunjungan"]]
            p26 = p26.merge(s25.rename(columns={"jumlah_kunjungan": "lag_12"}), on="bulan")
            p26["tahun_norm"] = 2026 - 2016
            p26["is_post_covid"] = 1
            p26["pred_kunjungan"] = np.maximum(0, np.round(pipe.predict(p26[fitur_x]))).astype(int)
            pred_bulanan[sk_id][asal] = p26[["bulan", "sk_musim_event", "pred_kunjungan"]].copy()

        r2_g, mae_g, rmse_g, mape_g = hitung_metrik(np.array(all_t), np.array(all_p))
        hasil_eval.append({
            "Model": nama_model,
            "Segmen": "Gabungan",
            "Latih (80%)": len(tr) * 2,
            "Uji (20%)": len(te) * 2,
            "R2": round(r2_g, 4),
            "R2 (%)": round(r2_g * 100, 2),
            "MAE": round(mae_g, 1),
            "RMSE": round(rmse_g, 1),
            "MAPE (%)": round(mape_g, 2),
            "Akurasi (%)": round(100 - mape_g, 2)
        })

    if simpan_db:
        per26 = df_per[df_per["tahun"] == 2026].sort_values("sk_periode")
        act25_map = base[base["tahun"] == 2025].groupby(["bulan", "fk_kategori"])["jumlah_kunjungan"].first().to_dict()
        rows = []
        for sk_id, _, _, _ in daftar_model:
            for _, prow in per26.iterrows():
                for _, krow in df_kat.iterrows():
                    asal = 1 if krow["asal_wisatawan"] == "Domestik" else 2
                    tarif = int(krow["tarif_satuan"])
                    mrow = pred_bulanan[sk_id][asal]
                    mb = mrow[mrow["bulan"] == int(prow["bulan"])].iloc[0]
                    qty = int(mb["pred_kunjungan"])
                    prev_qty = act25_map[(int(prow["bulan"]), int(krow["sk_kategori"]))]
                    yoy = round(((qty - prev_qty) / prev_qty) * 100.0, 2) if prev_qty > 0 else None
                    rows.append({
                        "fk_periode": int(prow["sk_periode"]),
                        "fk_kategori": int(krow["sk_kategori"]),
                        "fk_musim_event": int(mb["sk_musim_event"]),
                        "fk_asal_turis": asal,
                        "fk_skenario_pred": sk_id,
                        "jumlah_kunjungan": qty,
                        "nilai_transaksi": qty * tarif,
                        "rata2_transaksi_per_turis": float(tarif) if qty > 0 else None,
                        "pertumbuhan_persen": yoy
                    })
        df_new = pd.DataFrame(rows)
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM fact_kunjungan WHERE fk_skenario_pred IN (2, 3)"))
        df_new.to_sql("fact_kunjungan", con=engine, if_exists="append", index=False)

    return pd.DataFrame(hasil_eval)

# ==============================================================================
# 3. LOAD DATA & SIDEBAR KONTROL
# ==============================================================================
df_fact, df_per, df_kat, df_me, df_rke, df_kpi = load_data()

# Jika data prediksi belum ada di MySQL, otomatis isi dulu
if df_fact[df_fact["fk_skenario_pred"].isin([2, 3])].empty:
    jalankan_regresi(df_fact, df_per, df_kat, df_me, df_rke, simpan_db=True)
    df_fact, df_per, df_kat, df_me, df_rke, df_kpi = load_data()

st.sidebar.title("Kontrol Dashboard")
model_pilihan = st.sidebar.radio(
    "Pilih Skenario Model Prediksi 2026:",
    options=[2, 3],
    format_func=lambda x: "Regresi Linear (Skenario 2)" if x == 2 else "Regresi Ridge (Skenario 3)"
)

if st.sidebar.button("Latih Ulang Model & Update MySQL"):
    with st.spinner("Melatih model (80/20) dan memperbarui fact_kunjungan..."):
        jalankan_regresi(df_fact, df_per, df_kat, df_me, df_rke, simpan_db=True)
    st.sidebar.success("Prediksi 2026 berhasil diperbarui ke MySQL!")
    st.rerun()

df_eval = jalankan_regresi(df_fact, df_per, df_kat, df_me, df_rke, simpan_db=False)

# Gabungkan data fakta aktual + skenario terpilih
full = (
    df_fact[df_fact["fk_skenario_pred"].isin([1, model_pilihan])]
    .merge(df_per, left_on="fk_periode", right_on="sk_periode")
    .merge(df_me, left_on="fk_musim_event", right_on="sk_musim_event")
    .merge(df_kat, left_on="fk_kategori", right_on="sk_kategori")
)

# ==============================================================================
# 4. HEADER & PERBANDINGAN PERSENTASE KEBERHASILAN MODEL (LINEAR VS RIDGE)
# ==============================================================================
nama_sk = "Regresi Linear" if model_pilihan == 2 else "Regresi Ridge"
st.title("Dashboard BI & Prediksi Kunjungan Candi Borobudur (2016–2026)")
st.caption(f"Sumber: Data Warehouse `dw_borobudur` (Star Schema) | Skenario Aktif: **{nama_sk}**")

st.subheader("Perbandingan Persentase Keberhasilan Model Regresi (Split 80/20)")

eval_gab = df_eval[df_eval["Segmen"] == "Gabungan"].copy()
lin_row = eval_gab[eval_gab["Model"] == "Regresi Linear"].iloc[0]
rid_row = eval_gab[eval_gab["Model"] == "Regresi Ridge"].iloc[0]

best_row = eval_gab.sort_values(by=["R2 (%)", "Akurasi (%)"], ascending=False).iloc[0]
selisih_r2 = abs(rid_row["R2 (%)"] - lin_row["R2 (%)"])

st.success(
    f"🏆 **Model Terbaik: {best_row['Model']}** — "
    f"R² sebesar **{best_row['R2 (%)']:.2f}%** (unggul +{selisih_r2:.2f}%) "
    f"dan Akurasi (100% - MAPE) sebesar **{best_row['Akurasi (%)']:.2f}%**."
)

c_m1, c_m2, c_m3 = st.columns([1, 1, 1.4])
with c_m1:
    crown_lin = " 🏆" if best_row["Model"] == "Regresi Linear" else ""
    st.metric(
        label=f"Regresi Linear — Keberhasilan (R²){crown_lin}",
        value=f"{lin_row['R2 (%)']:.2f}%",
        delta=f"Akurasi: {lin_row['Akurasi (%)']:.2f}% | RMSE: {lin_row['RMSE']:,.0f}",
        delta_color="normal" if crown_lin else "off"
    )
with c_m2:
    crown_rid = " 🏆" if best_row["Model"] == "Regresi Ridge" else ""
    st.metric(
        label=f"Regresi Ridge — Keberhasilan (R²){crown_rid}",
        value=f"{rid_row['R2 (%)']:.2f}%",
        delta=f"Akurasi: {rid_row['Akurasi (%)']:.2f}% | RMSE: {rid_row['RMSE']:,.0f}",
        delta_color="normal" if crown_rid else "off"
    )
with c_m3:
    df_cmp = pd.DataFrame({
        "Model": ["Regresi Linear", "Regresi Ridge", "Regresi Linear", "Regresi Ridge"],
        "Metrik": ["R² (%)", "R² (%)", "Akurasi 100-MAPE (%)", "Akurasi 100-MAPE (%)"],
        "Persentase": [lin_row["R2 (%)"], rid_row["R2 (%)"], lin_row["Akurasi (%)"], rid_row["Akurasi (%)"]]
    })
    fig_cmp = px.bar(
        df_cmp, x="Metrik", y="Persentase", color="Model", barmode="group",
        text=df_cmp["Persentase"].map(lambda v: f"{v:.2f}%"),
        color_discrete_map={"Regresi Linear": "#d95f02", "Regresi Ridge": "#1b9e77"}
    )
    fig_cmp.update_layout(
        height=210, margin=dict(l=10, r=10, t=10, b=10),
        yaxis=dict(range=[0, 108], title="%"), xaxis_title="",
        legend=dict(orientation="h", y=1.18)
    )
    st.plotly_chart(fig_cmp, use_container_width=True)

st.divider()

# ==============================================================================
# 5. EVALUASI 6 KPI STRATEGIS 2026
# ==============================================================================
a25 = full[(full["fk_skenario_pred"] == 1) & (full["tahun"] == 2025)]
p26 = full[(full["fk_skenario_pred"] == model_pilihan) & (full["tahun"] == 2026)]

tot_25 = a25["jumlah_kunjungan"].sum()
tot_26 = p26["jumlah_kunjungan"].sum()
rev_akh_25 = a25[a25["is_libur_akhir_tahun"] == 1]["nilai_transaksi"].sum()
rev_akh_26 = p26[p26["is_libur_akhir_tahun"] == 1]["nilai_transaksi"].sum()
kunj_panas_26 = p26[p26["is_libur_musim_panas"] == 1]["jumlah_kunjungan"].sum()
rev_panas_26 = p26[p26["is_libur_musim_panas"] == 1]["nilai_transaksi"].sum()
dom_akh_26 = p26[(p26["is_libur_akhir_tahun"] == 1) & (p26["fk_asal_turis"] == 1)]["jumlah_kunjungan"].sum()
waisak_25 = a25[a25["is_event_waisak"] == 1]["jumlah_kunjungan"].sum()
waisak_26 = p26[p26["is_event_waisak"] == 1]["jumlah_kunjungan"].sum()

kpi_vals = [
    ((tot_26 - tot_25) / tot_25 * 100, "%"),
    (kunj_panas_26 / tot_26 * 100, "%"),
    (dom_akh_26, "orang"),
    ((rev_akh_26 - rev_akh_25) / rev_akh_25 * 100, "%"),
    (rev_panas_26 / kunj_panas_26, "Rp"),
    ((waisak_26 - waisak_25) / waisak_25 * 100, "%"),
]

st.subheader("Evaluasi 6 KPI Strategis 2026")
cols = st.columns(3)
for i, r_kpi in df_kpi.iterrows():
    val, unit = kpi_vals[i]
    tgt = float(r_kpi["nilai_target"])
    tercapai = val >= tgt
    with cols[i % 3]:
        fmt_val = (
            f"Rp {val:,.0f}" if unit == "Rp"
            else f"{val:,.0f} org" if unit == "orang"
            else f"{val:+.2f}%" if i in [0, 3, 5]
            else f"{val:.2f}%"
        )
        st.metric(
            label=f"{r_kpi['kode_kpi']}: {r_kpi['nama_kpi']}",
            value=fmt_val,
            delta=f"{'TERCAPAI' if tercapai else 'TIDAK TERCAPAI'} (Target >= {tgt:,.0f})",
            delta_color="normal" if tercapai else "inverse"
        )

st.divider()

# ==============================================================================
# 6. GRAFIK TREN (GARIS NYAMBUNG 2016-2025 -> GARIS PUTUS-PUTUS 2026) & BULAN TURUN
# ==============================================================================
col_g1, col_g2 = st.columns([1.4, 1])

with col_g1:
    st.subheader("Tren Kunjungan Bulanan: Aktual vs Prediksi 2026")
    m_act = full[full["fk_skenario_pred"] == 1].groupby(["tahun", "bulan"], as_index=False)["jumlah_kunjungan"].sum()
    m_act["date"] = pd.to_datetime(m_act["tahun"].astype(str) + "-" + m_act["bulan"].astype(str).str.zfill(2) + "-01")
    m_prd = full[full["fk_skenario_pred"] == model_pilihan].groupby(["tahun", "bulan"], as_index=False)["jumlah_kunjungan"].sum()
    m_prd["date"] = pd.to_datetime(m_prd["tahun"].astype(str) + "-" + m_prd["bulan"].astype(str).str.zfill(2) + "-01")
    m_prd_conn = pd.concat([m_act.iloc[[-1]], m_prd], ignore_index=True)

    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=m_act["date"], y=m_act["jumlah_kunjungan"], mode="lines",
        name="Aktual (2016–2025)", line=dict(color="#1f4e78", width=2.5)
    ))
    fig_trend.add_trace(go.Scatter(
        x=m_prd_conn["date"], y=m_prd_conn["jumlah_kunjungan"], mode="lines",
        name=f"Prediksi 2026 ({nama_sk})", line=dict(color="#d95f02", width=2.5, dash="dash")
    ))
    fig_trend.update_layout(
        height=380, margin=dict(l=10, r=10, t=20, b=10),
        yaxis_title="Kunjungan / Bulan", legend=dict(orientation="h", y=1.12)
    )
    st.plotly_chart(fig_trend, use_container_width=True)

with col_g2:
    st.subheader("Deteksi Bulan Turun (2026 vs 2025)")
    b25 = a25.groupby(["bulan", "nama_bulan"], as_index=False)["jumlah_kunjungan"].sum().rename(columns={"jumlah_kunjungan": "A2025"})
    b26 = p26.groupby("bulan", as_index=False)["jumlah_kunjungan"].sum().rename(columns={"jumlah_kunjungan": "P2026"})
    comp = b25.merge(b26, on="bulan").sort_values("bulan")
    comp["YoY (%)"] = (comp["P2026"] - comp["A2025"]) / comp["A2025"] * 100
    comp["Status"] = np.where(comp["YoY (%)"] < 0, "TURUN", "NAIK")

    fig_yoy = px.bar(
        comp, x="nama_bulan", y="YoY (%)", color="Status",
        color_discrete_map={"TURUN": "#d62728", "NAIK": "#2ca02c"},
        text=comp["YoY (%)"].map(lambda v: f"{v:+.1f}%")
    )
    fig_yoy.update_layout(
        height=380, margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="", yaxis_title="Perubahan YoY (%)"
    )
    st.plotly_chart(fig_yoy, use_container_width=True)

# ==============================================================================
# 7. TABEL EVALUASI MODEL (80/20) & RINCIAN KATEGORI TIKET
# ==============================================================================
col_t1, col_t2 = st.columns(2)
with col_t1:
    st.subheader("Evaluasi Model Regresi (Split 80% Latih / 20% Uji)")
    st.dataframe(df_eval, use_container_width=True, hide_index=True)

with col_t2:
    st.subheader(f"Proyeksi Omzet per Kategori Tiket 2026 ({nama_sk})")
    tk = p26.groupby(["kode", "asal_wisatawan", "jenis_tiket", "usia"], as_index=False).agg(
        Kunjungan=("jumlah_kunjungan", "sum"),
        Omzet_Rp=("nilai_transaksi", "sum")
    )
    st.dataframe(tk, use_container_width=True, hide_index=True)