"""GeoLog V2 - antarmuka Streamlit (Modul 1-5 + Streamlit)."""
import hashlib
import io

import lasio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import streamlit as st

from geolog_core import GeoLogAnalyzer, POLA, INTERPRETASI

WARNA_LITOLOGI = {"Sandstone": "#f3dc29", "Shaly Sandstone": "#e99c33",
                  "Shale": "#858585", "No Data": "white"}
WARNA_FASIES = {"Blocky": "#f3dc29", "Funnel": "#90d28b", "Bell": "#78c8eb",
                "Symmetrical": "#d2a5df", "Serrated": "#e99c33",
                "Uncertain": "#d3d3d3", "No Data": "white"}
WARNA_ENDAPAN = {"Agradasi": "#eee49a", "Progradasi": "#90d28b",
                 "Retrogradasi": "#78c8eb", "Progradasi-Retrogradasi": "#d2a5df",
                 "Perlu Analisis Ulang": "#d3d3d3", "Belum Dapat Ditentukan": "#d3d3d3",
                 "Data Tidak Mencukupi": "white"}
WARNA_SKOR = {"Tinggi": "#29834b", "Sedang": "#78c8eb", "Rendah": "#e99c33",
              "Sangat Rendah": "#d84b4b", "Ambigu": "#9460b4",
              "Kandidat Sementara": "#e0bb30", "Data Tidak Mencukupi": "white"}


# Modul 4: membaca file LAS dari upload, bukan nama file tetap.
def baca_upload(isi):
    las = lasio.read(io.StringIO(isi.decode("utf-8-sig", errors="replace")))
    satuan = {c.mnemonic.upper(): c.unit.strip().upper() for c in las.curves}
    if not {"GR", "RHOB"}.issubset(satuan):
        raise ValueError("File LAS harus memiliki kurva GR dan RHOB.")
    if las.curves[0].unit.strip().upper() not in ("M", "METER", "METERS", "METRE", "METRES"):
        raise ValueError("Kedalaman harus dalam meter (m).")
    if satuan["GR"] not in ("API", "GAPI"):
        raise ValueError("Satuan GR harus API atau GAPI.")
    if satuan["RHOB"] not in ("GCM3", "G/C M3", "G/CM3", "G/CC", "GCC", "G/CM^3", "G/CM³"):
        raise ValueError("Satuan RHOB harus g/cm3 (misalnya GCM3).")
    data = las.df().reset_index()
    data = data.rename(columns={data.columns[0]: "DEPTH"})
    nama = str(las.well["WELL"].value) if "WELL" in las.well else "Well"
    # Modul 3: membuat objek analyzer dari backend yang sudah diuji pengguna.
    return GeoLogAnalyzer(data, nama)


# Modul 5: visualisasi enam track dengan sumbu kedalaman yang sama.
def buat_grafik(geolog, top_view, bottom_view):
    data = geolog.data_analysis
    hasil = geolog.df_segmentasi
    fig, ax = plt.subplots(1, 6, figsize=(16, 9), sharey=True,
                           gridspec_kw={"width_ratios": [1.2, 1.2, 0.8, 1, 1.15, 1]})
    for i, (log, label, warna) in enumerate([
        ("GR", "Gamma Ray (API)", "green"), ("RHOB", "Density (g/cm3)", "blue")
    ]):
        ax[i].plot(data[log], data["DEPTH"], color="gray", lw=0.45, label="Asli")
        ax[i].plot(data[log + "_Smooth"], data["DEPTH"], color=warna, lw=0.8, label="Smoothing")
        ax[i].set_xlabel(label, fontsize=9)
        ax[i].grid(alpha=0.2)
        ax[i].legend(fontsize=7, loc="upper right")
    ax[0].set_ylabel("Kedalaman (m)")
    depth = data["DEPTH"].to_numpy()
    tepi = np.concatenate(([geolog.depth_start], (depth[:-1] + depth[1:]) / 2, [geolog.depth_end]))
    kode = data["Lithology"].map({nama: i for i, nama in enumerate(WARNA_LITOLOGI)}).to_numpy()
    ax[2].pcolormesh([0, 1], tepi, kode.reshape(-1, 1),
                     cmap=ListedColormap(list(WARNA_LITOLOGI.values())),
                     vmin=-0.5, vmax=3.5, shading="flat")
    for _, row in hasil.iterrows():
        atas = max(row["Top"], top_view)
        bawah = min(row["Bottom"], bottom_view)
        if bawah <= atas:
            continue
        pola = row["Final Electrofacies"]
        endapan = row["Final Interpretation"]
        level = row["Confidence Level"]
        skor = row["Confidence Score"]
        manual = row["Correction Status"] == "Manually Corrected"
        arsiran = ".." if manual else (None if level in ["Tinggi", "Sedang"] else "//")
        for i, kategori, warna in [(3, pola, WARNA_FASIES), (4, endapan, WARNA_ENDAPAN)]:
            ax[i].axhspan(atas, bawah, facecolor=warna.get(kategori, "lightgray"),
                          edgecolor="black", linewidth=0.35, hatch=arsiran)
        tengah = (atas + bawah) / 2
        if np.isfinite(skor):
            ax[5].barh(tengah, skor, height=(bawah - atas) * 0.9,
                       color=WARNA_SKOR.get(level, "gray"), edgecolor="black", lw=0.3)
        if bawah - atas >= 0.035 * (bottom_view - top_view):
            ax[3].text(0.5, tengah, pola + (" *" if manual else ""), ha="center", va="center", fontsize=7, clip_on=True)
            ax[4].text(0.5, tengah, endapan.replace("-Retrogradasi", "-\nRetrogradasi"), ha="center", va="center", fontsize=7, clip_on=True)
            if np.isfinite(skor):
                ax[5].text(skor / 2, tengah, f"{skor:.1f}", ha="center", va="center", fontsize=7, clip_on=True)
    judul = ["Gamma Ray", "Density", "Indikasi litologi", "Elektrofasies", "Pola pengendapan", "Skor otomatis"]
    for i, nama in enumerate(judul):
        ax[i].set_title(nama, fontsize=10)
    for i in range(2, 5):
        ax[i].set_xlim(0, 1)
        ax[i].set_xticks([])
    ax[5].set_xlim(0, 100)
    ax[5].set_xlabel("Skor 0-100")
    for i, warna in enumerate([WARNA_LITOLOGI, WARNA_FASIES, WARNA_ENDAPAN, WARNA_SKOR], start=2):
        handles = [Patch(facecolor=c, edgecolor="black", label=n) for n, c in warna.items()]
        ax[i].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=6.5, frameon=False)
    ax[0].set_ylim(bottom_view, top_view)
    fig.suptitle(f"GeoLog V2 | {geolog.nama_sumur}", fontsize=16, fontweight="bold")
    fig.text(0.06, 0.025, "// = kandidat perlu evaluasi   |   .. / * = dikoreksi manual   |   Skor adalah kesesuaian algoritma awal, bukan akurasi.", fontsize=9)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.89, bottom=0.28, wspace=0.1)
    return fig


def csv_bytes(data, index=False):
    return data.to_csv(index=index).encode("utf-8-sig")


# Modul 4: menyimpan tiga tabel dalam satu file Excel.
def excel_bytes(hasil, data_log, ringkasan):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        hasil.to_excel(writer, sheet_name="Hasil Interpretasi", index=False, freeze_panes=(1, 0))
        data_log.to_excel(writer, sheet_name="Data Well Log", index=False, freeze_panes=(1, 0))
        ringkasan.to_excel(writer, sheet_name="Ringkasan Elektrofasies", index=True, freeze_panes=(1, 0))
    return buffer.getvalue()


def main():
    st.set_page_config(page_title="GeoLog V2", page_icon="🪨", layout="wide")
    st.title("GeoLog V2")
    st.caption("Interactive Well Logging & Electrofacies Interpretation System")
    st.info("Unggah LAS dengan GR (API), RHOB (g/cm³), dan kedalaman (m). Analisis menggunakan GR sebagai dasar bentuk elektrofasies dan RHOB sebagai pendukung batas interval.")
    file = st.file_uploader("Upload Well Data (.las)", type=["las"])
    if file is None:
        st.write("Unggah file LAS untuk memulai analisis.")
        return
    isi = file.getvalue()
    identitas = hashlib.sha256(isi).hexdigest()
    if st.session_state.get("well_id") != identitas:
        st.session_state["well_id"] = identitas
        st.session_state.pop("geolog", None)
    if st.button("Run Analysis", type="primary"):
        st.session_state.pop("geolog", None)
        try:
            with st.spinner("Mengolah data sumur..."):
                geolog = baca_upload(isi)
                geolog.analisis()
                st.session_state["geolog"] = geolog
        except Exception as e:
            st.error(f"Analisis gagal: {e}")
    if "geolog" not in st.session_state:
        return
    geolog = st.session_state["geolog"]
    hasil = geolog.df_segmentasi
    st.subheader(geolog.nama_sumur)
    a, b, c, d = st.columns(4)
    a.metric("Top (m)", f"{geolog.depth_start:.2f}")
    b.metric("Bottom (m)", f"{geolog.depth_end:.2f}")
    c.metric("GR + RHOB valid", geolog.jumlah_valid)
    d.metric("Zona adaptif", len(hasil))
    st.caption("Rentang dihitung otomatis. Celah data tetap dimungkinkan. Menjalankan analisis ulang akan menghapus koreksi sesi sebelumnya.")
    tab1, tab2, tab3, tab4 = st.tabs(["Visualisasi", "Tabel & ringkasan", "Koreksi manual", "Download"])
    with tab3:
        st.write("Pilih zona dan koreksi berdasarkan interpretasi geologi. Skor otomatis tidak berubah.")
        with st.form("koreksi_" + identitas):
            zona = st.selectbox("Nomor zona", hasil["Zone"].tolist(), format_func=lambda z: f"Zona {z}: {hasil.loc[hasil['Zone']==z, 'Top'].iloc[0]:.2f}–{hasil.loc[hasil['Zone']==z, 'Bottom'].iloc[0]:.2f} m")
            pola = st.selectbox("Elektrofasies baru", POLA)
            alasan = st.text_input("Alasan koreksi")
            simpan = st.form_submit_button("Simpan koreksi")
        if simpan:
            try:
                geolog.koreksi(zona, pola, alasan)
                st.success("Koreksi tersimpan dalam sesi. Unduh hasil agar tersimpan permanen.")
            except ValueError as e:
                st.error(str(e))
    with tab1:
        st.subheader("Visualisasi enam kolom")
        top, bottom = st.slider("Rentang kedalaman tampilan (m)",
                                min_value=float(geolog.depth_start), max_value=float(geolog.depth_end),
                                value=(float(geolog.depth_start), float(geolog.depth_end)),
                                step=0.1, format="%.2f", key="depth_" + identitas)
        fig = None
        if bottom > top:
            fig = buat_grafik(geolog, top, bottom)
            st.pyplot(fig, use_container_width=True)
        else:
            st.warning("Pilih rentang dengan ketebalan lebih dari nol.")
        st.caption("Pengaturan rentang hanya mengubah tampilan, bukan hasil segmentasi seluruh sumur. Indikasi litologi berbasis IGR belum membuktikan jenis batuan.")
    with tab2:
        st.subheader("Hasil interpretasi per zona")
        st.dataframe(hasil.round(3), use_container_width=True, hide_index=True)
        st.subheader("Distribusi elektrofasies")
        ringkasan = geolog.ringkasan()
        st.dataframe(ringkasan, use_container_width=True)
        st.bar_chart(ringkasan["Total_Ketebalan"])
        st.caption("Distribusi berdasarkan ketebalan zona; hasil tetap berupa kandidat interpretasi kecuali telah dikoreksi pengguna.")
    with tab4:
        st.write("Excel dan CSV mencakup seluruh rentang analisis; PNG mengikuti rentang tampilan yang dipilih.")
        st.download_button(
            "Download seluruh hasil (Excel .xlsx)",
            excel_bytes(hasil, geolog.data_analysis, ringkasan),
            "GeoLog_Hasil_Analisis.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
        st.download_button("Download hasil interpretasi (CSV)", csv_bytes(hasil), "Hasil_Interpretasi.csv", "text/csv")
        st.download_button("Download data well log (CSV)", csv_bytes(geolog.data_analysis), "Data_Well_Log.csv", "text/csv")
        st.download_button("Download ringkasan (CSV)", csv_bytes(ringkasan, index=True), "Ringkasan_Elektrofasies.csv", "text/csv")
        if fig is not None:
            buffer = io.BytesIO()
            fig.savefig(buffer, format="png", dpi=200, bbox_inches="tight")
            st.download_button("Download visualisasi (PNG)", buffer.getvalue(), "Visualisasi_GeoLog.png", "image/png")
            plt.close(fig)
    st.warning("GeoLog adalah prototipe interpretasi semiotomatis. Ambang segmentasi dan klasifikasi masih percobaan; skor 100 bukan jaminan kebenaran geologi. Validasi independen masih diperlukan.")


if __name__ == "__main__":
    main()