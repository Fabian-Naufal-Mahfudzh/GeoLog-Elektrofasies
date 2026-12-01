"""GeoLog V2: inti pengolahan data untuk aplikasi Streamlit.
Algoritma rule-based dari main_v2.py; ambang masih bersifat percobaan.
Tidak ada input terminal atau grafik pop-up saat modul diimpor.
"""
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

POLA = ["Blocky", "Funnel", "Bell", "Symmetrical", "Serrated"]
INTERPRETASI = {
    "Blocky": "Agradasi", "Funnel": "Progradasi",
    "Bell": "Retrogradasi", "Symmetrical": "Progradasi-Retrogradasi",
    "Serrated": "Agradasi", "Uncertain": "Perlu Analisis Ulang",
    "No Data": "Data Tidak Mencukupi"
}


# MODUL 3: class, object, encapsulation, inheritance, polymorphism
class WellLog:
    def __init__(self, nama, satuan, data):
        self.nama = nama
        self.satuan = satuan
        self.__data = data.copy()

    def get_data(self):
        return self.__data.copy()

    def smoothing(self, window=7):
        return self.__data.rolling(window=window, center=True).mean()

    def ringkasan(self):
        return self.__data.describe()


class GammaRayLog(WellLog):
    def __init__(self, data):
        super().__init__("Gamma Ray", "API", data)

    def ringkasan(self):
        return {"Log": self.nama, "Mean GR (API)": self.get_data().mean()}

    def hitung_igr(self):
        gr = self.get_data()
        gr_min, gr_max = gr.quantile([0.05, 0.95])
        if not np.isfinite(gr_min) or gr_max <= gr_min:
            raise ValueError("Nilai acuan GR tidak valid.")
        return ((gr - gr_min) / (gr_max - gr_min)).clip(0, 1)


class DensityLog(WellLog):
    def __init__(self, data):
        super().__init__("Density", "g/cm3", data)

    def ringkasan(self):
        return {"Log": self.nama, "Median RHOB (g/cm3)": self.get_data().median()}


# MODUL 1 dan 4: fungsi, percabangan, komputasi numerik

def klasifikasi_litologi(igr):
    if pd.isna(igr):
        return "No Data"
    if igr < 0.35:
        return "Sandstone"
    if igr <= 0.65:
        return "Shaly Sandstone"
    return "Shale"


def ciri_kurva(zona, untuk_skor=False):
    valid = zona["GR_Smooth"].dropna()
    if len(valid) < 12:
        return None
    if untuk_skor and len(valid) / len(zona) < 0.8:
        return None
    if zona["GR_Smooth"].loc[valid.index[0]:valid.index[-1]].isna().any():
        return None
    gr = valid.values
    depth = zona.loc[valid.index, "DEPTH"].values
    slope = np.polyfit(depth, gr, 1)[0]
    trend = slope * (depth[-1] - depth[0])
    std = zona["GR"].std()
    r2 = np.corrcoef(depth, gr)[0, 1] ** 2 if np.std(gr) > 0 else 0
    atas, tengah, bawah = [np.median(x) for x in np.array_split(gr, 3)]
    peaks, _ = find_peaks(gr, prominence=5)
    valleys, _ = find_peaks(-gr, prominence=5)
    return trend, std, r2, atas, tengah, bawah, len(peaks), len(valleys)


def klasifikasi_elektrofasies(zona):
    if zona["GR_Smooth"].count() < 12:
        return "No Data"
    ciri = ciri_kurva(zona)
    if ciri is None:
        return "Uncertain"
    trend, std, r2, atas, tengah, bawah, p, v = ciri
    if abs(trend) <= 5 and std <= 5:
        return "Blocky"
    elif atas - tengah >= 8 and bawah - tengah >= 8 and r2 < 0.55:
        return "Symmetrical"
    elif trend >= 8 and r2 >= 0.55 and atas < tengah < bawah:
        return "Funnel"
    elif trend <= -8 and r2 >= 0.55 and atas > tengah > bawah:
        return "Bell"
    elif p >= 2 and v >= 2 and r2 < 0.35 and abs(trend) <= 10:
        return "Serrated"
    return "Uncertain"


def normalisasi(nilai):
    return np.clip(nilai, 0, 1)


def hitung_skor(zona):
    ciri = ciri_kurva(zona, untuk_skor=True)
    if ciri is None:
        return None
    trend, std, r2, atas, tengah, bawah, p, v = ciri
    # Rumus dan bobot sama seperti V2; bukan probabilitas akurasi.
    return {
        "Blocky": np.mean([5 / max(abs(trend), 5), 5 / max(std, 5)]),
        "Funnel": np.mean([normalisasi(trend / 8), normalisasi(r2 / 0.55),
                           normalisasi((tengah - atas) / 4), normalisasi((bawah - tengah) / 4)]),
        "Bell": np.mean([normalisasi(-trend / 8), normalisasi(r2 / 0.55),
                         normalisasi((atas - tengah) / 4), normalisasi((tengah - bawah) / 4)]),
        "Symmetrical": np.mean([normalisasi((atas - tengah) / 8),
                                normalisasi((bawah - tengah) / 8), normalisasi((0.65 - r2) / 0.3)]),
        "Serrated": np.mean([normalisasi(p / 2), normalisasi(v / 2),
                             normalisasi((0.65 - r2) / 0.3), 10 / max(abs(trend), 10)])
    }


class GeoLogAnalyzer:
    def __init__(self, data, nama_sumur="Well"):
        self.nama_sumur = nama_sumur
        data = data.copy()
        data.columns = data.columns.str.upper()
        if not {"DEPTH", "GR", "RHOB"}.issubset(data.columns):
            raise ValueError("File harus memiliki DEPTH, GR, dan RHOB.")
        self.data_log = data[["DEPTH", "GR", "RHOB"]].replace(-999.25, np.nan)
        self.data_log = self.data_log.replace([np.inf, -np.inf], np.nan)
        self.data_log = self.data_log.dropna(subset=["DEPTH"]).sort_values("DEPTH")
        if self.data_log["DEPTH"].duplicated().any():
            raise ValueError("Kedalaman duplikat harus diperiksa terlebih dahulu.")
        valid = self.data_log.dropna(subset=["GR", "RHOB"])
        if len(valid) < 12:
            raise ValueError("Sampel GR dan RHOB bersamaan tidak mencukupi.")
        self.depth_start = valid["DEPTH"].min()
        self.depth_end = valid["DEPTH"].max()
        self.jumlah_valid = len(valid)
        self.data_analysis = self.data_log[
            self.data_log["DEPTH"].between(self.depth_start, self.depth_end)
        ].copy().reset_index(drop=True)
        # Data berpasangan: GR dan RHOB wajib valid di setiap sampel.
        self.valid_pair = self.data_analysis[["GR", "RHOB"]].notna().all(axis=1)
        self.data_analysis["GR_RHOB_Valid"] = self.valid_pair
        self.gr_log = GammaRayLog(self.data_analysis["GR"])
        self.rhob_log = DensityLog(self.data_analysis["RHOB"])
        self.df_segmentasi = None
        self.daftar_window = [5, 7, 9, 11, 15]

    @classmethod
    def baca_las(cls, sumber):
        import lasio  # tambahan khusus LAS, seperti pada V2
        las = lasio.read(sumber)
        data = las.df().reset_index()
        # Kolom pertama LAS adalah indeks kedalaman.
        data = data.rename(columns={data.columns[0]: "DEPTH"})
        nama = str(las.well["WELL"].value) if "WELL" in las.well else "Well"
        # Versi ini menggunakan m, API dan g/cm3 seperti dataset awal.
        unit_depth = las.curves[0].unit.strip().upper()
        if unit_depth not in ("M", "METRE", "METER", "METERS", "METRES"):
            raise ValueError("Versi ini memerlukan kedalaman dalam meter.")
        return cls(data, nama)

    def pengolahan(self):
        data = self.data_analysis
        data["GR_Smooth"] = self.gr_log.smoothing(7)
        data["RHOB_Smooth"] = self.rhob_log.smoothing(7)
        data["IGR"] = self.gr_log.hitung_igr()
        data["Lithology"] = data["IGR"].apply(klasifikasi_litologi)

    def segmentasi_adaptif(self):
        data = self.data_analysis
        step = data["DEPTH"].diff().median()
        if not np.isfinite(step) or step <= 0:
            raise ValueError("Sampling kedalaman tidak valid.")
        n = max(2, int(round(2 / step)))
        min_interval = 5
        # Smoothing khusus analisis tidak melewati celah salah satu log.
        gr = data["GR"].where(self.valid_pair).rolling(7, center=True).mean()
        rhob = data["RHOB"].where(self.valid_pair).rolling(7, center=True).mean()
        # Batas wajib pada transisi data valid/tidak valid (titik tengah sampel).
        pindah = self.valid_pair.ne(self.valid_pair.shift(fill_value=True))
        tengah = (data["DEPTH"] + data["DEPTH"].shift()) / 2
        batas_data = tengah[pindah].dropna().tolist()
        delta_gr = abs(gr.iloc[::-1].rolling(n).median().iloc[::-1] - gr.shift(1).rolling(n).median())
        delta_rhob = abs(rhob.iloc[::-1].rolling(n).median().iloc[::-1] - rhob.shift(1).rolling(n).median())
        skor = np.maximum(delta_gr / 15, np.minimum(delta_gr / 8, delta_rhob.fillna(0) / 0.08)).fillna(0)
        skor.loc[(data["DEPTH"] < self.depth_start + min_interval) |
                 (data["DEPTH"] > self.depth_end - min_interval)] = 0
        puncak, _ = find_peaks(skor.values, height=1,
                               distance=max(1, int(np.ceil(min_interval / step))))
        batas_adaptif = [d for d in data["DEPTH"].iloc[puncak].tolist()
                          if all(abs(d - b) >= min_interval for b in batas_data)]
        self.batas = sorted(set([self.depth_start] + batas_adaptif + batas_data + [self.depth_end]))

    def ambil_zona(self, i):
        top, bottom = self.batas[i:i + 2]
        depth = self.data_analysis["DEPTH"]
        akhir = depth <= bottom if i == len(self.batas) - 2 else depth < bottom
        return self.data_analysis[(depth >= top) & akhir].copy()

    def analisis(self):
        self.pengolahan()
        self.segmentasi_adaptif()
        gr_pasangan = self.data_analysis["GR"].where(self.valid_pair)
        self.hasil_smoothing = {w: gr_pasangan.rolling(w, center=True).mean()
                                for w in self.daftar_window}
        hasil = []
        for i in range(len(self.batas) - 1):
            top, bottom = self.batas[i:i + 2]
            zona = self.ambil_zona(i)
            valid = zona["GR_RHOB_Valid"]
            if zona.empty or not valid.all():
                hasil.append({
                    "Zone": i + 1, "Top": top, "Bottom": bottom, "Thickness": bottom - top,
                    "Mean GR": zona["GR"].mean(), "Median RHOB": zona["RHOB"].median(),
                    "Electrofacies": "No Data", "Interpretation": INTERPRETASI["No Data"],
                    "Reanalysis": "No Data", "Reanalysis Status": "Missing GR/RHOB", "Window Agreement": "-",
                    "New Interpretation": INTERPRETASI["No Data"], "Recommendation": "No Data",
                    "Alternative": "-", "Confidence Score": np.nan, "Score Margin": np.nan,
                    "Confidence Level": "Data Tidak Mencukupi", "Recommended Interpretation": INTERPRETASI["No Data"],
                    "Final Electrofacies": "No Data", "Final Interpretation": INTERPRETASI["No Data"],
                    "Correction Status": "Missing GR/RHOB", "Correction Note": "",
                    "Valid GR+RHOB Samples": int(valid.sum()), "Total Samples": len(zona)
                })
                continue
            zona["GR_Smooth"] = self.hasil_smoothing[7].loc[zona.index]
            awal = klasifikasi_elektrofasies(zona)
            ulang, status, dukungan = awal, "Original", "-"
            daftar_hasil, daftar_skor = [], []
            for w in self.daftar_window:
                zona["GR_Smooth"] = self.hasil_smoothing[w].loc[zona.index]
                daftar_hasil.append(klasifikasi_elektrofasies(zona))
                skor = hitung_skor(zona)
                if skor is not None:
                    daftar_skor.append(skor)
            if awal == "Uncertain":
                terbaik = max(POLA, key=daftar_hasil.count)
                jumlah = daftar_hasil.count(terbaik)
                dukungan = str(jumlah) + "/5"
                if jumlah >= 3:
                    ulang, status = terbaik, "Reanalysis Candidate"
                else:
                    status = "Low Consistency"
            if len(daftar_skor) < 3:
                rekomendasi, alternatif = "No Data", "-"
                nilai, selisih, level = np.nan, np.nan, "Data Tidak Mencukupi"
            else:
                skor_akhir = {p: np.mean([s[p] for s in daftar_skor]) * 100 for p in POLA}
                urutan = sorted(skor_akhir, key=skor_akhir.get, reverse=True)
                rekomendasi, alternatif = urutan[:2]
                nilai = skor_akhir[rekomendasi]
                selisih = nilai - skor_akhir[alternatif]
                if nilai < 50:
                    level = "Sangat Rendah"
                elif selisih < 10:
                    level = "Ambigu"
                elif rekomendasi != ulang:
                    level = "Kandidat Sementara"
                elif nilai >= 85:
                    level = "Tinggi"
                elif nilai >= 70:
                    level = "Sedang"
                else:
                    level = "Rendah"
            final = rekomendasi if pd.isna(nilai) or nilai >= 50 else "Uncertain"
            interpretasi_rekomendasi = INTERPRETASI[rekomendasi] if final != "Uncertain" else "Belum Dapat Ditentukan"
            hasil.append({
                "Zone": i + 1, "Top": top, "Bottom": bottom, "Thickness": bottom - top,
                "Mean GR": zona["GR"].mean(), "Median RHOB": zona["RHOB"].median(),
                "Electrofacies": awal, "Interpretation": INTERPRETASI[awal],
                "Reanalysis": ulang, "Reanalysis Status": status, "Window Agreement": dukungan,
                "New Interpretation": INTERPRETASI[ulang], "Recommendation": rekomendasi,
                "Alternative": alternatif, "Confidence Score": nilai, "Score Margin": selisih,
                "Confidence Level": level, "Recommended Interpretation": interpretasi_rekomendasi,
                "Final Electrofacies": final, "Final Interpretation": interpretasi_rekomendasi,
                "Correction Status": "Automatic Candidate", "Correction Note": "",
                "Valid GR+RHOB Samples": int(valid.sum()), "Total Samples": len(zona)
            })
        self.df_segmentasi = pd.DataFrame(hasil)
        return self.df_segmentasi

    def koreksi(self, nomor_zona, pola_baru, alasan):
        if self.df_segmentasi is None:
            raise ValueError("Jalankan analisis terlebih dahulu.")
        if pola_baru not in POLA or not alasan.strip():
            raise ValueError("Pola atau alasan koreksi tidak valid.")
        kondisi = self.df_segmentasi["Zone"] == nomor_zona
        if not kondisi.any():
            raise ValueError("Zona tidak ditemukan.")
        if (self.df_segmentasi.loc[kondisi, "Recommendation"] == "No Data").any():
            raise ValueError("Zona No Data tidak dapat dikoreksi menjadi elektrofasies: data GR/RHOB tidak mencukupi.")
        self.df_segmentasi.loc[kondisi, "Final Electrofacies"] = pola_baru
        self.df_segmentasi.loc[kondisi, "Final Interpretation"] = INTERPRETASI[pola_baru]
        self.df_segmentasi.loc[kondisi, "Correction Status"] = "Manually Corrected"
        self.df_segmentasi.loc[kondisi, "Correction Note"] = alasan

    def ringkasan(self):
        if self.df_segmentasi is None:
            raise ValueError("Jalankan analisis terlebih dahulu.")
        tabel = self.df_segmentasi.groupby("Final Electrofacies").agg(
            Jumlah_Zona=("Zone", "count"), Total_Ketebalan=("Thickness", "sum"))
        tabel["Persentase_Ketebalan"] = tabel["Total_Ketebalan"] / tabel["Total_Ketebalan"].sum() * 100
        return tabel.round(3)


# Uji OOP dari terminal. Blok ini tidak berjalan saat diimpor app.py.
if __name__ == "__main__":
    geolog = GeoLogAnalyzer.baca_las("data/Poeppels Corner 1.las")
    print("Nama sumur:", geolog.nama_sumur)
    print("Kedalaman analisis:", geolog.depth_start, "-", geolog.depth_end, "m")
    print("Sampel GR dan RHOB bersamaan:", geolog.jumlah_valid)
    for log in [geolog.gr_log, geolog.rhob_log]:
        print(log.ringkasan())
    hasil = geolog.analisis()
    print("\nTotal zona:", len(hasil))
    print("Uncertain awal:", (hasil["Electrofacies"] == "Uncertain").sum())
    print("Uncertain setelah analisis ulang:", (hasil["Reanalysis"] == "Uncertain").sum())
    print("\nRINGKASAN ELEKTROFASIES:")
    print(geolog.ringkasan())
    print("\nIMPLEMENTASI OOP BERHASIL!")
