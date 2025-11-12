
import io
import os
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from streamlit_folium import st_folium
import folium
from folium.plugins import MarkerCluster
import plotly.express as px

# ============== PAGE CONFIG ==============
st.set_page_config(
    page_title="Dashboard Prediksi Produksi Padi",
    page_icon="🌾",
    layout="wide"
)

st.title("Dashboard Prediksi Produksi Padi")
st.caption("Upload beberapa file data ubinan padi, tampilkan peta & grafik, lakukan prediksi produksi dengan model yang ada, dan input manual untuk prediksi cepat.")

# ============== SESSION STATE HELPERS ==============
def _init_state():
    defaults = {
        "data": None,
        "model": None,
        "feature_names": None,
        "target_name": None,
        "lat_col": None,
        "lon_col": None,
        "pred_col": "y_pred"
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ============== SIDEBAR: UPLOADS ==============
with st.sidebar:
    col1, col2 = st.columns([1, 3])  # kiri logo, kanan teks

    with col1:
        st.image(r"D:\Semester 6\Magang\prediksi_padi\logo_bps.png", width=86)

    with col2:
        st.markdown(
            """
            <div style="display: flex; align-items: center; height: 100px;">
                <h3 style="margin: 0; text-align: left;">BPS Kabupaten Cirebon</h3>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.header("📤 Upload Data & Model")
    files = st.file_uploader(
        "Upload beberapa file CSV/XLSX (data ubinan)",
        type=["csv", "xlsx", "xls"],
        accept_multiple_files=True
    )

    model_file = st.file_uploader(
        "Opsional: Upload model (.pkl) sklearn/joblib",
        type=["pkl", "joblib"]
    )

# ============== LOAD DATA ==============
def read_any(f):
    name = f.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(f)
    else:
        return pd.read_excel(f)

if files:
    dfs = []
    for f in files:
        try:
            df = read_any(f)
            df["__source_file"] = f.name
            dfs.append(df)
        except Exception as e:
            st.error(f"Gagal membaca {f.name}: {e}")
    if dfs:
        data = pd.concat(dfs, ignore_index=True)
        st.session_state["data"] = data
else:
    data = st.session_state.get("data")

# ============== LOAD / TRAIN MODEL ==============
def load_model_from_file(uploaded):
    # try joblib first
    try:
        return joblib.load(uploaded)
    except Exception:
        uploaded.seek(0)
    # fallback: load bytes then joblib from bytes
    try:
        byts = uploaded.read()
        bio = io.BytesIO(byts)
        return joblib.load(bio)
    except Exception as e:
        st.error(f"Tidak bisa memuat model: {e}")
        return None

if model_file is not None:
    st.session_state["model"] = load_model_from_file(model_file)

# ============== MAIN LAYOUT ==============
tab_data, tab_map, tab_charts, tab_model, tab_predict, tab_form = st.tabs(
    ["📄 Data", "🗺️ Peta", "📊 Grafik", "🧠 Model", "🔮 Prediksi Batch", "✍️ Prediksi Manual"]
)

with tab_data:
    st.subheader("Data Terunggah")
    if data is None:
        st.info("Belum ada data. Silakan upload minimal 1 file CSV/XLSX di sidebar.")
    else:
        st.dataframe(data.head(200), use_container_width=True)
        st.write(f"Total baris: **{len(data):,}** | Total kolom: **{data.shape[1]}**")

        # langsung set default koordinat & target
        st.session_state["lat_col"] = "r303b"
        st.session_state["lon_col"] = "r303a"
        st.session_state["target_name"] = "r701"

with tab_map:
    st.subheader("Peta Interaktif")
    if data is None:
        st.info("Upload data terlebih dahulu.")
    else:
        lat_col = st.session_state.get("lat_col")
        lon_col = st.session_state.get("lon_col")
        if not lat_col or not lon_col or lat_col not in data.columns or lon_col not in data.columns:
            st.warning("Pilih kolom latitude & longitude di tab **Data** untuk menampilkan peta.")
        else:
            map_df = data.copy()
            map_df = map_df[map_df[lat_col].notna() & map_df[lon_col].notna()]
            try:
                map_df[lat_col] = pd.to_numeric(map_df[lat_col], errors="coerce")
                map_df[lon_col] = pd.to_numeric(map_df[lon_col], errors="coerce")
                map_df = map_df.dropna(subset=[lat_col, lon_col])
            except Exception:
                pass

            if map_df.empty:
                st.info("Tidak ada baris dengan koordinat valid untuk dipetakan.")
            else:
                # Tentukan bounding box agar zoom sesuai data
                bounds = [[map_df[lat_col].min(), map_df[lon_col].min()],
                          [map_df[lat_col].max(), map_df[lon_col].max()]]
                
                # Ganti tiles agar lebih jelas (misal Carto atau Stamen Toner)
                fmap = folium.Map(location=[-6.7, 108.5],  # koordinat default Cirebon
                                  zoom_start=9,
                                  control_scale=True,
                                  tiles="CartoDB positron")
                
                mc = MarkerCluster().add_to(fmap)
                hover_cols = [c for c in map_df.columns if c not in [lat_col, lon_col]]
                hover_cols = hover_cols[:6]
                for _, r in map_df.iterrows():
                    pop_lines = [f"<b>{c}</b>: {r[c]}" for c in hover_cols]
                    popup_html = "<br>".join(pop_lines)
                    folium.CircleMarker(
                        location=[float(r[lat_col]), float(r[lon_col])],
                        radius=5,
                        fill=True,
                        color="blue",
                        fill_opacity=0.7,
                        popup=folium.Popup(popup_html, max_width=300)
                    ).add_to(mc)

                # Zoom otomatis ke batas data
                fmap.fit_bounds(bounds)

                # (Opsional) tambahkan boundary admin jika ada geojson
                # folium.GeoJson("cirebon.geojson", name="Kabupaten Cirebon").add_to(fmap)

                st_folium(fmap, height=600, use_container_width=True)

with tab_charts:
    st.subheader("Grafik")
    if data is None:
        st.info("Upload data terlebih dahulu.")
    else:
        target_col = st.session_state.get("target_name")
        num_cols = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c]) and c != target_col]

        c1, c2 = st.columns(2)
        with c1:
            col_hist = st.selectbox("Pilih kolom numerik untuk histogram", num_cols or ["(tidak ada)"])
            if col_hist != "(tidak ada)":
                fig = px.histogram(data, x=col_hist, nbins=40, title=f"Distribusi {col_hist}")
                st.plotly_chart(fig, use_container_width=True)
        with c2:
            if target_col and target_col in data.columns:
                col_feat = st.selectbox("Pilih fitur numerik untuk scatter vs target", num_cols or ["(tidak ada)"])
                if col_feat != "(tidak ada)":
                    fig2 = px.scatter(data, x=col_feat, y=target_col, trendline="ols", title=f"{col_feat} vs {target_col}")
                    st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("Pilih kolom target di tab **Data** untuk menampilkan scatter vs target.")

with tab_model:
    st.subheader("Model")
    if st.session_state.get("model") is not None:
        st.success("Model ter-load dari file unggahan.")
        # Try to infer feature names if stored
        try:
            if hasattr(st.session_state["model"], "feature_names_in_"):
                st.session_state["feature_names"] = list(st.session_state["model"].feature_names_in_)
                st.write("Fitur terdeteksi:", st.session_state["feature_names"])
        except Exception:
            pass
    else:
        st.warning("Belum ada model ter-load.")
        if st.session_state.get("data") is not None and st.session_state.get("allow_quick_train", False):
            st.markdown("### Latih Model Cepat (RandomForest)")
            data = st.session_state["data"].copy()
            target_candidates = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]
            target_name = st.selectbox("Pilih kolom target (produksi aktual)", target_candidates or ["(tak ada)"])
            if target_name != "(tak ada)":
                feature_candidates = [c for c in data.columns if c != target_name and pd.api.types.is_numeric_dtype(data[c])]
                features = st.multiselect("Pilih fitur numerik", feature_candidates, default=feature_candidates[:10])
                test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
                random_state = st.number_input("Random state", min_value=0, value=42, step=1)

                if st.button("🚀 Latih Model"):
                    try:
                        X = data[features].copy()
                        y = data[target_name].copy()
                        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
                        rf = RandomForestRegressor(
                            n_estimators=500,
                            max_depth=None,
                            min_samples_split=4,
                            min_samples_leaf=2,
                            random_state=random_state,
                            n_jobs=-1
                        )
                        rf.fit(X_train, y_train)
                        y_pred = rf.predict(X_test)
                        r2 = r2_score(y_test, y_pred)
                        mae = mean_absolute_error(y_test, y_pred)
                        rmse = mean_squared_error(y_test, y_pred, squared=False)
                        st.success(f"Model terlatih. R²={r2:.3f} | MAE={mae:.3f} | RMSE={rmse:.3f}")
                        st.session_state["model"] = rf
                        st.session_state["feature_names"] = features
                        st.session_state["target_name"] = target_name
                    except Exception as e:
                        st.error(f"Gagal melatih model: {e}")
        else:
            st.info("Upload model .pkl di sidebar **atau** aktifkan opsi latih model cepat.")

    # # Save/Download model
    # if st.session_state.get("model") is not None:
    #     if st.button("💾 Unduh Model (.pkl)"):
    #         try:
    #             bio = io.BytesIO()
    #             joblib.dump(st.session_state["model"], bio)
    #             bio.seek(0)
    #             st.download_button("Download model.pkl", bio, file_name="model_padi.pkl")
    #         except Exception as e:
    #             st.error(f"Gagal mengekspor model: {e}")

# --- Prediksi Batch ---
with tab_predict:
    st.subheader("Prediksi Batch pada Data")
    data = st.session_state.get("data")
    model = st.session_state.get("model")
    features = st.session_state.get("feature_names")
    pred_col = st.session_state.get("pred_col")

    if data is None:
        st.info("Upload data terlebih dahulu.")
    elif model is None:
        st.info("Upload/latih model terlebih dahulu di tab **Model**.")
    else:
        data = data.copy()  # jangan ubah data asli

        # --- Hitung pupuk_total dari r610_1..r610_7 ---
        pupuk_cols = [c for c in data.columns if c.startswith("r610_")]
        if pupuk_cols:
            for c in pupuk_cols:
                data[c] = pd.to_numeric(data[c], errors="coerce")
            data["pupuk_total"] = data[pupuk_cols].sum(axis=1, min_count=1)
        else:
            data["pupuk_total"] = np.nan   # biar bisa ter-drop nanti

        # --- Drop baris NaN ---
        drop_cols = ["r701", "r604", "r608", "r806b_value", "pupuk_total"]
        drop_cols = [c for c in drop_cols if c in data.columns]
        data = data.dropna(subset=drop_cols).copy()

        # --- Pilih fitur jika belum ada ---
        if not features:
            all_num = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]
            target_name = st.session_state.get("target_name")
            features = [c for c in all_num if c != target_name]
            st.session_state["feature_names"] = features
            st.caption(f"Fitur otomatis: {features}")

        missing = [f for f in features if f not in data.columns]
        if missing:
            st.error(f"Kolom fitur hilang di data: {missing}")
        else:
            if st.button("🔮 Jalankan Prediksi"):
                try:
                    X = data[features]
                    y_pred = model.predict(X)
                    data_out = data.copy()
                    data_out[pred_col] = y_pred

                    st.session_state["data_pred"] = data_out
                    st.success(f"Prediksi selesai. Kolom '{pred_col}' ditambahkan.")
                    st.write(f"Total baris prediksi: **{len(data_out)}**")
                    st.dataframe(data_out.head(200), use_container_width=True)
                except Exception as e:
                    st.error(f"Gagal melakukan prediksi: {e}")

        # Tombol unduh hasil
        if st.session_state.get("data_pred") is not None:
            out = st.session_state["data_pred"]
            excel_bytes = io.BytesIO()
            out.to_excel(excel_bytes, index=False, engine="openpyxl")
            excel_bytes.seek(0)
            st.download_button(
                "⬇️ Unduh Hasil (Excel)",
                excel_bytes,
                file_name="hasil_prediksi_padi.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

# --- Form Prediksi Manual ---
with tab_form:
    st.subheader("Form Prediksi Manual")
    model = st.session_state.get("model")
    features = st.session_state.get("feature_names")

    if model is None:
        st.info("Upload atau latih model terlebih dahulu di tab **Model**.")
    else:
        feature_labels = {
            "r604": "Luas tanam (m²)",
            "r608": "Banyaknya Benih (kg)",
            "pupuk_total": "Jumlah pupuk (kg)",
            "r806b_value": "Ketersediaan air (1, 2, 3)",
            "r303a": "Longitude",
            "r303b": "Latitude",
        }

        values = {}
        cols = st.columns(3)
        for i, f in enumerate(features):
            with cols[i % 3]:
                default_val = 0.0
                if st.session_state.get("data") is not None and f in st.session_state["data"].columns:
                    try:
                        default_val = float(st.session_state["data"][f].median())
                    except Exception:
                        pass
                label = feature_labels.get(f, f)
                values[f] = st.number_input(label, value=float(default_val))

        if st.button("✅ Prediksi Sekarang"):
            try:
                X_new = pd.DataFrame([[values.get(f, 0) for f in features]], columns=features)
                y_hat = model.predict(X_new)[0]
                st.success(f"Perkiraan produksi: **{y_hat:.4f} kg**")
                st.metric("Prediksi Produksi", f"{y_hat:,.2f} kg")
            except Exception as e:
                st.error(f"Gagal memprediksi: {e}")