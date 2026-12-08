from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Telco Churn Prediction",
    page_icon=":material/analytics:",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "churn_model.pkl"
SCALER_PATH = BASE_DIR / "model" / "scaler.pkl"
COLUMNS_PATH = BASE_DIR / "model" / "model_columns.pkl"
LOG_PATH = BASE_DIR / "monitoring" / "predictions.csv"

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
INTERNET_FEATURE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

FIELD_TO_WIDGET_KEY = {
    "gender": "gender",
    "SeniorCitizen": "senior",
    "Partner": "partner",
    "Dependents": "dependents",
    "tenure": "tenure",
    "PhoneService": "phoneservice",
    "MultipleLines": "multiplelines",
    "InternetService": "internetservice",
    "OnlineSecurity": "onlinesecurity",
    "OnlineBackup": "onlinebackup",
    "DeviceProtection": "deviceprotection",
    "TechSupport": "techsupport",
    "StreamingTV": "streamingtv",
    "StreamingMovies": "streamingmovies",
    "Contract": "contract",
    "PaperlessBilling": "paperless",
    "PaymentMethod": "payment",
    "MonthlyCharges": "monthly",
    "TotalCharges": "totalcharges",
}

LOW_RISK_TEMPLATE = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 60,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
    "MonthlyCharges": 55.0,
    "TotalCharges": 3300.0,
}

HIGH_RISK_TEMPLATE = {
    "gender": "Female",
    "SeniorCitizen": 1,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.1,
    "TotalCharges": 95.1,
}


@st.cache_resource
def load_artifacts():
    if not all(p.exists() for p in [MODEL_PATH, SCALER_PATH, COLUMNS_PATH]):
        return None, None, None
    loaded_model = joblib.load(MODEL_PATH)
    loaded_scaler = joblib.load(SCALER_PATH)
    loaded_columns = joblib.load(COLUMNS_PATH)
    return loaded_model, loaded_scaler, loaded_columns


def validate_input(input_dict: dict) -> list[str]:
    errors: list[str] = []
    if input_dict["PhoneService"] == "No" and input_dict["MultipleLines"] != "No phone service":
        errors.append(
            "Jika **Phone Service** = `No`, maka **Multiple Lines** harus bernilai `No phone service`."
        )
    elif input_dict["PhoneService"] == "Yes" and input_dict["MultipleLines"] == "No phone service":
        errors.append(
            "Jika **Phone Service** = `Yes`, maka **Multiple Lines** tidak boleh bernilai `No phone service`."
        )

    if input_dict["InternetService"] == "No":
        invalid = [c for c in INTERNET_FEATURE_COLS if input_dict[c] != "No internet service"]
        if invalid:
            errors.append(
                f"Jika **Internet Service** = `No`, maka {', '.join(invalid)} harus bernilai `No internet service`."
            )
    else:
        invalid = [c for c in INTERNET_FEATURE_COLS if input_dict[c] == "No internet service"]
        if invalid:
            errors.append(
                f"Jika **Internet Service** = `{input_dict['InternetService']}`, maka {', '.join(invalid)} "
                "tidak boleh bernilai `No internet service`."
            )
    return errors


def preprocess_dataframe(df_input: pd.DataFrame, scaler, model_columns: list[str]) -> pd.DataFrame:
    # Do not pass drop_first=True on small/single-row inputs, otherwise categories present are dropped.
    df_proc = pd.get_dummies(df_input, drop_first=False)
    df_proc = df_proc.reindex(columns=model_columns, fill_value=0)
    df_proc[NUM_COLS] = scaler.transform(df_proc[NUM_COLS])
    return df_proc


def predict_dataframe(df_input: pd.DataFrame, model, scaler, model_columns: list[str]) -> tuple[list[str], np.ndarray]:
    df_proc = preprocess_dataframe(df_input, scaler, model_columns)
    raw_preds = model.predict(df_proc)

    classes = list(getattr(model, "classes_", [0, 1]))
    pos_idx = classes.index(1) if 1 in classes else (classes.index("Yes") if "Yes" in classes else 1)
    probas = model.predict_proba(df_proc)[:, pos_idx].astype(float)

    pred_labels = ["Yes" if str(p).strip() in {"1", "Yes", "True"} else "No" for p in raw_preds]
    return pred_labels, probas


def generate_synthetic_customers(n: int, profile: str = "Campuran (Realistis)") -> pd.DataFrame:
    rng = np.random.default_rng()
    rows: list[dict] = []

    for _ in range(n):
        if profile == "Dominan Risiko Tinggi":
            senior = int(rng.choice([0, 1], p=[0.6, 0.4]))
            partner = str(rng.choice(["Yes", "No"], p=[0.25, 0.75]))
            dependents = str(rng.choice(["Yes", "No"], p=[0.15, 0.85]))
            tenure = int(rng.integers(1, 13))
            phone = "Yes"
            multiple = str(rng.choice(["Yes", "No"], p=[0.55, 0.45]))
            internet = str(rng.choice(["Fiber optic", "DSL"], p=[0.85, 0.15]))
            contract = str(rng.choice(["Month-to-month", "One year"], p=[0.9, 0.1]))
            paperless = str(rng.choice(["Yes", "No"], p=[0.85, 0.15]))
            payment = str(
                rng.choice(
                    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                    p=[0.7, 0.15, 0.08, 0.07],
                )
            )
            monthly = float(np.round(rng.uniform(75.0, 115.0), 2))
            internet_opt_probs = [0.15, 0.85]
        elif profile == "Dominan Risiko Rendah":
            senior = int(rng.choice([0, 1], p=[0.9, 0.1]))
            partner = str(rng.choice(["Yes", "No"], p=[0.75, 0.25]))
            dependents = str(rng.choice(["Yes", "No"], p=[0.6, 0.4]))
            tenure = int(rng.integers(36, 73))
            phone = str(rng.choice(["Yes", "No"], p=[0.9, 0.1]))
            multiple = str(rng.choice(["Yes", "No"])) if phone == "Yes" else "No phone service"
            internet = str(rng.choice(["DSL", "No", "Fiber optic"], p=[0.5, 0.35, 0.15]))
            contract = str(rng.choice(["Two year", "One year"], p=[0.75, 0.25]))
            paperless = str(rng.choice(["Yes", "No"], p=[0.3, 0.7]))
            payment = str(
                rng.choice(
                    ["Bank transfer (automatic)", "Credit card (automatic)", "Mailed check", "Electronic check"],
                    p=[0.4, 0.4, 0.15, 0.05],
                )
            )
            monthly = float(np.round(rng.uniform(20.0, 45.0) if internet == "No" else rng.uniform(40.0, 75.0), 2))
            internet_opt_probs = [0.8, 0.2]
        else:
            senior = int(rng.choice([0, 1], p=[0.84, 0.16]))
            partner = str(rng.choice(["Yes", "No"]))
            dependents = str(rng.choice(["Yes", "No"], p=[0.3, 0.7]))
            tenure = int(rng.integers(0, 73))
            phone = str(rng.choice(["Yes", "No"], p=[0.9, 0.1]))
            multiple = str(rng.choice(["Yes", "No"])) if phone == "Yes" else "No phone service"
            internet = str(rng.choice(["DSL", "Fiber optic", "No"], p=[0.35, 0.43, 0.22]))
            contract = str(rng.choice(["Month-to-month", "One year", "Two year"], p=[0.55, 0.21, 0.24]))
            paperless = str(rng.choice(["Yes", "No"], p=[0.6, 0.4]))
            payment = str(
                rng.choice(
                    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                    p=[0.34, 0.23, 0.22, 0.21],
                )
            )
            if internet == "No":
                monthly = float(np.round(rng.uniform(19.0, 26.0), 2))
            elif internet == "DSL":
                monthly = float(np.round(rng.uniform(40.0, 80.0), 2))
            else:
                monthly = float(np.round(rng.uniform(70.0, 115.0), 2))
            internet_opt_probs = [0.4, 0.6]

        row = {
            "gender": str(rng.choice(["Male", "Female"])),
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
        }
        for col in INTERNET_FEATURE_COLS:
            if internet == "No":
                row[col] = "No internet service"
            else:
                row[col] = str(rng.choice(["Yes", "No"], p=internet_opt_probs))

        row["Contract"] = contract
        row["PaperlessBilling"] = paperless
        row["PaymentMethod"] = payment
        row["MonthlyCharges"] = monthly
        row["TotalCharges"] = float(np.round(max(monthly, tenure * monthly), 2))
        rows.append(row)

    return pd.DataFrame(rows)


def apply_customer_to_state(customer: dict, notice: str) -> None:
    for field, key in FIELD_TO_WIDGET_KEY.items():
        st.session_state[key] = customer[field]
    st.session_state["template_notice"] = notice


def apply_random_customer() -> None:
    customer = generate_synthetic_customers(1, profile="Campuran (Realistis)").iloc[0].to_dict()
    customer["SeniorCitizen"] = int(customer["SeniorCitizen"])
    customer["tenure"] = int(customer["tenure"])
    customer["MonthlyCharges"] = float(customer["MonthlyCharges"])
    customer["TotalCharges"] = float(customer["TotalCharges"])
    apply_customer_to_state(
        customer,
        "Data pelanggan acak yang konsisten berhasil diisikan ke form.",
    )


def append_predictions_to_log(entries_df: pd.DataFrame) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LOG_PATH.exists() and LOG_PATH.stat().st_size > 0:
        existing_df = pd.read_csv(LOG_PATH)
        combined_df = pd.concat([existing_df, entries_df], ignore_index=True)
    else:
        combined_df = entries_df
    combined_df.to_csv(LOG_PATH, index=False)


def normalize_prediction_label(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .replace(
            {
                "0": "Tidak Churn",
                "0.0": "Tidak Churn",
                "No": "Tidak Churn",
                "1": "Churn",
                "1.0": "Churn",
                "Yes": "Churn",
            }
        )
    )


model, scaler, model_columns = load_artifacts()

st.sidebar.title("Telco Churn System")
menu = st.sidebar.radio(
    "Navigasi",
    ["Beranda", "Prediksi Churn", "Monitoring", "Tentang"],
    key="nav_menu",
)

st.title("Sistem Prediksi Churn Pelanggan Telekomunikasi")

if menu == "Beranda":
    st.markdown(
        """
        Selamat datang di **Sistem Prediksi Churn Pelanggan Telekomunikasi**.

        Sistem ini membantu perusahaan telekomunikasi mengidentifikasi pelanggan yang berpotensi berhenti berlangganan (churn),
        sehingga tim retensi dapat memberikan penawaran khusus sebelum pelanggan pergi.

        ### Fitur Utama
        - **Prediksi Churn**: Tersedia prediksi individu (lengkap dengan template risiko rendah, risiko tinggi, dan generator data acak) serta **Generate Prediksi Batch** untuk banyak pelanggan sekaligus.
        - **Monitoring**: Lihat riwayat prediksi dan distribusi hasil prediksi harian.
        - **Tentang**: Informasi model, batasan, dan etika.

        ### Anggota Kelompok (4 orang)
        - **Fathurrahman Pahmiputra**: Problem Statement & Data Collecting
        - **M.Anis Fathin**: EDA & Preprocessing
        - **Aqila Ruqayyah**: Model Training (Baseline + Utama)
        - **Fadhlurrahman Alaudin**: Evaluasi, Analisis Kesalahan, Deployment & Monitoring
        """
    )

elif menu == "Prediksi Churn":
    st.header("Prediksi & Generator Churn Pelanggan")

    if model is None or scaler is None or model_columns is None:
        st.error(
            "Model belum tersedia. Pastikan folder `model/` berisi `churn_model.pkl`, "
            "`scaler.pkl`, dan `model_columns.pkl`."
        )
        st.stop()

    tab_individu, tab_batch = st.tabs(["Prediksi Individu & Template", "Generate Prediksi Batch"])

    with tab_individu:
        st.caption("Pilih template cepat atau isi data pelanggan secara manual, lalu klik **Prediksi Churn**.")
        with st.container(horizontal=True):
            st.button(
                "Template Risiko Rendah",
                key="btn_tpl_low",
                icon=":material/verified_user:",
                on_click=apply_customer_to_state,
                args=(
                    LOW_RISK_TEMPLATE,
                    "Template **Risiko Rendah** (kontrak 2 tahun, tenure 60 bulan, layanan lengkap) diisikan ke form.",
                ),
            )
            st.button(
                "Template Risiko Tinggi",
                key="btn_tpl_high",
                icon=":material/warning:",
                on_click=apply_customer_to_state,
                args=(
                    HIGH_RISK_TEMPLATE,
                    "Template **Risiko Tinggi** (kontrak bulanan, tenure 1 bulan, Fiber optic, Electronic check) diisikan ke form.",
                ),
            )
            st.button(
                "Generate Data Acak",
                key="btn_tpl_random",
                icon=":material/shuffle:",
                on_click=apply_random_customer,
            )

        if st.session_state.get("template_notice"):
            st.info(st.session_state.pop("template_notice"))

        with st.form("churn_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                gender = st.selectbox("Jenis Kelamin", ["Male", "Female"], key="gender")
                senior = st.selectbox(
                    "Senior Citizen",
                    [0, 1],
                    format_func=lambda x: "Ya" if x == 1 else "Tidak",
                    key="senior",
                )
                partner = st.selectbox("Partner", ["Yes", "No"], key="partner")
                dependents = st.selectbox("Dependents", ["Yes", "No"], key="dependents")
                tenure = st.number_input("Tenure (bulan)", min_value=0, max_value=72, value=12, key="tenure")
                phoneservice = st.selectbox("Phone Service", ["Yes", "No"], key="phoneservice")

            with col2:
                multiplelines = st.selectbox(
                    "Multiple Lines",
                    ["Yes", "No", "No phone service"],
                    key="multiplelines",
                )
                internetservice = st.selectbox(
                    "Internet Service",
                    ["DSL", "Fiber optic", "No"],
                    key="internetservice",
                )
                onlinesecurity = st.selectbox(
                    "Online Security",
                    ["Yes", "No", "No internet service"],
                    key="onlinesecurity",
                )
                onlinebackup = st.selectbox(
                    "Online Backup",
                    ["Yes", "No", "No internet service"],
                    key="onlinebackup",
                )
                deviceprotection = st.selectbox(
                    "Device Protection",
                    ["Yes", "No", "No internet service"],
                    key="deviceprotection",
                )

            with col3:
                techsupport = st.selectbox(
                    "Tech Support",
                    ["Yes", "No", "No internet service"],
                    key="techsupport",
                )
                streamingtv = st.selectbox(
                    "Streaming TV",
                    ["Yes", "No", "No internet service"],
                    key="streamingtv",
                )
                streamingmovies = st.selectbox(
                    "Streaming Movies",
                    ["Yes", "No", "No internet service"],
                    key="streamingmovies",
                )
                contract = st.selectbox(
                    "Contract",
                    ["Month-to-month", "One year", "Two year"],
                    key="contract",
                )
                paperless = st.selectbox("Paperless Billing", ["Yes", "No"], key="paperless")
                payment = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ],
                    key="payment",
                )
                monthly = st.number_input(
                    "Monthly Charges ($)",
                    min_value=0.0,
                    max_value=200.0,
                    value=70.0,
                    key="monthly",
                )
                totalcharges = st.number_input(
                    "Total Charges ($)",
                    min_value=0.0,
                    max_value=20000.0,
                    value=840.0,
                    key="totalcharges",
                )

            submitted = st.form_submit_button("Prediksi Churn", type="primary")

        if submitted:
            input_dict = {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phoneservice,
                "MultipleLines": multiplelines,
                "InternetService": internetservice,
                "OnlineSecurity": onlinesecurity,
                "OnlineBackup": onlinebackup,
                "DeviceProtection": deviceprotection,
                "TechSupport": techsupport,
                "StreamingTV": streamingtv,
                "StreamingMovies": streamingmovies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment,
                "MonthlyCharges": monthly,
                "TotalCharges": totalcharges,
            }
            validation_errors = validate_input(input_dict)
            if validation_errors:
                st.error(
                    "Input tidak valid/tidak konsisten sehingga prediksi tidak dijalankan:\n- "
                    + "\n- ".join(validation_errors),
                    icon=":material/error:",
                )
                st.stop()

            df_input = pd.DataFrame([input_dict])
            pred_labels, probas = predict_dataframe(df_input, model, scaler, model_columns)
            pred_label = pred_labels[0]
            proba = float(probas[0])

            log_df = pd.DataFrame(
                [
                    {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        **input_dict,
                        "prediction": pred_label,
                        "probability": round(proba, 4),
                    }
                ]
            )
            append_predictions_to_log(log_df)

            st.subheader("Hasil Prediksi")
            if pred_label == "Yes":
                st.error(
                    f"Pelanggan diprediksi **CHURN** (Probabilitas: {proba:.2%})",
                    icon=":material/warning:",
                )
                st.markdown(
                    "**Rekomendasi:** Segera hubungi pelanggan dengan penawaran retensi "
                    "(diskon, upgrade paket, atau hadiah loyalitas)."
                )
            else:
                st.success(
                    f"Pelanggan diprediksi **TIDAK CHURN** (Probabilitas churn: {proba:.2%})",
                    icon=":material/check_circle:",
                )
                st.markdown(
                    "**Rekomendasi:** Pertahankan layanan baik dan beri program loyalitas rutin."
                )

            with st.expander("Lihat detail input"):
                st.dataframe(df_input, alt="Detail input data pelanggan yang diprediksi", hide_index=True)

    with tab_batch:
        st.caption(
            "Generate simulasi data pelanggan secara massal sekaligus menghitung prediksi churn dan probabilitasnya."
        )
        with st.form("batch_generate_form"):
            n_samples = st.slider(
                "Jumlah pelanggan yang di-generate",
                min_value=5,
                max_value=100,
                value=20,
                step=5,
                key="batch_n",
            )
            profile = st.segmented_control(
                "Profil pelanggan",
                ["Campuran (Realistis)", "Dominan Risiko Tinggi", "Dominan Risiko Rendah"],
                default="Campuran (Realistis)",
                required=True,
                key="batch_profile",
            )
            save_to_log = st.checkbox(
                "Simpan hasil generate ke log Monitoring",
                value=False,
                key="batch_save_log",
            )
            batch_submitted = st.form_submit_button(
                "Generate & Prediksi Batch",
                type="primary",
                icon=":material/auto_awesome:",
            )

        if batch_submitted:
            df_batch = generate_synthetic_customers(n_samples, profile=profile)
            pred_labels, probas = predict_dataframe(df_batch, model, scaler, model_columns)

            result_df = df_batch.copy()
            result_df.insert(0, "timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            result_df["prediction"] = pred_labels
            result_df["probability"] = np.round(probas, 4)

            st.session_state["batch_result_df"] = result_df
            if save_to_log:
                append_predictions_to_log(result_df)
                st.session_state["batch_saved_notice"] = f"{len(result_df)} baris hasil prediksi disimpan ke Monitoring."
            else:
                st.session_state.pop("batch_saved_notice", None)

        if "batch_result_df" in st.session_state:
            result_df = st.session_state["batch_result_df"]
            if st.session_state.get("batch_saved_notice"):
                st.success(st.session_state["batch_saved_notice"], icon=":material/check_circle:")

            total_rows = len(result_df)
            churn_count = int((result_df["prediction"] == "Yes").sum())
            churn_pct = churn_count / total_rows if total_rows else 0.0
            avg_proba = float(result_df["probability"].mean()) if total_rows else 0.0

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Pelanggan", f"{total_rows}", border=True, height="stretch")
            m2.metric("Diprediksi Churn", f"{churn_count} ({churn_pct:.1%})", border=True, height="stretch")
            m3.metric("Rata-rata Probabilitas Churn", f"{avg_proba:.1%}", border=True, height="stretch")

            st.dataframe(
                result_df,
                alt="Tabel hasil generate dan prediksi churn pelanggan batch",
                hide_index=True,
            )
            st.download_button(
                "Download Hasil CSV",
                data=result_df.to_csv(index=False),
                file_name="generated_churn_predictions.csv",
                mime="text/csv",
                icon=":material/download:",
            )

elif menu == "Monitoring":
    st.header("Monitoring Prediksi (Mini Implementasi)")

    if LOG_PATH.exists() and LOG_PATH.stat().st_size > 0:
        log_df = pd.read_csv(LOG_PATH)

        if log_df.empty:
            st.info("Belum ada data monitoring. Silakan lakukan prediksi terlebih dahulu.")
            st.stop()

        log_df["prediction_label"] = normalize_prediction_label(log_df["prediction"])
        st.write(f"Total prediksi tercatat: {len(log_df)}")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Distribusi Prediksi")
            counts = log_df["prediction_label"].value_counts()
            bar_colors = ["orange" if label == "Churn" else "green" for label in counts.index]
            fig, ax = plt.subplots()
            counts.plot(kind="bar", ax=ax, color=bar_colors)
            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Jumlah")
            ax.tick_params(axis="x", rotation=0)
            st.pyplot(fig, alt="Diagram batang distribusi hasil prediksi Churn dan Tidak Churn")
            plt.close(fig)

        with col2:
            st.subheader("Distribusi Probabilitas Churn")
            fig2, ax2 = plt.subplots()
            ax2.hist(log_df["probability"].dropna(), bins=10, color="skyblue", edgecolor="black")
            ax2.set_xlabel("Probabilitas Churn")
            ax2.set_ylabel("Frekuensi")
            st.pyplot(fig2, alt="Histogram distribusi probabilitas churn dari riwayat prediksi")
            plt.close(fig2)

        st.subheader("Riwayat Prediksi Terbaru")
        display_df = log_df.drop(columns=["prediction_label"]).sort_values("timestamp", ascending=False).head(20)
        st.dataframe(display_df, alt="Tabel 20 riwayat prediksi churn terbaru", hide_index=True)

        parsed_ts = pd.to_datetime(log_df["timestamp"], errors="coerce")
        valid_df = log_df.loc[parsed_ts.notna()].copy()
        if not valid_df.empty:
            valid_df["date"] = parsed_ts.loc[parsed_ts.notna()].dt.date
            valid_df["is_churn"] = (valid_df["prediction_label"] == "Churn").astype(float)
            daily = valid_df.groupby("date")["is_churn"].mean().reset_index()
            daily.columns = ["date", "churn_rate"]
            st.subheader("Tingkat Prediksi Churn per Hari")
            st.line_chart(
                daily.set_index("date"),
                alt="Grafik garis tingkat prediksi churn harian",
            )

        st.info(
            "Catatan: Jika tingkat prediksi churn harian melonjak signifikan dibandingkan hari sebelumnya, "
            "tim monitoring perlu mengevaluasi apakah ada gangguan layanan atau pola pelanggan yang berubah. "
            "Pada Streamlit Community Cloud, penyimpanan file CSV lokal bersifat sementara (reset saat aplikasi restart)."
        )
    else:
        st.info("Belum ada data monitoring. Silakan lakukan prediksi terlebih dahulu.")

elif menu == "Tentang":
    st.header("Tentang Sistem Ini")
    st.markdown(
        """
        ### Model yang Digunakan
        - **Baseline:** Logistic Regression
        - **Model Utama:** Random Forest Classifier (Tuned: `n_estimators=200`, `max_depth=8`, `min_samples_leaf=5`, `class_weight="balanced"`)

        ### Dataset
        Dataset asli **Telco Customer Churn** dari Kaggle (IBM, lisensi terbuka/publik).
        File: `data/telco_churn.csv`

        ### Batasan & Etika
        - Dataset merupakan data historis publik dan mungkin tidak merepresentasikan seluruh perilaku pelanggan terkini.
        - Prediksi adalah probabilitas, bukan kepastian. Keputusan akhir tetap harus diverifikasi oleh manusia.
        - Data pelanggan yang digunakan dalam sistem nyata harus memenuhi regulasi perlindungan data pribadi (mis. UU PDP / GDPR).
        - Sistem ini hanya untuk tujuan edukasi praktikum UAS AI.

        ### Kontribusi Anggota
        - **Fathurrahman Pahmiputra**: Problem Statement & Data Collecting
        - **M.Anis Fathin**: EDA & Preprocessing
        - **Aqila Ruqayyah**: Model Training (Baseline + Utama)
        - **Fadhlurrahman Alaudin**: Evaluasi, Analisis Kesalahan, Deployment & Monitoring
        """
    )
