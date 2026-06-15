import streamlit as st
import pandas as pd
import pickle

# Set konfigurasi halaman Streamlit
st.set_page_config(page_title="Mental Health Classification", page_icon="🧠", layout="wide")

# --- Custom CSS untuk UI yang lebih menarik ---
st.markdown("""
<style>
    /* Mengubah warna background utama */
    .main {
        background-color: #f0f4f8;
    }
    /* Styling tombol */
    .stButton>button {
        width: 100%;
        background-color: #f97316 !important;
        color: white !important;
        font-size: 18px;
        font-weight: bold;
        border-radius: 12px;
        padding: 12px;
        border: 2px solid #c2410c !important;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #ea580c !important;
        border-color: #9a3412 !important;
        color: white !important;
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(234, 88, 12, 0.2);
    }
    .stButton>button:active {
        background-color: #c2410c !important;
        border-color: #7c2d12 !important;
        transform: translateY(0);
        box-shadow: none;
    }
    /* Styling header */
    h1 {
        color: #1e3a8a;
        text-align: center;
        font-family: 'Inter', sans-serif;
    }
    h3 {
        color: #334155;
        font-family: 'Inter', sans-serif;
    }
    /* Container kotak untuk form input */
    .css-1r6slb0, .css-12oz5g7 {
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# --- Fungsi untuk Load Models & Scaler ---
@st.cache_resource
def load_models():
    models = {}
    
    # Load Random Forest
    try:
        with open('model/rf_model.pkl', 'rb') as f:
            models['Random Forest'] = pickle.load(f)
    except:
        models['Random Forest'] = None
        
    # Load KNN
    try:
        with open('model/knn_model.pkl', 'rb') as f:
            models['KNN'] = pickle.load(f)
    except:
        models['KNN'] = None
        
    # Load SVM
    try:
        with open('model/svm_model.pkl', 'rb') as f:
            models['SVM'] = pickle.load(f)
    except:
        models['SVM'] = None
        
    # Load Scaler
    try:
        with open('model/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
    except:
        scaler = None
        
    return models, scaler

models_dict, scaler = load_models()

# --- Dictionary Mappings (Sesuai dengan Dataset dan Notebook) ---
map_kt = {'Baik': 1, 'Sedang': 2, 'Buruk': 3}
map_ts = {'Stres Rendah': 1, 'Stres Sedang': 2, 'Stres Berat': 3}
map_jo = {'Olahraga Ringan': 1, 'Olahraga Sedang': 2, 'Olahraga Berat': 3}

# --- Sidebar Setting ---
st.sidebar.title("Dashboard Settings")
st.sidebar.markdown("Silakan pilih model *Machine Learning* yang ingin digunakan untuk klasifikasi.")

# Selectbox untuk memilih model
selected_model_name = st.sidebar.selectbox("Pilih Model", ["Random Forest", "KNN", "SVM"])
selected_model = models_dict[selected_model_name]

# Info Akurasi Model
accuracies = {
    "Random Forest": "96.34%",
    "KNN": "90.24%",
    "SVM": "95.12%"
}
st.sidebar.markdown(f"**🎯 Akurasi Model:** `{accuracies[selected_model_name]}`")

if selected_model is None:
    st.sidebar.error(f"❌ Model {selected_model_name} tidak ditemukan di folder 'model/'.")
else:
    st.sidebar.success(f"✅ Model {selected_model_name} siap digunakan.")

if scaler is None:
    st.sidebar.error("❌ File scaler.pkl tidak ditemukan!")

st.sidebar.markdown("---")
st.sidebar.info("Aplikasi ini mengklasifikasikan kondisi kesejahteraan mental berdasarkan metrik fisik dan aktivitas harian Anda.")


# --- Tampilan Utama (Main Interface) ---
st.title("Mental Health Classification 📊")
st.markdown("Masukkan metrik fisik dan aktivitas kebiasaan sehari-hari Anda pada *form* di bawah ini untuk mengklasifikasikan apakah status kesehatan mental Anda tergolong **Sehat** atau **Tidak Sehat**.")

st.markdown("### 📝 Form Data Profil Anda")

# Menggunakan 3 kolom agar form lebih rapi dan estetis
col1, col2, col3 = st.columns(3)

with col1:
    heart_rate = st.number_input("Heart Rate (bpm)", min_value=30, max_value=200, value=80, step=1)
    hrv = st.number_input("Heart Rate Variability (ms)", min_value=0, max_value=150, value=50, step=1)
    durasi_tidur = st.number_input("Durasi Tidur (jam)", min_value=0, max_value=24, value=7, step=1)

with col2:
    lama_olahraga = st.number_input("Lama Olahraga (menit)", min_value=0, max_value=300, value=30, step=5)
    aktivitas_fisik = st.number_input("Aktivitas Fisik (langkah/hari)", min_value=0, max_value=50000, value=5000, step=500)
    kualitas_tidur = st.selectbox("Kualitas Tidur", ["Baik", "Sedang", "Buruk"])

with col3:
    frekuensi_olahraga = st.number_input("Frekuensi Olahraga (kali/minggu)", min_value=0, max_value=14, value=3, step=1)
    tingkat_stres = st.selectbox("Tingkat Stres", ["Stres Rendah", "Stres Sedang", "Stres Berat"])
    jenis_olahraga = st.selectbox("Jenis Olahraga", ["Olahraga Ringan", "Olahraga Sedang", "Olahraga Berat"])

st.markdown("<br>", unsafe_allow_html=True)

st.markdown("### 🧠 Form Data Psikologis (Skala Ryff)")
st.markdown("Silakan pilih skala persetujuan Anda untuk 18 pernyataan di bawah ini:")

ryff_questions = [
    "Saya menyukai sebagian besar bagian dari kepribadian saya.",
    "Ketika saya melihat kisah hidup saya, saya senang dengan bagaimana segala sesuatunya telah berjalan sejauh ini.",
    "Beberapa orang mengembara tanpa tujuan dalam hidup, tapi saya bukan salah satunya.",
    "Tuntutan kehidupan sehari-hari sering membuat saya merasa tertekan.",
    "Dalam banyak hal, saya merasa kecewa dengan pencapaian saya dalam hidup.",
    "Menjaga hubungan dekat telah menjadi sulit dan membuat frustrasi bagi saya.",
    "Saya menjalani hidup sehari demi sehari dan tidak terlalu memikirkan masa depan.",
    "Secara umum, saya merasa saya mengendalikan situasi di mana saya hidup.",
    "Saya pandai mengelola tanggung jawab dalam kehidupan sehari-hari.",
    "Terkadang aku merasa seolah-olah aku telah melakukan semua hal yang bisa dilakukan dalam hidup.",
    "Bagi saya, hidup adalah proses yang terus-menerus dalam belajar, berubah, dan berkembang.",
    "Saya pikir penting untuk memiliki pengalaman baru yang menantang cara saya memandang diri sendiri dan dunia.",
    "Orang-orang akan menggambarkan saya sebagai orang yang dermawan, bersedia meluangkan waktu saya untuk orang lain.",
    "Saya sudah lama menyerah mencoba membuat perbaikan atau perubahan besar dalam hidup saya.",
    "Saya cenderung dipengaruhi oleh orang-orang yang memiliki pendapat yang kuat.",
    "Saya belum banyak mengalami hubungan yang hangat dan penuh kepercayaan dengan orang lain.",
    "Saya percaya pada pendapat saya sendiri, bahkan jika itu berbeda dari cara berpikir kebanyakan orang lain.",
    "Saya menilai diri saya sendiri berdasarkan apa yang saya anggap penting, bukan berdasarkan nilai-nilai apa yang dianggap penting oleh orang lain."
]

options = [
    "Sangat setuju",
    "Setuju",
    "Cukup setuju",
    "Netral",
    "Cukup tidak setuju",
    "Tidak setuju",
    "Sangat tidak setuju"
]

score_map = {
    "Sangat setuju": 1,
    "Setuju": 2,
    "Cukup setuju": 3,
    "Netral": 4,
    "Cukup tidak setuju": 5,
    "Tidak setuju": 6,
    "Sangat tidak setuju": 7
}

q_scores = {}
for i, q in enumerate(ryff_questions, 1):
    ans = st.radio(f"**Q{i}. {q}**", options, index=3, horizontal=True)
    q_scores[f'Q{i}'] = score_map[ans]

st.markdown("<br>", unsafe_allow_html=True)


# --- Tombol Prediksi & Logika Prediksi ---
if st.button("🚀 Klasifikasi Sekarang", use_container_width=True):
    if selected_model is None or scaler is None:
        st.error("Model atau Scaler tidak tersedia. Pastikan file model dan scaler sudah ada di folder 'model/'.")
    else:
        # Kalkulasi Skala Ryff berdasarkan input Q1-Q18
        # Reverse score untuk pertanyaan tertentu
        rev_items = ['Q1', 'Q2', 'Q3', 'Q8', 'Q9', 'Q11', 'Q12', 'Q13', 'Q17', 'Q18']
        for q in rev_items:
            q_scores[q] = 8 - q_scores[q]
            
        # Perhitungan 6 Dimensi Skala Ryff
        autonomy = q_scores['Q15'] + q_scores['Q17'] + q_scores['Q18']
        env_mastery = q_scores['Q4'] + q_scores['Q8'] + q_scores['Q9']
        pers_growth = q_scores['Q11'] + q_scores['Q12'] + q_scores['Q14']
        pos_relations = q_scores['Q6'] + q_scores['Q13'] + q_scores['Q16']
        purp_life = q_scores['Q3'] + q_scores['Q7'] + q_scores['Q10']
        self_accept = q_scores['Q1'] + q_scores['Q2'] + q_scores['Q5']

        # 1. Siapkan data masukan dalam bentuk DataFrame sesuai dengan fitur pada proses training
        input_data = pd.DataFrame({
            'Heart Rate ': [heart_rate],
            'Heart Rate Variability ': [hrv],
            'Durasi Tidur ': [durasi_tidur],
            'Lama Aktivitas Berolahraga ': [lama_olahraga],
            'Aktivitas Fisik ': [aktivitas_fisik],
            'Kualitas Tidur': [map_kt[kualitas_tidur]],
            'Frekuensi Olahraga ': [frekuensi_olahraga],
            'Tingkat Stres': [map_ts[tingkat_stres]],
            'Jenis Olahraga ': [map_jo[jenis_olahraga]],
            'Autonomy': [autonomy],
            'Environmental_Mastery': [env_mastery],
            'Personal_Growth': [pers_growth],
            'Positive_Relations': [pos_relations],
            'Purpose_in_Life': [purp_life],
            'Self_Acceptance': [self_accept]
        })
        
        try:
            # 2. Lakukan Scaling terhadap inputan baru (Kecuali RF, karena di-train tanpa scaling di notebook)
            if selected_model_name == "Random Forest":
                final_input = input_data
            else:
                final_input = scaler.transform(input_data)
            
            # 3. Prediksi menggunakan model yang dipilih
            prediction = selected_model.predict(final_input)[0]
            
            # Keterangan LabelEncoder: 
            # Pada notebook, LabelEncoder akan menyortir 'sehat' dan 'tidak sehat' secara alfabetis.
            # 'sehat' -> 0, 'tidak sehat' -> 1
            st.markdown("---")
            
            if prediction == 0:
                st.success(f"🎉 **Hasil Prediksi ({selected_model_name}): SEHAT**")
                st.balloons()
            else:
                st.error(f"⚠️ **Hasil Prediksi ({selected_model_name}): TIDAK SEHAT**")
                st.info("💡 **Tips:** Cobalah untuk meningkatkan kualitas tidur, memperbanyak aktivitas fisik ringan, dan mengelola tingkat stres dengan baik.")
                
            # 4. Tampilkan probabilitas / confidence level jika model mendukung (KNN & Random Forest & SVM dg probability=True)
            if hasattr(selected_model, "predict_proba"):
                prob = selected_model.predict_proba(final_input)[0]
                prob_sehat = prob[0] * 100
                prob_tdk_sehat = prob[1] * 100
                
                st.write("**Confidence Level (Tingkat Keyakinan Model):**")
                
                col_prob1, col_prob2 = st.columns(2)
                with col_prob1:
                    st.metric(label="✅ Sehat", value=f"{prob_sehat:.2f} %")
                with col_prob2:
                    st.metric(label="❌ Tidak Sehat", value=f"{prob_tdk_sehat:.2f} %")

        except Exception as e:
            st.error(f"Terjadi kesalahan saat memprediksi: {str(e)}")
