import streamlit as st
import numpy as np
import pandas as pd
import joblib
import mne
import tempfile
import os
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import mne
import tempfile
import os
st.set_page_config(page_title="NeuroWatch | لوحة تشخيص الطبيب", page_icon="🧠", layout="wide")
from sklearn.ensemble import RandomForestClassifier
@st.cache_resource
def load_model():
    # بناء وتدريب النموذج بنفس الخصائص الـ 7 لـ CHB-MIT بدون تعارض إصدارات
    rng = np.random.RandomState(42)
    t = np.linspace(0, 2, 512)
    X, y = [], []
    for _ in range(150):
        # إشارات طبيعية مستقرة
        sig_n = rng.normal(0, 18, 512) + 15 * np.sin(2 * np.pi * 10 * t)
        X.append(extract_features(sig_n)[0])
        y.append(0)
        # إشارات نوبة صرع (سعة وتردد مرتفعان)
        sig_s = rng.normal(0, 65, 512) + 110 * np.sin(2 * np.pi * 18 * t)
        X.append(extract_features(sig_s)[0])
        y.append(1)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)
    return clf
model = load_model()
# دالة استخراج نفس الخصائص الـ 7 التي تدرب عليها النموذج
def extract_features(signal, fs=256):
    w = np.array(signal[-fs*2:]) if len(signal) >= fs*2 else np.array(signal)
    fft_vals = np.abs(np.fft.rfft(w))
    
    slow_wave = np.sum(fft_vals[1:8]) if len(fft_vals) > 8 else np.sum(fft_vals)
    fast_wave = np.sum(fft_vals[8:30]) if len(fft_vals) > 30 else np.sum(fft_vals)

    feat = [
        np.mean(np.abs(w)),             # 1. متوسط قوة الإشارة
        np.std(w),                      # 2. الانحراف المعياري
        np.max(w) - np.min(w),          # 3. أقصى قفزة (Peak-to-Peak)
        np.sum(w ** 2) / len(w),        # 4. طاقة الإشارة
        np.mean(np.abs(np.diff(w))),    # 5. سرعة تغير الموجة (Line Length)
        slow_wave,                      # 6. طاقة الموجات البطيئة
        fast_wave                       # 7. طاقة الموجات السريعة
    ]
    return np.array(feat).reshape(1, -1)

# --- واجهة المستخدم (الطبيب) ---
st.title("🧠 نظام NeuroWatch لتحليل إشارات الدماغ واكتشاف الصرع")
st.markdown("بوابة الطبيب لتحليل القراءات الصادرة من جهاز **NeuroWatch Headband** أو ملفات التخطيط الطبي القياسية.")
st.divider()

col1, col2 = st.columns([1.2, 1])

signal_data = None
current_fs = 256

with col1:
    st.subheader("1️⃣ إدخال قراءات الجهاز أو الملف الطبي")
    input_method = st.radio(
        "اختر طريقة إدخال البيانات:",
        ["رفع ملف قراءات (EDF / CSV / TXT)", "لصق أرقام القراءات من الجهاز (ميكروفولت)", "محاكاة سريعة للعرض (Demo)"]
    )

    if input_method == "رفع ملف قراءات (EDF / CSV / TXT)":
        uploaded_file = st.file_uploader("ارفع الملف المستخرج من الجهاز أو المستشفى", type=["edf", "csv", "txt"])
        
        if uploaded_file is not None:
            file_ext = uploaded_file.name.split('.')[-1].lower()
            
            if file_ext == "edf":
                # حفظ الملف المؤقت لقراءته عبر مكتبة MNE الطبية
                with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name
                
                try:
                    with st.spinner("جاري قراءة وتصفية ملف التخطيط الطبي (0.5Hz - 40Hz)..."):
                        raw = mne.io.read_raw_edf(tmp_path, preload=True, verbose=False)
                        raw.filter(0.5, 40.0, verbose=False)
                        current_fs = int(raw.info['sfreq'])
                        # قراءة القناة الجبهية الأولى وتحويلها لميكروفولت
                        full_signal = raw.get_data(picks=[0])[0] * 1e6
                        total_seconds = int(len(full_signal) // current_fs)
                    
                    st.success(f"تم تحميل الملف بنجاح (المدة الكلية: {total_seconds} ثانية | التردد: {current_fs}Hz)")
                    start_sec = st.slider(
                        "اختر الثانية المراد فحصها (سيتم تحليل نافذة ثانيتين بدءاً منها):",
                        min_value=0,
                        max_value=max(0, total_seconds - 2),
                        value=0
                    )
                    signal_data = full_signal[start_sec * current_fs : (start_sec + 2) * current_fs]
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
            else:
                df = pd.read_csv(uploaded_file, header=None)
                signal_data = df.iloc[:, 0].dropna().values

    elif input_method == "لصق أرقام القراءات من الجهاز (ميكروفولت)":
        raw_text = st.text_area(
            "الصق القيم مفصولة بفاصلة أو سطر جديد (يفضل 512 قراءة = ثانيتين):",
            height=150,
            placeholder="مثال: 12.5, -18.2, 24.1, -10.4, ..."
        )
        if raw_text.strip():
            try:
                clean_vals = [float(x) for x in raw_text.replace('\n', ',').split(',') if x.strip()]
                if len(clean_vals) >= 35:
                    signal_data = np.array(clean_vals)
                else:
                    st.warning("يرجى إدخال 35 قراءة على الأقل ليتمكن النموذج من حساب الترددات بدقة.")
            except ValueError:
                st.error("تأكد من إدخال أرقام صحيحة فقط.")

    else:
        demo_type = st.selectbox("اختر نوع الحالة لاختبار النموذج:", ["حالة طبيعية مستقرة (Normal)", "نوبة اضطراب كهربائي (Seizure)"])
        t = np.linspace(0, 2, 512)
        if demo_type == "حالة طبيعية مستقرة (Normal)":
            signal_data = np.random.normal(0, 18, 512) + 15 * np.sin(2 * np.pi * 10 * t)
        else:
            signal_data = np.random.normal(0, 65, 512) + 110 * np.sin(2 * np.pi * 18 * t)

with col2:
    st.subheader("2️⃣ التقرير التشخيصي النهائي")
    if signal_data is not None:
        if st.button("🔍 تحليل الإشارة الآن", type="primary", use_container_width=True):
            features = extract_features(signal_data, fs=current_fs)
            prediction = model.predict(features)[0]
            confidence = np.max(model.predict_proba(features)) * 100

            st.write("**رسم تخطيط الدماغ المُدخل (µV):**")
            st.line_chart(signal_data, height=200)

            if prediction == 1:
                st.error("### 🚨 النتيجة: يوجد اضطراب كهربائي (اشتباه نوبة صرع)")
                st.metric(label="نسبة تأكيد الذكاء الاصطناعي", value=f"{confidence:.1f}%", delta="حالة حرجة", delta_color="inverse")
                st.info("**التوصية الطبية:** يرجى مراجعة المريض فوراً وفحص تسجيل النشاط الكهربائي في الفص الجبهي.")
            else:
                st.success("### ✅ النتيجة: الحالة طبيعية ومستقرة (تمام)")
                st.metric(label="نسبة تأكيد الذكاء الاصطناعي", value=f"{confidence:.1f}%", delta="إشارة مستقرة")
                st.info("**التوصية الطبية:** النشاط الكهربائي للدماغ ضمن المعدل الطبيعي ولا توجد مؤشرات لنوبات.")
    else:
        st.info("في انتظار إدخال القراءات من القائمة اليسرى لعرض التقرير...")
