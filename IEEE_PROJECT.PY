import streamlit as st
import numpy as np
import pandas as pd
import joblib

# إعدادات صفحة الويب
st.set_page_config(page_title="NeuroWatch | لوحة تشخيص الطبيب", page_icon="🧠", layout="wide")

# تحميل نموذج الذكاء الاصطناعي المدرب في Colab
@st.cache_resource
def load_model():
    return joblib.load('neurowatch_epilepsy_model.pkl')

try:
    model = load_model()
except Exception as e:
    st.error("⚠️ تأكدي من وضع ملف 'neurowatch_epilepsy_model.pkl' في نفس مجلد هذا الكود.")
    st.stop()

# دالة استخراج نفس الخصائص الـ 7 التي تدرب عليها النموذج
def extract_features(signal, fs=256):
    # أخذ آخر ثانيتين (512 عينة) أو الإشارة المتاحة
    w = np.array(signal[-fs*2:]) if len(signal) >= fs*2 else np.array(signal)
    fft_vals = np.abs(np.fft.rfft(w))
    
    # التأكد من وجود طول كافٍ للترددات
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
st.markdown("بوابة الطبيب لتحليل القراءات الصادرة من جهاز **NeuroWatch Headband** باستخدام الذكاء الاصطناعي.")
st.divider()

# تقسيم الشاشة إلى عمودين: الإدخال والنتيجة
col1, col2 = st.columns([1.2, 1])

signal_data = None

with col1:
    st.subheader("1️⃣ إدخال قراءات الجهاز")
    input_method = st.radio(
        "اختر طريقة إدخال البيانات:",
        ["لصق أرقام القراءات من الجهاز (ميكروفولت)", "رفع ملف قراءات (CSV / TXT)", "محاكاة سريعة للعرض (Demo)"]
    )

    if input_method == "لصق أرقام القراءات من الجهاز (ميكروفولت)":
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

    elif input_method == "رفع ملف قراءات (CSV / TXT)":
        uploaded_file = st.file_uploader("ارفع الملف المستخرج من الجهاز", type=["csv", "txt"])
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file, header=None)
            signal_data = df.iloc[:, 0].dropna().values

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
            features = extract_features(signal_data)
            prediction = model.predict(features)[0]
            confidence = np.max(model.predict_proba(features)) * 100

            st.write("**رسم تخطيط الدماغ المُدخل (µV):**")
            st.line_chart(signal_data, height=200)

            if prediction == 1:
                st.error(f"### 🚨 النتيجة: يوجد اضطراب كهربائي (اشتباه نوبة صرع)")
                st.metric(label="نسبة تأكيد الذكاء الاصطناعي", value=f"{confidence:.1f}%", delta="حالة حرجة", delta_color="inverse")
                st.info("**التوصية الطبية:** يرجى مراجعة المريض فوراً وفحص تسجيل النشاط الكهربائي في الفص الجبهي.")
            else:
                st.success(f"### ✅ النتيجة: الحالة طبيعية ومستقرة (تمام)")
                st.metric(label="نسبة تأكيد الذكاء الاصطناعي", value=f"{confidence:.1f}%", delta="إشارة مستقرة")
                st.info("**التوصية الطبية:** النشاط الكهربائي للدماغ ضمن المعدل الطبيعي ولا توجد مؤشرات لنوبات.")
    else:
        st.info("في انتظار إدخال القراءات من القائمة اليسرى لعرض التقرير...")