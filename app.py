import streamlit as st
import pandas as pd
import joblib

# إعداد الصفحة
st.set_page_config(page_title="Credit Risk Scoring System", page_icon="🏦", layout="centered")

# تحميل المودل المحفوظ
@st.cache_resource
def load_model():
    return joblib.load("credit_risk_model.pkl")

model = load_model()

st.title("🏦 نظام تقييم مخاطر القروض (Credit Risk Scoring)")
st.markdown("أدخل بيانات العميل المالية والائتمانية لتقدير احتمالية التعثر واتخاذ قرار التمويل.")

st.divider()

# تقسيم المدخلات إلى عمودين لترتيب الواجهة
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("العمر (Age)", min_value=18, max_value=80, value=35)
    income = st.number_input("الدخل السنوي (Income $)", min_value=10000, max_value=500000, value=75000, step=1000)
    loan_amount = st.number_input("مبلغ القرض المطلوب (Loan Amount $)", min_value=1000, max_value=500000, value=50000, step=1000)
    loan_term = st.selectbox("مدة القرض بالأشهر (Loan Term)", [12, 24, 36, 48, 60], index=2)
    credit_score = st.slider("السكور الائتماني (Credit Score)", min_value=300, max_value=850, value=650)
    interest_rate = st.slider("نسبة الفائدة (Interest Rate %)", min_value=1.0, max_value=30.0, value=12.5, step=0.1)
    dti_ratio = st.slider("نسبة الدين للدخل (DTI Ratio)", min_value=0.0, max_value=1.0, value=0.35, step=0.01)
    months_employed = st.number_input("مدة الخدمة بالوظيفة (بالأشهر)", min_value=0, max_value=480, value=36)

with col2:
    num_credit_lines = st.selectbox("عدد الخطوط الائتمانية المفتوحة", [1, 2, 3, 4], index=1)
    education = st.selectbox("المستوى التعليمي", ["High School", "Bachelor's", "Master's", "PhD"], index=1)
    employment_type = st.selectbox("نوع الوظيفة", ["Full-time", "Part-time", "Self-employed", "Unemployed"], index=0)
    marital_status = st.selectbox("الحالة الاجتماعية", ["Single", "Married", "Divorced"], index=1)
    loan_purpose = st.selectbox("الغرض من القرض", ["Auto", "Business", "Education", "Home", "Other"], index=3)
    has_mortgage = st.radio("هل لديه رهن عقاري؟", ["Yes", "No"], index=1, horizontal=True)
    has_dependents = st.radio("هل يعول أفراداً؟", ["Yes", "No"], index=0, horizontal=True)
    has_cosigner = st.radio("هل يوجد كفيل (Co-Signer)؟", ["Yes", "No"], index=1, horizontal=True)

st.divider()

if st.button("تحليل المخاطر واتخاذ القرار 🔍", use_container_width=True, type="primary"):
    # حساب الميزات المشتقة بنفس المعادلات المستخدمة في التدريب
    loan_to_income = loan_amount / income
    monthly_installment = loan_amount / loan_term
    payment_to_monthly_income = monthly_installment / (income / 12)

    # تجهيز صف البيانات بنفس أسماء الأعمدة الأصلية
    input_data = pd.DataFrame([{
        "Age": age,
        "Income": income,
        "LoanAmount": loan_amount,
        "CreditScore": credit_score,
        "MonthsEmployed": months_employed,
        "NumCreditLines": num_credit_lines,
        "InterestRate": interest_rate,
        "LoanTerm": loan_term,
        "DTIRatio": dti_ratio,
        "Education": education,
        "EmploymentType": employment_type,
        "MaritalStatus": marital_status,
        "HasMortgage": has_mortgage,
        "HasDependents": has_dependents,
        "LoanPurpose": loan_purpose,
        "HasCoSigner": has_cosigner,
        "Loan_to_Income": loan_to_income,
        "Monthly_Installment": monthly_installment,
        "Payment_to_MonthlyIncome": payment_to_monthly_income
    }])

    # التنبؤ باحتمالية التعثر
    default_prob = model.predict_proba(input_data)[0][1]
    risk_percent = round(default_prob * 100, 2)

    # عرض المؤشرات المالية المشتقة
    m1, m2, m3 = st.columns(3)
    m1.metric("نسبة القرض للدخل السنوي", f"{loan_to_income:.2f}x")
    m2.metric("القسط الشهري التقريبي", f"${monthly_installment:,.0f}")
    m3.metric("استقطاع القسط من الراتب", f"{payment_to_monthly_income*100:.1f}%")

    # عرض القرار النهائي
    if default_prob >= 0.50:
        st.error(f"❌ **مرفوض — مخاطرة مرتفعة:** احتمالية تعثر العميل تبلغ **{risk_percent}%**")
    else:
        st.success(f"✅ **مقبول — مخاطرة منخفضة:** احتمالية تعثر العميل تبلغ **{risk_percent}%** فقط")