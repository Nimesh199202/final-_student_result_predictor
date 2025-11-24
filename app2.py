# app.py
import streamlit as st
import pandas as pd
import joblib
import pickle
import os

# -----------------------------
# Safe loader for models
# -----------------------------
def safe_load_model(path):
    if not os.path.exists(path):
        st.error(f"Model file not found: {path}")
        return None
    try:
        return joblib.load(path)
    except Exception as e:
        st.warning(f"joblib.load failed for {path}: {e}. Trying pickle with latin1 encoding...")
        try:
            with open(path, "rb") as f:
                return pickle.load(f, encoding="latin1")
        except Exception as e2:
            st.error(f"Failed to load model {path}: {e2}")
            return None

# -----------------------------
# Load your models & scaler
# -----------------------------
math_model = safe_load_model("gradient_boost_mathes_finalized.pkl")
science_model = safe_load_model("gbr_science_model.pkl")
science_scaler = safe_load_model("gbr_science_scaler.pkl")

# -----------------------------
# Mappings (code -> human label) per your specs (B confirmed)
# -----------------------------
family_income_mapping = {
    1: "Below 25,000",
    2: "25,000 - 50,000",
    3: "50,000 - 75,000",
    4: "75,000 - 100,000",
    5: "Above 100,000"
}

edu_mapping = {
    0: "Don't go to school",
    1: "Grade (1-5)",
    2: "Grade (6-11)",
    3: "Pass (O/L)",
    4: "Diploma",
    5: "Pass (A/L)",
    6: "Degree holder"
}

relationship_mapping = {
    0: "Very bad / Bad",
    1: "Average",
    2: "Good",
    3: "Very good"
}

food_mapping = {
    1: "Very sweet / Very salty / Junk food",
    2: "Healthy food"
}

internet_mapping = {2: "Have", 1: "No"}
nursery_mapping = {1: "Yes", 0: "No"}
higheredu_mapping = {1: "Yes", 0: "No"}
transport_mapping = {1: "Personal vehicle", 0: "Other"}
extraclasses_mapping = {2: "Yes", 1: "No"}
gender_mapping = {1: "Female", 0: "Male"}

# reverse (label -> code) helpers
def rev_map(d): return {v: k for k, v in d.items()}

family_income_rev = rev_map(family_income_mapping)
mother_edu_rev = rev_map(edu_mapping)
father_edu_rev = rev_map(edu_mapping)
relationship_rev = rev_map(relationship_mapping)
food_rev = rev_map(food_mapping)
internet_rev = rev_map(internet_mapping)
nursery_rev = rev_map(nursery_mapping)
higheredu_rev = rev_map(higheredu_mapping)
transport_rev = rev_map(transport_mapping)
extraclasses_rev = rev_map(extraclasses_mapping)
gender_rev = rev_map(gender_mapping)

# -----------------------------
# Exact feature names & order (as you provided)
# -----------------------------
math_features = [
    'පළවන වාරයේ ගණිතය ලකුණු',
    'දෙවන වාරයේ ගණිතය ලකුණු ',
    '6. මවගේ \u200d ඉහලම අධ්\u200dයාපන සුදුසුකම?',
    '13.ඔබ අමතර පන්ති වලට සහභාගී වෙන වද?',
    '5.පියාගේ ඉහලම  අධ්\u200dයාපන සුදුසුකම?',
    '3.සාමාන්\u200dය පවුලේ ආදායම',
    '27.ඔබ නිතර ගන්නා ආහාර...?',
    '8. දිනකට  නිවසේදී පාඩම් කිරීම සඳහා වැය කරන පැය සංඛ්\u200dයාව',
    '22. පාසලට   ඔබ පැමිණෙන්නේ කෙසේද?_පුද්ගලික වාහන භාවිතයෙන්(බයිසිකලය,මෝටර් සයිකලය,ත්\u200dරීරෝද රථය,වෑන් රථයක........)',
    '16.පවුලේ සබඳතා තත්ත්වය?',
    '15.ඔබ  පෙර පාසල් ගොස් තිබේද?',
    '14.ගෙදර අන්තර්ජාල පහසුකම් තිබේද?',
    '2.ස්ත්\u200dරී පුරුෂ භාවය_ස්ත්\u200dරී',
    '17.ඔබ උසස් අධ්\u200dයාපනය ලබා ගැනීමට කැමතිද?'
]

science_features = [
    "පළවන වාරයේ විද්\u200dයා ලකුණු",
    "දෙවන වාරයේ විද්\u200dයා ලකුණු",
    "6. මවගේ \u200d ඉහලම අධ්\u200dයාපන සුදුසුකම?",
    "13.ඔබ අමතර පන්ති වලට සහභාගී වෙන වද?",
    "27.ඔබ නිතර ගන්නා ආහාර...?",
    "22. පාසලට   ඔබ පැමිණෙන්නේ කෙසේද?_පුද්ගලික වාහන භාවිතයෙන්(බයිසිකලය,මෝටර් සයිකලය,ත්\u200dරීරෝද රථය,වෑන් රථයක........)",
    "3.සාමාන්\u200dය පවුලේ ආදායම",
    "5.පියාගේ ඉහලම  අධ්\u200dයාපන සුදුසුකම?",
    "16.පවුලේ සබඳතා තත්ත්වය?",
    "2.ස්ත්\u200dරී පුරුෂ භාවය_ස්ත්\u200dරී"
]

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Student Marks Predictor", layout="centered")
st.title("📘 Student Marks Predictor")
st.write("Predict 3rd-term **Maths** & **Science** marks — feature names & order match the trained models.")

with st.form("predict_form"):
    st.header("Enter student details")

    st.subheader("Maths inputs (manual for term marks)")
    # Maths term marks manual input
    math_term1 = st.number_input("Math: 1st term marks (පළවන වාරයේ ගණිතය ලකුණු)", min_value=0.0, max_value=200.0, value=0.0, step=1.0, format="%.2f")
    math_term2 = st.number_input("Math: 2nd term marks (දෙවන වාරයේ ගණිතය ලකුණු )", min_value=0.0, max_value=200.0, value=0.0, step=1.0, format="%.2f")

    st.subheader("Science inputs (manual for term marks)")
    science_term1 = st.number_input("Science: 1st term marks (පළවන වාරයේ විද්‍යා ලකුණු)", min_value=0.0, max_value=200.0, value=0.0, step=1.0, format="%.2f")
    science_term2 = st.number_input("Science: 2nd term marks (දෙවන වාරයේ විද්‍යා ලකුණු)", min_value=0.0, max_value=200.0, value=0.0, step=1.0, format="%.2f")

    # study hours manual (math model uses it)
    study_hours = st.number_input("Study hours per day (8. දිනකට  නිවසේදී පාඩම් කිරීම සඳහා වැය කරන පැය සංඛ්‍යාව)", min_value=0.0, max_value=24.0, value=1.0, step=0.5, format="%.2f")

    st.subheader("Household / background (select)")

    family_income_label = st.selectbox("3.සාමාන්\u200dය පවුලේ ආදායම (Family income)",
                                      options=list(family_income_mapping.values()), index=0)

    mother_edu_label = st.selectbox("6. මවගේ  ඉහලම අධ්\u200dයාපන සුදුසුකම?",
                                    options=list(edu_mapping.values()), index=0)

    father_edu_label = st.selectbox("5.පියාගේ ඉහලම  අධ්\u200dයාපන සුදුසුකම?",
                                    options=list(edu_mapping.values()), index=0)

    extra_classes_label = st.selectbox("13.ඔබ අමතර පන්ති වලට සහභාගී වෙන වද?",
                                       options=list(extraclasses_mapping.values()), index=1)

    food_label = st.selectbox("27.ඔබ නිතර ගන්නා ආහාර...?",
                              options=list(food_mapping.values()), index=0)

    transport_label = st.selectbox("22. පාසලට   ඔබ පැමිණෙන්නේ කෙසේද?_පුද්ගලික වාහන භාවිතයෙන්(බයිසිකලය,මෝටර් සයිකලය,ත්\u200dරීරෝද රථය,වෑන් රථයක........)",
                                   options=list(transport_mapping.values()), index=0)

    relationship_label = st.selectbox("16.පවුලේ සබඳතා තත්ත්වය?",
                                      options=list(relationship_mapping.values()), index=1)

    nursery_label = st.selectbox("15.ඔබ  පෙර පාසල් ගොස් තිබේද?",
                                 options=list(nursery_mapping.values()), index=0)

    internet_label = st.selectbox("14.ගෙදර අන්තර්ජාල පහසුකම් තිබේද?",
                                  options=list(internet_mapping.values()), index=0)

    gender_label = st.selectbox("2.ස්ත්\u200dරී පුරුෂ භාවය_ස්ත්\u200dරී",
                                options=list(gender_mapping.values()), index=0)

    higheredu_label = st.selectbox("17.ඔබ උසස් අධ්\u200dයාපනය ලබා ගැනීමට කැමතිද?",
                                   options=list(higheredu_mapping.values()), index=0)

    submit = st.form_submit_button("🔮 Predict Results")

# -----------------------------
# Prediction
# -----------------------------
if submit:
    # Convert labels to numeric codes
    try:
        family_income_code = family_income_rev[family_income_label]
        mother_edu_code = mother_edu_rev[mother_edu_label]
        father_edu_code = father_edu_rev[father_edu_label]
        extraclasses_code = extraclasses_rev[extra_classes_label]
        food_code = food_rev[food_label]
        transport_code = transport_rev[transport_label]
        relationship_code = relationship_rev[relationship_label]
        nursery_code = nursery_rev[nursery_label]
        internet_code = internet_rev[internet_label]
        gender_code = gender_rev[gender_label]
        higheredu_code = higheredu_rev[higheredu_label]
    except KeyError as e:
        st.error(f"Mapping error for selected value: {e}")
        st.stop()

    # Build math_input using EXACT keys and order you provided
    math_input = pd.DataFrame([{
        'පළවන වාරයේ ගණිතය ලකුණු': float(math_term1),
        'දෙවන වාරයේ ගණිතය ලකුණු ': float(math_term2),  # note the trailing space matches your provided name
        '6. මවගේ \u200d ඉහලම අධ්\u200dයාපන සුදුසුකම?': mother_edu_code,
        '13.ඔබ අමතර පන්ති වලට සහභාගී වෙන වද?': extraclasses_code,
        '5.පියාගේ ඉහලම  අධ්\u200dයාපන සුදුසුකම?': father_edu_code,
        '3.සාමාන්\u200dය පවුලේ ආදායම': family_income_code,
        '27.ඔබ නිතර ගන්නා ආහාර...?': food_code,
        '8. දිනකට  නිවසේදී පාඩම් කිරීම සඳහා වැය කරන පැය සංඛ්\u200dයාව': float(study_hours),
        '22. පාසලට   ඔබ පැමිණෙන්නේ කෙසේද?_පුද්ගලික වාහන භාවිතයෙන්(බයිසිකලය,මෝටර් සයිකලය,ත්\u200dරීරෝද රථය,වෑන් රථයක........)': transport_code,
        '16.පවුලේ සබඳතා තත්ත්වය?': relationship_code,
        '15.ඔබ  පෙර පාසල් ගොස් තිබේද?': nursery_code,
        '14.ගෙදර අන්තර්ජාල පහසුකම් තිබේද?': internet_code,
        '2.ස්ත්\u200dරී පුරුෂ භාවය_ස්ත්\u200dරී': gender_code,
        '17.ඔබ උසස් අධ්\u200dයාපනය ලබා ගැනීමට කැමතිද?': higheredu_code
    }])

    # Build science_input using EXACT keys and order you provided
    science_input = pd.DataFrame([{
        "පළවන වාරයේ විද්\u200dයා ලකුණු": float(science_term1),
        "දෙවන වාරයේ විද්\u200dයා ලකුණු": float(science_term2),
        "6. මවගේ \u200d ඉහලම අධ්\u200dයාපන සුදුසුකම?": mother_edu_code,
        "13.ඔබ අමතර පන්ති වලට සහභාගී වෙන වද?": extraclasses_code,
        "27.ඔබ නිතර ගන්නා ආහාර...?": food_code,
        "22. පාසලට   ඔබ පැමිණෙන්නේ කෙසේද?_පුද්ගලික වාහන භාවිතයෙන්(බයිසිකලය,මෝටර් සයිකලය,ත්\u200dරීරෝද රථය,වෑන් රථයක........)": transport_code,
        "3.සාමාන්\u200dය පවුලේ ආදායම": family_income_code,
        "5.පියාගේ ඉහලම  අධ්\u200dයාපන සුදුසුකම?": father_edu_code,
        "16.පවුලේ සබඳතා තත්ත්වය?": relationship_code,
        "2.ස්ත්\u200dරී පුරුෂ භාවය_ස්ත්\u200dරී": gender_code
    }])

    # Helper: align DataFrame columns to model.feature_names_in_ exactly if present
    def align_to_model(df, model, expected_feature_list=None):
        if model is None:
            return df
        fn = getattr(model, "feature_names_in_", None)
        if fn is None:
            # if user provided expected list for safety, use it
            if expected_feature_list is not None:
                fn = expected_feature_list
            else:
                return df
        # ensure all expected columns present
        for c in fn:
            if c not in df.columns:
                df[c] = 0
        df = df[list(fn)]
        return df

    # Align using the exact lists we have (these lists match trained order you gave)
    math_input_aligned = align_to_model(math_input.copy(), math_model, expected_feature_list=math_features)
    science_input_aligned = align_to_model(science_input.copy(), science_model, expected_feature_list=science_features)

    # Scale science features (if scaler present)
    if science_scaler is None:
        st.warning("Science scaler not loaded; attempting prediction without scaling.")
        science_for_pred = science_input_aligned
    else:
        try:
            science_for_pred = science_scaler.transform(science_input_aligned)
        except Exception as e:
            st.error(f"Science scaler transform failed: {e}")
            st.stop()

    # Predict Maths
    if math_model is None:
        st.error("Math model not loaded; cannot predict Maths.")
    else:
        try:
            math_pred = math_model.predict(math_input_aligned)[0]
            st.success(f"📘 Predicted Maths Marks: {math_pred:.2f}")
        except Exception as e:
            st.error(f"Math prediction failed: {e}")

    # Predict Science
    if science_model is None:
        st.error("Science model not loaded; cannot predict Science.")
    else:
        try:
            science_pred = science_model.predict(science_for_pred)[0]
            st.success(f"🔬 Predicted Science Marks: {science_pred:.2f}")
        except Exception as e:
            st.error(f"Science prediction failed: {e}")
