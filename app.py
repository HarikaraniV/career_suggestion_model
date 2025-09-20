import streamlit as st
import numpy as np
import joblib

# Load trained model and label encoder
model = joblib.load("career_recommendation_system.pkl")
label_encoder = joblib.load("career_label_encoder.pkl")

# Original column names used during model training (with typos preserved for order)
original_features = [
    'Drawing', 'Dancing', 'Singing', 'Sports', 'Video Game', 'Acting', 'Travelling',
    'Gardening', 'Animals', 'Photography', 'Teaching', 'Exercise', 'Coding',
    'Electricity Components', 'Mechanic Parts', 'Computer Parts', 'Researching',
    'Architecture', 'Historic Collection', 'Botany', 'Zoology', 'Physics',
    'Accounting', 'Economics', 'Sociology', 'Geography', 'Psycology', 'History',
    'Science', 'Bussiness Education', 'Chemistry', 'Mathematics', 'Biology', 'Makeup',
    'Designing', 'Content writing', 'Crafting', 'Literature', 'Reading', 'Cartooning',
    'Debating', 'Asrtology', 'Hindi', 'French', 'English', 'Urdu', 'Other Language',
    'Solving Puzzles', 'Gymnastics', 'Yoga', 'Engeeniering', 'Doctor', 'Pharmisist',
    'Cycling', 'Knitting', 'Director', 'Journalism', 'Bussiness', 'Listening Music'
]

# Mapping original (training) names to clean display names
display_labels = {
    'Drawing': 'Drawing',
    'Dancing': 'Dancing',
    'Singing': 'Singing',
    'Sports': 'Sports',
    'Video Game': 'Video Game',
    'Acting': 'Acting',
    'Travelling': 'Travelling',
    'Gardening': 'Gardening',
    'Animals': 'Animals',
    'Photography': 'Photography',
    'Teaching': 'Teaching',
    'Exercise': 'Exercise',
    'Coding': 'Coding',
    'Electricity Components': 'Electric Components',
    'Mechanic Parts': 'Mechanical Parts',
    'Computer Parts': 'Computer Parts',
    'Researching': 'Researching',
    'Architecture': 'Architecture',
    'Historic Collection': 'Historical Collection',
    'Botany': 'Botany',
    'Zoology': 'Zoology',
    'Physics': 'Physics',
    'Accounting': 'Accounting',
    'Economics': 'Economics',
    'Sociology': 'Sociology',
    'Geography': 'Geography',
    'Psycology': 'Psychology',
    'History': 'History',
    'Science': 'Science',
    'Bussiness Education': 'Business Education',
    'Chemistry': 'Chemistry',
    'Mathematics': 'Mathematics',
    'Biology': 'Biology',
    'Makeup': 'Makeup',
    'Designing': 'Designing',
    'Content writing': 'Content Writing',
    'Crafting': 'Crafting',
    'Literature': 'Literature',
    'Reading': 'Reading',
    'Cartooning': 'Cartooning',
    'Debating': 'Debating',
    'Asrtology': 'Astrology',
    'Hindi': 'Hindi',
    'French': 'French',
    'English': 'English',
    'Urdu': 'Urdu',
    'Other Language': 'Other Language',
    'Solving Puzzles': 'Solving Puzzles',
    'Gymnastics': 'Gymnastics',
    'Yoga': 'Yoga',
    'Engeeniering': 'Engineering',
    'Doctor': 'Doctor',
    'Pharmisist': 'Pharmacist',
    'Cycling': 'Cycling',
    'Knitting': 'Knitting',
    'Director': 'Director',
    'Journalism': 'Journalism',
    'Bussiness': 'Business',
    'Listening Music': 'Listening to Music'
}

# Streamlit UI
st.title("🎯 Career Recommendation System")
st.markdown("Rate your skills and interests from 0 (not interested) to 10 (highly interested)")

# Form to input values
with st.form("career_form"):
    input_data = []
    for feature in original_features:
        display_label = display_labels[feature]
        val = st.slider(display_label, 0, 10, 5)
        input_data.append(val)

    submitted = st.form_submit_button("Predict Career")

    if submitted:
        input_array = np.array([input_data])
        prediction = model.predict(input_array)[0]
        career_name = label_encoder.inverse_transform([prediction])[0]
        st.success(f"🎓 Based on your profile, a suggested career is: **{career_name}**")
