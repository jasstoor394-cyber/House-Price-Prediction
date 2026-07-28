
import streamlit as st
import pandas as pd
import joblib
import os

# Define the path where models are saved
model_path = '/content/saved_models/'

# Function to load models and scaler
@st.cache_resource
def load_models():
    try:
        linear_model = joblib.load(os.path.join(model_path, 'linear_model.joblib'))
        forest_model_tuned = joblib.load(os.path.join(model_path, 'forest_model_tuned.joblib'))
        scaler = joblib.load(os.path.join(model_path, 'scaler.joblib'))
        return linear_model, forest_model_tuned, scaler
    except FileNotFoundError:
        st.error(f"Error: Model files not found in {model_path}. Please ensure models are saved correctly.")
        st.stop()

linear_model, forest_model_tuned, scaler = load_models()

# Streamlit App Title
st.title('House Price Prediction App (Ensemble Model)')

st.write('Enter the details of the house to get a price prediction.')

# Input fields for house features
area = st.number_input('Area (in square feet)', min_value=500, max_value=20000, value=3000)
bedrooms = st.slider('Number of Bedrooms', min_value=1, max_value=6, value=3)
bathrooms = st.slider('Number of Bathrooms', min_value=1, max_value=4, value=1)
stories = st.slider('Number of Stories', min_value=1, max_value=4, value=2)

mainroad = st.selectbox('Main Road Access', ['Yes', 'No'])
guestroom = st.selectbox('Guest Room', ['Yes', 'No'])
basement = st.selectbox('Basement', ['Yes', 'No'])
hotwaterheating = st.selectbox('Hot Water Heating', ['Yes', 'No'])
airconditioning = st.selectbox('Air Conditioning', ['Yes', 'No'])

parking = st.slider('Number of Parking Spaces', min_value=0, max_value=3, value=1)
prefarea = st.selectbox('Preferred Area', ['Yes', 'No'])

furnishingstatus = st.selectbox('Furnishing Status', ['Unfurnished', 'Semi-furnished', 'Furnished'])

# Convert categorical inputs to numerical
mainroad_map = {'Yes': 1, 'No': 0}
guestroom_map = {'Yes': 1, 'No': 0}
basement_map = {'Yes': 1, 'No': 0}
hotwaterheating_map = {'Yes': 1, 'No': 0}
airconditioning_map = {'Yes': 1, 'No': 0}
prefarea_map = {'Yes': 1, 'No': 0}
furnishingstatus_map = {'Unfurnished': 0, 'Semi-furnished': 1, 'Furnished': 2}

# Create a DataFrame for the new house
new_house = pd.DataFrame([{
    'area': area,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'stories': stories,
    'mainroad': mainroad_map[mainroad],
    'guestroom': guestroom_map[guestroom],
    'basement': basement_map[basement],
    'hotwaterheating': hotwaterheating_map[hotwaterheating],
    'airconditioning': airconditioning_map[airconditioning],
    'parking': parking,
    'prefarea': prefarea_map[prefarea],
    'furnishingstatus': furnishingstatus_map[furnishingstatus]
}])

# Reindex to ensure column order matches training data (assuming X_train was defined during training)
# This is a crucial step to avoid errors due to column mismatch during scaling/prediction
# For simplicity, assuming the original X_train columns are known or consistent.
# In a real application, you might save X_train.columns alongside your models.

# Define the expected columns based on your original X_train from the notebook
# You might need to adjust this list if your actual X_train had different columns or order
expected_columns = [
    'area', 'bedrooms', 'bathrooms', 'stories', 'mainroad', 'guestroom',
    'basement', 'hotwaterheating', 'airconditioning', 'parking', 'prefarea',
    'furnishingstatus'
]

# Align the new_house DataFrame with the expected columns, filling missing with 0 (for new features not present)
new_house_aligned = new_house.reindex(columns=expected_columns, fill_value=0)

# Scale the input features
new_house_scaled = scaler.transform(new_house_aligned)

# Make predictions when the user clicks the button
if st.button('Predict Price'):
    linear_prediction = linear_model.predict(new_house_scaled)[0]
    forest_tuned_prediction = forest_model_tuned.predict(new_house_scaled)[0]
    final_ensemble_tuned_prediction = (linear_prediction + forest_tuned_prediction) / 2

    st.subheader('Prediction Results:')
    st.write(f"Linear Regression Prediction: ₹{linear_prediction:,.2f}")
    st.write(f"Tuned Random Forest Prediction: ₹{forest_tuned_prediction:,.2f}")
    st.success(f"Final Ensemble (Tuned) House Price: ₹{final_ensemble_tuned_prediction:,.2f}")
