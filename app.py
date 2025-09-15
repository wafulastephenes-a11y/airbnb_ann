import streamlit as st
import pandas as pd
import joblib

model=joblib.load('gradient_boosting_model_top5.pkl')
scaler=joblib.load('scaler.pkl')

top_features=['room_type_Private room','longitude','latitude','room_type_Shared room','availability_365']

st.title('Airbnb price prediction')

st.write('Enter listing details to price prediction')

#Input fields

room_type = st.selectbox("Room Type", ["Entire home/apt", "Private room", "Shared room"])
longitude = st.number_input("Longitude", value=40.7128)
latitude = st.number_input("Latitude", value=74.0060)
availability_365 = st.slider("Availability (365 days)", 0, 365, 180)

#reverse one hot encoder
room_type_Private_room = 1 if room_type == "Private room" else 0
room_type_Shared_room = 1 if room_type == "Shared room" else 0

input_data = pd.DataFrame([{
    "room_type_Private room":room_type_Private_room,
    "room_type_Shared room":room_type_Shared_room,
    "longitude":longitude,
    "latitude":latitude,
    "availability_365":availability_365
}])

# Only use the top features for prediction without scaling first
# The model was trained on scaled top features, so we need to handle scaling carefully
try:
    # Try to transform only the top features
    input_data_scaled = scaler.transform(input_data[top_features])
except ValueError:
    # If scaler expects more features, we need to create a dummy dataset with all expected features
    # and then extract only the top features after scaling
    
    # Get the feature names that the scaler expects
    scaler_feature_names = scaler.feature_names_in_ if hasattr(scaler, 'feature_names_in_') else None
    
    if scaler_feature_names is not None:
        # Create a dataframe with all expected features, filled with zeros for missing ones
        full_input_data = pd.DataFrame(0, index=[0], columns=scaler_feature_names)
        
        # Fill in the values we have
        for feature in top_features:
            if feature in full_input_data.columns:
                full_input_data[feature] = input_data[feature].iloc[0]
        
        # Scale the full dataset
        full_scaled = scaler.transform(full_input_data)
        
        # Extract only the top features from the scaled data
        top_feature_indices = [list(scaler_feature_names).index(feature) for feature in top_features if feature in scaler_feature_names]
        input_data_scaled = full_scaled[:, top_feature_indices]
    else:
        # Fallback: use the input data as is (assuming it's already in the right format)
        input_data_scaled = input_data[top_features].values

#prediction
if st.button("Predict Price"):
    prediction = model.predict(input_data_scaled)
    st.success(f"The predicted price of the Airbnb listing is: ${prediction[0]:.2f}")