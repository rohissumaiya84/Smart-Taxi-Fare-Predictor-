import streamlit as st
import pickle
import numpy as np

# 1. Page Configuration (Must be the first Streamlit command)
st.set_page_config(
    page_title="Taxi Fare Predictor",
    page_icon="🚕",
    layout="centered",
     
)

# 2. Load the Model Safely
@st.cache_resource
def load_model():
    try:
        # Using 'with' is safer for handling file streams
        with open("distance_model.pkl", "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        st.error("⚠️ 'distance_model.pkl' not found. Please ensure the file is in the same directory.")
        return None

model1 = load_model()
 

# 4. Main UI Layout
st.title("🚕💵📈 Smart Taxi Fare Predictor  ")
st.markdown("Planning a trip? Enter the distance below and click **Predict Fare** to see your estimated ride cost in seconds.")
st.markdown("---")

# Card-like container for user inputs
with st.container():
    st.subheader("Trip Details")
    
    # Using columns to make the slider look neat
    col1, col2 = st.columns([3, 1])
    
    with col1:
        distance = st.slider(
            "Select Distance (in miles/km):", 
            min_value=0.0, 
            max_value=200.0, 
            value=5.0, # Defaulting to 5.0 makes more sense than 0.10
            step=0.1
        )
    
    with col2:
        # Displaying the current input prominently
        st.metric(label="Selected Distance", value=f"{distance} units")

st.markdown(" ") # Spacer

# 5. Prediction Logic and Output Design
if st.button("Predict Fare", type="primary", use_container_width=True):
    if model1 is not None:
        with st.spinner("Calculating your fare..."):
            input_data = np.array([[distance]])
            pred = model1.predict(input_data)
            
            # FIX: Grab the first element and convert it to a standard Python scalar
            fare_amount = pred[0].item() 
            
        st.success("🎉 Calculation Complete!")
        
        # This will now work perfectly without throwing a TypeError!
        st.metric(
            label="Estimated Total Fare", 
            value=f"${fare_amount:,.2f}"
        )
         
        
        # Sub-text for better UX
        st.caption("Note: Actual fares may vary depending on traffic, tolls, and time of day.")
    else:
        st.error("Could not run prediction because the model failed to load.")
