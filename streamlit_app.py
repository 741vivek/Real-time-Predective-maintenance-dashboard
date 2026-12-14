import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Set page configuration
st.set_page_config(
    page_title='Predictive Maintenance Dashboard',
    page_icon='⚙️',
    layout='wide'
)

# Load the trained model
@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "model.pkl"
    try:
        return joblib.load(model_path)
    except Exception as e:
        st.error(
            f"Could not load {model_path.name}. This model was saved with "
            "scikit-learn 1.6.1. Install the matching version with "
            "`pip install -r requirements.txt`, then restart the app. "
            f"Details: {e}"
        )
        return None

model = load_model()

# App title and description
st.title('🛠️ Real-Time Predictive Maintenance Dashboard')
st.markdown('This application uses an optimized **Gradient Boosting Classifier** to monitor physical sensor readings and flag potential equipment failures in real-time.')

# Layout columns
col1, col2 = st.columns([1, 2])

with col1:
    st.header('🔌 Real-Time Sensor Inputs')
    st.write('Adjust the parameters below to simulate incoming live machine telemetry:')
    
    # Dynamic input sliders based on dataset boundaries
    air_temp = st.slider('Air Temperature [K]', min_value=290.0, max_value=310.0, value=298.0, step=0.1)
    process_temp = st.slider('Process Temperature [K]', min_value=300.0, max_value=320.0, value=308.0, step=0.1)
    rot_speed = st.slider('Rotational Speed [rpm]', min_value=1100, max_value=3000, value=1500, step=10)
    torque = st.slider('Torque [Nm]', min_value=3.0, max_value=80.0, value=40.0, step=0.5)
    tool_wear = st.slider('Tool Wear [min]', min_value=0, max_value=260, value=50, step=1)
    
    machine_type = st.selectbox('Machine Quality Type', ['Low (L)', 'Medium (M)', 'High (H)'])
    
    # Decision threshold slider
    threshold = st.slider('Alert Decision Threshold (Probability)', min_value=0.1, max_value=0.9, value=0.7, step=0.05)

with col2:
    st.header('📊 Real-Time Status & Diagnostics')
    
    if model is not None:
        # Map selected dropdown back to model variables
        type_L = 1 if 'L' in machine_type else 0
        type_M = 1 if 'M' in machine_type else 0
        
        # Prepare input data block matching exact features used during training
        features = pd.DataFrame([{
            'Air temperature [K]': air_temp,
            'Process temperature [K]': process_temp,
            'Rotational speed [rpm]': rot_speed,
            'Torque [Nm]': torque,
            'Tool wear [min]': tool_wear,
            'Type_L': type_L,
            'Type_M': type_M
        }])
        
        # Get failure risk probability
        prob = model.predict_proba(features)[0, 1]
        
        # Risk Metrics Display
        st.subheader('Machine Reliability Score')
        risk_percentage = prob * 100
        
        if prob >= 0.85:
            st.error(f'🛑 CRITICAL ERROR RISK: {risk_percentage:.2f}%')
            st.error('⚠️ EMERGENCY SHUTDOWN RECOMMENDED: Extreme failure risk detected.')
        elif prob >= threshold:
            st.warning(f'⚠️ HIGH RISK DETECTED: {risk_percentage:.2f}%')
            st.warning('🔧 PREVENTATIVE MAINTENANCE TRIGGERED: Schedule immediate inspection.')
        elif prob >= 0.40:
            st.info(f'🟡 MODERATE RISK WARNING: {risk_percentage:.2f}%')
            st.info('👀 AMBER WARNING: Monitor machine parameters closely.')
        else:
            st.success(f'✅ MACHINE IS HEALTHY: Risk level at {risk_percentage:.2f}%')
            st.success('🟢 NORMAL: Machine operating within safe parameters.')
            
        # Progress Bar visualizer
        st.progress(float(prob))
        
        # Custom Physical Anomaly Rule Check
        st.subheader('⚙️ Physical Rule-Based Audits')
        
        col_a, col_b = st.columns(2)
        with col_a:
            if torque >= 50.0:
                st.markdown('❌ **Torque Level**: High Tension (>50 Nm)')
            else:
                st.markdown('✔️ **Torque Level**: Nominal (<50 Nm)')
                
            if tool_wear >= 150:
                st.markdown('❌ **Tool Wear**: High wear (>150 min)')
            else:
                st.markdown('✔️ **Tool Wear**: Healthy limits (<150 min)')
                
        with col_b:
            # Check speed/torque stalling correlation anomaly
            if torque > 55.0 and rot_speed < 1350:
                st.markdown('❌ **Physical Status**: High Load Stalling Hazard Detected!')
            else:
                st.markdown('✔️ **Physical Status**: Torque-to-Speed alignment nominal')
                
    else:
        st.info('Please load a valid model pipeline in your workspace to run real-time inference.')
