import streamlit as st
import pandas as pd
pd.set_option("styler.render.max_elements", 2000000)
import json
import re
import matplotlib.pyplot as plt
from PIL import Image
import os
import time
import joblib
from tensorflow.keras.models import load_model
from preprocessing import preprocess_new_data

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="LSTM Intrusion Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- STATE MANAGEMENT ---
if 'uploaded_df' not in st.session_state:
    st.session_state['uploaded_df'] = None
if 'processed_df' not in st.session_state:
    st.session_state['processed_df'] = None
if 'predictions' not in st.session_state:
    st.session_state['predictions'] = None
if 'simulation_index' not in st.session_state:
    st.session_state['simulation_index'] = 0
if 'live_alerts' not in st.session_state:
    st.session_state['live_alerts'] = pd.DataFrame()
if 'is_simulating' not in st.session_state:
    st.session_state['is_simulating'] = False

# --- CACHING DATA LOADING ---
@st.cache_data
def load_metrics(filepath):
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            return json.load(f)
    return None

@st.cache_resource
def load_models_and_transformers():
    scaler = joblib.load("scaler.pkl")
    encoders = joblib.load("label_encoders.pkl")
    with open("selected_features.json", "r") as f:
        selected_features = json.load(f)
    model = load_model("pso_lstm_model.keras")
    return scaler, encoders, selected_features, model

# --- LOAD STATIC DATA ---
metrics_data = load_metrics("metrics_report.json")

# --- SIDEBAR ---
st.sidebar.title("🛡️ IDS Dashboard")
st.sidebar.markdown("Monitor and evaluate the LSTM Intrusion Detection System.")
page = st.sidebar.radio("Navigation", [
    "Overview", 
    "Model Metrics", 
    "Intrusion Detection", 
    "Alert Generation"
])

# --- OVERVIEW PAGE ---
if page == "Overview":
    st.title("Network Intrusion Detection System")
    st.markdown("""
    Welcome to the interactive dashboard for the LSTM-based Intrusion Detection System.
    This model is trained on the **UNSW-NB15** dataset.
    
    ### Project Components
    - **Baseline LSTM**: A model trained on all 42 available features.
    - **PSO-Optimized LSTM**: A model trained on a subset of features, selected using Particle Swarm Optimization (PSO) to improve efficiency while maintaining performance.
    
    Use the navigation menu on the left to explore the evaluation metrics, run live detection simulations, and manage generated security alerts.
    """)

# --- MODEL METRICS PAGE ---
elif page == "Model Metrics":
    st.title("Model Performance Metrics")
    
    if metrics_data:
        st.header("Comparative Metrics")
        col1, col2 = st.columns(2)
        
        baseline_metrics = metrics_data.get("Baseline_LSTM", {})
        pso_metrics = metrics_data.get("PSO_Optimized_LSTM", {})
        
        with col1:
            st.subheader("Baseline LSTM (All Features)")
            st.metric("Accuracy", f"{baseline_metrics.get('Accuracy', 0):.4f}")
            st.metric("Precision", f"{baseline_metrics.get('Precision', 0):.4f}")
            st.metric("Recall", f"{baseline_metrics.get('Recall', 0):.4f}")
            st.metric("F1 Score", f"{baseline_metrics.get('F1 Score', 0):.4f}")
            st.metric("False Positive Rate", f"{baseline_metrics.get('False Positive Rate', 0):.4f}")
            
        with col2:
            st.subheader("PSO-Optimized LSTM (Selected Features)")
            acc_delta = pso_metrics.get('Accuracy', 0) - baseline_metrics.get('Accuracy', 0)
            f1_delta = pso_metrics.get('F1 Score', 0) - baseline_metrics.get('F1 Score', 0)
            
            st.metric("Accuracy", f"{pso_metrics.get('Accuracy', 0):.4f}", delta=f"{acc_delta:.4f}")
            st.metric("Precision", f"{pso_metrics.get('Precision', 0):.4f}")
            st.metric("Recall", f"{pso_metrics.get('Recall', 0):.4f}")
            st.metric("F1 Score", f"{pso_metrics.get('F1 Score', 0):.4f}", delta=f"{f1_delta:.4f}")
            st.metric("False Positive Rate", f"{pso_metrics.get('False Positive Rate', 0):.4f}")

        # Training Curves
        training_history = load_metrics("training_history.json")
        if training_history:
            st.markdown("---")
            st.header("Training Curves")
            c_loss, c_acc = st.columns(2)
            
            base_hist = training_history.get("baseline", {})
            pso_hist = training_history.get("pso_optimized", {})
            
            loss_data = pd.DataFrame()
            if "loss" in base_hist: loss_data["Base Train Loss"] = base_hist["loss"]
            if "val_loss" in base_hist: loss_data["Base Val Loss"] = base_hist["val_loss"]
            if "loss" in pso_hist: loss_data["PSO Train Loss"] = pso_hist["loss"]
            if "val_loss" in pso_hist: loss_data["PSO Val Loss"] = pso_hist["val_loss"]
            
            acc_data = pd.DataFrame()
            if "accuracy" in base_hist: acc_data["Base Train Acc"] = base_hist["accuracy"]
            if "val_accuracy" in base_hist: acc_data["Base Val Acc"] = base_hist["val_accuracy"]
            if "accuracy" in pso_hist: acc_data["PSO Train Acc"] = pso_hist["accuracy"]
            if "val_accuracy" in pso_hist: acc_data["PSO Val Acc"] = pso_hist["val_accuracy"]
            
            with c_loss:
                st.subheader("Training & Validation Loss")
                st.line_chart(loss_data)
            with c_acc:
                st.subheader("Training & Validation Accuracy")
                st.line_chart(acc_data)
                
        st.markdown("---")
        st.header("Confusion Matrices")
        c1, c2 = st.columns(2)
        
        with c1:
            st.markdown("**Baseline Model**")
            if os.path.exists("confusion_matrix_baseline.png"):
                img_base = Image.open("confusion_matrix_baseline.png")
                st.image(img_base, use_container_width=True)
                
        with c2:
            st.markdown("**PSO-Optimized Model**")
            if os.path.exists("confusion_matrix_pso_optimized.png"):
                img_pso = Image.open("confusion_matrix_pso_optimized.png")
                st.image(img_pso, use_container_width=True)

    else:
        st.error("Metrics report (`metrics_report.json`) not found.")

# --- INTRUSION DETECTION PAGE ---
elif page == "Intrusion Detection":
    st.title("Live Intrusion Detection")
    st.markdown("Upload a network traffic dataset to simulate real-time intrusion detection monitoring.")
    
    uploaded_file = st.file_uploader("Upload Network Traffic Data (CSV)", type=["csv"])
    
    if uploaded_file is not None and st.session_state['uploaded_df'] is None:
        try:
            df_new = pd.read_csv(uploaded_file)
            st.session_state['uploaded_df'] = df_new
            st.success("File uploaded successfully! Initializing simulation...")
            
            with st.spinner("Loading models and preprocessing..."):
                scaler, encoders, selected_features, model = load_models_and_transformers()
                X_processed = preprocess_new_data(df_new, scaler, encoders, selected_features)
                st.session_state['processed_df'] = X_processed
                
                # Pre-calculate predictions to ensure real-time playback is smooth
                X_test_reshaped = X_processed.values.reshape((X_processed.shape[0], 1, X_processed.shape[1]))
                y_pred_prob = model.predict(X_test_reshaped).flatten()
                st.session_state['predictions'] = y_pred_prob
                
                # Reset simulation state
                st.session_state['simulation_index'] = 0
                st.session_state['live_alerts'] = pd.DataFrame()
                
        except Exception as e:
            st.error(f"Error loading file: {e}")

    # Simulation Controls
    if st.session_state['uploaded_df'] is not None:
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            if st.button("▶ Start / Resume Simulation"):
                st.session_state['is_simulating'] = True
        with col2:
            if st.button("⏸ Pause Simulation"):
                st.session_state['is_simulating'] = False
        with col3:
            threshold = st.slider("Alert Probability Threshold", 0.1, 0.99, 0.50, 0.01)

        # Simulation UI Containers
        progress_bar = st.progress(0)
        status_text = st.empty()
        metrics_container = st.empty()
        chart_container = st.empty()
        
        # Determine current progress
        total_rows = len(st.session_state['uploaded_df'])
        current_idx = st.session_state['simulation_index']
        
        # Live Loop
        if st.session_state['is_simulating'] and current_idx < total_rows:
            batch_size = 50  # Process 50 records per tick
            
            # Setup initial state for alerts tracking during this loop
            alerts_list = st.session_state['live_alerts'].to_dict('records') if not st.session_state['live_alerts'].empty else []
            
            while st.session_state['is_simulating'] and current_idx < total_rows:
                end_idx = min(current_idx + batch_size, total_rows)
                
                # Get batch predictions
                batch_preds = st.session_state['predictions'][current_idx:end_idx]
                
                # Detect attacks in batch
                attack_mask = batch_preds > threshold
                attack_indices = attack_mask.nonzero()[0]
                
                for i in attack_indices:
                    global_idx = current_idx + i
                    prob = batch_preds[i]
                    raw_record = st.session_state['uploaded_df'].iloc[global_idx].to_dict()
                    
                    alerts_list.append({
                        "Record Index": global_idx,
                        "Threat Probability": prob,
                        "Protocol": raw_record.get('proto', 'N/A'),
                        "Service": raw_record.get('service', 'N/A'),
                        "State": raw_record.get('state', 'N/A'),
                        "Src Bytes": raw_record.get('sbytes', 0),
                        "Dst Bytes": raw_record.get('dbytes', 0)
                    })
                
                # Update UI
                current_idx = end_idx
                st.session_state['simulation_index'] = current_idx
                
                # Update progress
                progress_val = current_idx / total_rows
                progress_bar.progress(progress_val)
                status_text.text(f"Processed {current_idx} / {total_rows} records...")
                
                # Update Metrics
                with metrics_container.container():
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Records Scanned", current_idx)
                    c2.metric("Attacks Detected", len(alerts_list))
                    c3.metric("Clean Traffic", current_idx - len(alerts_list))
                
                # Update Chart (showing rolling 500 records of probability)
                start_chart = max(0, current_idx - 500)
                chart_data = st.session_state['predictions'][start_chart:current_idx]
                chart_container.line_chart(pd.DataFrame(chart_data, columns=["Threat Probability"]))
                
                # Save alerts back to state
                st.session_state['live_alerts'] = pd.DataFrame(alerts_list)
                
                time.sleep(0.1) # Simulate real-time delay
                
            if current_idx >= total_rows:
                st.session_state['is_simulating'] = False
                st.success("Simulation Complete!")

        # If not actively simulating but we have data, show the static current state
        elif not st.session_state['is_simulating']:
            progress_bar.progress(current_idx / total_rows if total_rows > 0 else 0)
            status_text.text(f"Simulation Paused: {current_idx} / {total_rows} records processed.")
            with metrics_container.container():
                c1, c2, c3 = st.columns(3)
                c1.metric("Records Scanned", current_idx)
                c2.metric("Attacks Detected", len(st.session_state['live_alerts']))
                c3.metric("Clean Traffic", current_idx - len(st.session_state['live_alerts']))
            
            if current_idx > 0:
                start_chart = max(0, current_idx - 500)
                chart_data = st.session_state['predictions'][start_chart:current_idx]
                chart_container.line_chart(pd.DataFrame(chart_data, columns=["Threat Probability"]))
            
        st.info("Head over to the 'Alert Generation' tab to investigate the detected attacks in detail.")

# --- ALERT GENERATION PAGE ---
elif page == "Alert Generation":
    st.title("Alert Generation & Investigation")
    st.markdown("Investigate alerts generated during the live intrusion detection simulation.")
    
    alerts_df = st.session_state.get('live_alerts', pd.DataFrame())
    
    if not alerts_df.empty:
        # Layout metrics
        col1, col2 = st.columns(2)
        col1.metric("Total Alerts Generated", len(alerts_df))
        col2.metric("Average Threat Probability", f"{alerts_df['Threat Probability'].mean():.4f}")
        
        st.markdown("---")
        
        # Filters and UI Enhancements
        c1, c2 = st.columns([1, 3])
        with c1:
            st.subheader("Filter Alerts")
            min_prob = st.slider("Minimum Probability", 0.0, 0.99, 0.50, 0.01)
            sort_by = st.selectbox("Sort Alerts By", ["Probability (High to Low)", "Record Index (Newest First)"])
        
        # Apply filters
        filtered_alerts = alerts_df[alerts_df['Threat Probability'] >= min_prob]
        if sort_by == "Probability (High to Low)":
            filtered_alerts = filtered_alerts.sort_values(by="Threat Probability", ascending=False)
        else:
            filtered_alerts = filtered_alerts.sort_values(by="Record Index", ascending=False)
            
        with c2:
            st.subheader("Actionable Alerts Data")
            # Style the dataframe using pandas styling to highlight high probabilities
            def highlight_prob(val):
                color = 'red' if val > 0.9 else ('orange' if val > 0.7 else 'none')
                return f'color: {color}'
            
            styled_df = filtered_alerts.style.map(highlight_prob, subset=['Threat Probability'])
            st.dataframe(styled_df, use_container_width=True, height=400)
            
            csv_download = filtered_alerts.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Filtered Alerts as CSV",
                data=csv_download,
                file_name="simulated_alerts.csv",
                mime="text/csv",
            )
            
        st.markdown("---")
        st.subheader("Deep Dive: Recent High-Threat Alerts")
        # Show detailed expanders for the top 5 highest probability alerts
        top_alerts = filtered_alerts.head(5)
        for _, row in top_alerts.iterrows():
            with st.expander(f"Alert #{int(row['Record Index'])} - Threat Prob: {row['Threat Probability']:.4f} - Proto: {row['Protocol']}"):
                col_a, col_b, col_c = st.columns(3)
                col_a.write(f"**Service:** {row['Service']}")
                col_a.write(f"**State:** {row['State']}")
                col_b.write(f"**Source Bytes:** {row['Src Bytes']}")
                col_b.write(f"**Destination Bytes:** {row['Dst Bytes']}")
                col_c.write(f"**Record Index:** {int(row['Record Index'])}")
                
    else:
        st.info("No alerts generated yet. Please run a simulation in the 'Intrusion Detection' tab first.")
