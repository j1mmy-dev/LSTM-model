import json
import joblib

from preprocessing import load_and_preprocess_data
from lstm_model import build_lstm_model, train_lstm_model, predict_lstm_model
from pso_optimizer import pso_feature_selection
from metrics import evaluate_and_log_metrics, save_metrics_report
from detection import generate_alerts

def main():
    data_path = "UNSW_NB15_training-set.csv"
    
    # 1. Preprocess data
    print("\n--- PREPROCESSING DATA ---")
    X_train, X_test, y_train, y_test, cols, scaler, encoders = load_and_preprocess_data(data_path)
    
    # Save scaler and encoders for future use
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(encoders, "label_encoders.pkl")
    
    # 2. Train Baseline LSTM (All features)
    print("\n" + "="*50)
    print("PHASE 1: BASELINE LSTM (ALL FEATURES)")
    print("="*50)
    baseline_model = build_lstm_model(X_train.shape[1])
    baseline_model, baseline_hist = train_lstm_model(baseline_model, X_train, y_train, X_test, y_test, epochs=3, batch_size=256)
    
    y_pred_prob_base = predict_lstm_model(baseline_model, X_test)
    baseline_metrics = evaluate_and_log_metrics(y_test, y_pred_prob_base, model_name="baseline")
    baseline_model.save("baseline_lstm_model.keras")
    
    # 3. Apply PSO for Feature Selection
    print("\n" + "="*50)
    print("PHASE 2: PSO FEATURE SELECTION")
    print("="*50)
    # Using 5 particles and 5 iterations for demonstration/performance
    selected_features_idx = pso_feature_selection(X_train, y_train, X_test, y_test, alpha=0.9, beta=0.1, n_particles=5, iters=5)
    
    selected_feature_names = cols[selected_features_idx].tolist()
    
    with open("selected_features.json", "w") as f:
        json.dump(selected_feature_names, f, indent=4)
    print(f"Selected features saved to selected_features.json")
    
    # Subset data with selected features
    X_train_pso = X_train.iloc[:, selected_features_idx]
    X_test_pso = X_test.iloc[:, selected_features_idx]
    
    # 4. Train PSO-Optimized LSTM
    print("\n" + "="*50)
    print("PHASE 3: PSO-OPTIMIZED LSTM")
    print("="*50)
    pso_model = build_lstm_model(X_train_pso.shape[1])
    pso_model, pso_hist = train_lstm_model(pso_model, X_train_pso, y_train, X_test_pso, y_test, epochs=3, batch_size=256)
    
    y_pred_prob_pso = predict_lstm_model(pso_model, X_test_pso)
    pso_metrics = evaluate_and_log_metrics(y_test, y_pred_prob_pso, model_name="pso_optimized")
    pso_model.save("pso_lstm_model.keras")
    
    # Save training history
    print("\n--- SAVING TRAINING HISTORY ---")
    training_history = {
        "baseline": baseline_hist.history,
        "pso_optimized": pso_hist.history
    }
    with open("training_history.json", "w") as f:
        json.dump(training_history, f, indent=4)
    
    # 5. Generate Alerts
    print("\n--- GENERATING ALERTS ---")
    generate_alerts(y_pred_prob_pso, log_filename="alerts.log")
    
    # 6. Save Overall Report
    print("\n--- SAVING METRICS REPORT ---")
    overall_report = {
        "Baseline_LSTM": baseline_metrics,
        "PSO_Optimized_LSTM": pso_metrics,
        "Selected_Features": selected_feature_names,
        "Number_of_Original_Features": len(cols),
        "Number_of_Selected_Features": len(selected_feature_names)
    }
    save_metrics_report(overall_report, "metrics_report.json")
    
    print("\nAll tasks completed successfully!")

if __name__ == "__main__":
    main()
