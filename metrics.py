import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def evaluate_and_log_metrics(y_true, y_pred_prob, threshold=0.5, model_name="baseline"):
    """
    Evaluates the model predictions and logs metrics and plots.
    """
    y_pred = (y_pred_prob > threshold).astype(int)
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    else:
        fpr = 0.0
        
    metrics = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1 Score": f1,
        "False Positive Rate": fpr
    }
    
    print(f"--- Metrics for {model_name} ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
        
    # Plot confusion matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.savefig(f"confusion_matrix_{model_name}.png")
    plt.close()
    
    return metrics

def save_metrics_report(metrics_dict, filename="metrics_report.json"):
    with open(filename, 'w') as f:
        json.dump(metrics_dict, f, indent=4)
    print(f"Metrics report saved to {filename}")
