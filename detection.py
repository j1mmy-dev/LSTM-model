def generate_alerts(y_pred_prob, threshold=0.5, log_filename="alerts.log"):
    """
    Generates alerts for records classified as attacks.
    """
    y_pred = (y_pred_prob > threshold).astype(int)
    
    # Flatten if necessary
    if len(y_pred.shape) > 1:
        y_pred = y_pred.ravel()
        y_pred_prob = y_pred_prob.ravel()
        
    attack_indices = [i for i, pred in enumerate(y_pred) if pred == 1]
    
    print(f"Detected {len(attack_indices)} potential attacks out of {len(y_pred)} records.")
    
    with open(log_filename, 'w') as f:
        f.write("--- INTRUSION DETECTION ALERTS ---\n")
        f.write(f"Total attacks detected: {len(attack_indices)}\n\n")
        
        # Log first 100 alerts to avoid massive files
        for i in attack_indices[:100]:
            f.write(f"[ALERT] Record index {i} classified as ATTACK with probability {y_pred_prob[i]:.4f}\n")
            
        if len(attack_indices) > 100:
            f.write(f"... and {len(attack_indices) - 100} more alerts.\n")
            
    print(f"Alert logs saved to {log_filename}")
