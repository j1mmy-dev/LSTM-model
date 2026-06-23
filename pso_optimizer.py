import numpy as np
import pyswarms as ps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def pso_feature_selection(X_train, y_train, X_test, y_test, alpha=0.9, beta=0.1, n_particles=10, iters=10):
    print("Starting Binary PSO for feature selection...")
    # Using Logistic Regression as a fast proxy classifier for fitness evaluation
    # (Training a full LSTM for each particle is computationally prohibitive)
    classifier = LogisticRegression(max_iter=1000, solver='lbfgs', n_jobs=-1)
    
    def fitness_func(particles):
        n_particles = particles.shape[0]
        costs = np.zeros(n_particles)
        
        for i in range(n_particles):
            particle = particles[i]
            # Find which features are selected
            selected_features_idx = np.where(particle == 1)[0]
            
            # If no feature is selected, assign a high cost (penalize)
            if len(selected_features_idx) == 0:
                costs[i] = 1.0  # Max cost
                continue
                
            # Subset the data (using integer-based indexing for pandas DataFrames)
            X_train_subset = X_train.iloc[:, selected_features_idx]
            X_test_subset = X_test.iloc[:, selected_features_idx]
            
            # Train and predict using the proxy classifier
            classifier.fit(X_train_subset, y_train)
            preds = classifier.predict(X_test_subset)
            acc = accuracy_score(y_test, preds)
            
            # Calculate fitness: alpha * Accuracy + beta * (1 / Number of Features)
            fitness = (alpha * acc) + (beta * (1.0 / len(selected_features_idx)))
            
            # Pyswarms minimizes the cost function, so we return 1.0 - fitness
            costs[i] = 1.0 - fitness
            
        return costs

    # Set up PSO parameters
    # k: number of neighbors to consider, p: L-p norm for distance
    options = {'c1': 0.5, 'c2': 0.5, 'w': 0.9, 'k': min(n_particles, 5), 'p': 2}
    dimensions = X_train.shape[1]
    
    # Initialize Binary PSO
    optimizer = ps.discrete.binary.BinaryPSO(n_particles=n_particles, dimensions=dimensions, options=options)
    
    # Perform optimization
    cost, pos = optimizer.optimize(fitness_func, iters=iters)
    
    # Get the indices of the selected features
    selected_features_idx = np.where(pos == 1)[0]
    print(f"PSO completed. Selected {len(selected_features_idx)} features out of {dimensions}.")
    return selected_features_idx
