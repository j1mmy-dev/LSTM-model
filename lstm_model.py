import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

def build_lstm_model(input_dim):
    """
    Builds the LSTM model according to the specifications:
    - Input layer
    - LSTM layer (64 units)
    - Dropout layer (0.2)
    - Dense output layer with sigmoid activation
    """
    model = Sequential()
    model.add(Input(shape=(1, input_dim)))
    model.add(LSTM(64, activation='tanh'))
    model.add(Dropout(0.2))
    model.add(Dense(1, activation='sigmoid'))
    
    model.compile(optimizer=Adam(learning_rate=0.001), 
                  loss='binary_crossentropy', 
                  metrics=['accuracy'])
    return model

def train_lstm_model(model, X_train, y_train, X_val, y_val, epochs=20, batch_size=128):
    """
    Trains the LSTM model. Note that LSTM expects 3D input: (samples, time_steps, features).
    We reshape X_train and X_val to (samples, 1, features) before training.
    """
    # Ensure inputs are numpy arrays
    if isinstance(X_train, pd.DataFrame):
        X_train = X_train.values
    if isinstance(X_val, pd.DataFrame):
        X_val = X_val.values
        
    # Reshape data for LSTM [samples, time steps, features]
    X_train_reshaped = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
    X_val_reshaped = X_val.reshape((X_val.shape[0], 1, X_val.shape[1]))
    
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    
    print("Training LSTM model...")
    history = model.fit(
        X_train_reshaped, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val_reshaped, y_val),
        callbacks=[early_stop],
        verbose=1
    )
    return model, history

def predict_lstm_model(model, X_test):
    """
    Predicts using the LSTM model and returns probabilities.
    """
    if isinstance(X_test, pd.DataFrame):
        X_test = X_test.values
        
    X_test_reshaped = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))
    y_pred_prob = model.predict(X_test_reshaped)
    return y_pred_prob
