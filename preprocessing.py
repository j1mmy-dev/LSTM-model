import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

def load_and_preprocess_data(file_path):
    print("Loading and preprocessing data...")
    # 1. Load data
    df = pd.read_csv(file_path)
    
    # 2. Remove duplicates
    df = df.drop_duplicates()
    
    # 3. Handle missing values
    numeric_cols = df.select_dtypes(include=['number']).columns
    categorical_cols = df.select_dtypes(exclude=['number']).columns
    
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])
        
    # Drop 'id' and 'attack_cat' as we are doing binary classification with 'label'
    if 'id' in df.columns:
        df = df.drop('id', axis=1)
    if 'attack_cat' in df.columns:
        df = df.drop('attack_cat', axis=1)
        
    # Redefine columns after drops
    categorical_cols = df.select_dtypes(exclude=['number']).columns
    
    # 4. Label Encoding for categorical features
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        
    # Separate features and target
    X = df.drop('label', axis=1)
    y = df['label']
    
    # 5. Normalize numerical features using Min-Max Scaling
    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    
    # 6. Split dataset into 70% training and 30% testing
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42, stratify=y)
    
    print(f"Data preprocessing completed. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test, X_scaled.columns, scaler, label_encoders

def preprocess_new_data(df, scaler, encoders, selected_features):
    """
    Preprocess new data for prediction using pre-fitted scaler and encoders.
    """
    df = df.drop_duplicates()
    
    numeric_cols = df.select_dtypes(include=['number']).columns
    categorical_cols = df.select_dtypes(exclude=['number']).columns
    
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'unknown')
        
    cols_to_drop = [c for c in ['id', 'attack_cat', 'label'] if c in df.columns]
    if cols_to_drop:
        df = df.drop(cols_to_drop, axis=1)
        
    for col, le in encoders.items():
        if col in df.columns:
            known_classes = set(le.classes_)
            df[col] = df[col].apply(lambda x: x if str(x) in known_classes else le.classes_[0])
            df[col] = le.transform(df[col].astype(str))
            
    expected_features = list(scaler.feature_names_in_)
    for col in expected_features:
        if col not in df.columns:
            df[col] = 0
    df = df[expected_features]
    
    df_scaled = pd.DataFrame(scaler.transform(df), columns=df.columns)
    df_selected = df_scaled[selected_features]
    
    return df_selected

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, cols, scaler, encoders = load_and_preprocess_data("UNSW_NB15_training-set.csv")
