import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

class DataHandler:
    def __init__(self):
        self.scaler = None
        self.label_encoder = None
        
    def handle_missing_values(self, data, method):
        """Handle missing values in the dataset"""
        if method == "Remove rows":
            return data.dropna()
        elif method == "Fill with mean":
            return data.fillna(data.mean())
        elif method == "Fill with median":
            return data.fillna(data.median())
        elif method == "Fill with mode":
            return data.fillna(data.mode().iloc[0])
        return data
    
    def prepare_data(self, data, target_column, feature_columns, scale_features=True, problem_type="Classification"):
        """Prepare data for training"""
        # Separate features and target
        X = data[feature_columns].copy()
        y = data[target_column].copy()
        
        # Handle categorical features
        categorical_columns = X.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
        
        # Handle categorical target for classification
        if problem_type == "Classification":
            if y.dtype == 'object':
                self.label_encoder = LabelEncoder()
                y = self.label_encoder.fit_transform(y)
        
        # Scale features if requested
        if scale_features:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            X = pd.DataFrame(X_scaled, columns=feature_columns, index=X.index)
        
        # Convert to numpy arrays
        X_array = X.values if hasattr(X, 'values') else np.array(X)
        y_array = y.values if hasattr(y, 'values') else np.array(y)
        return X_array, y_array
    
    def inverse_transform_target(self, y_pred):
        """Inverse transform target predictions if label encoder was used"""
        if self.label_encoder is not None:
            return self.label_encoder.inverse_transform(y_pred)
        return y_pred
    
    def get_feature_stats(self, X, feature_names):
        """Get basic statistics about features"""
        stats = {}
        for i, name in enumerate(feature_names):
            feature_data = X[:, i]
            stats[name] = {
                'mean': np.mean(feature_data),
                'std': np.std(feature_data),
                'min': np.min(feature_data),
                'max': np.max(feature_data)
            }
        return stats
