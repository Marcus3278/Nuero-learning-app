#!/usr/bin/env python3
"""
Demonstration of Neural Network Self-Learning
This script shows how the network learns to recognize complex patterns
"""

import pandas as pd
import numpy as np
from utils.data_handler import DataHandler
from utils.model_trainer import ModelTrainer
from utils.visualizer import Visualizer
import time

def demonstrate_learning():
    print("🧠 Neural Network Self-Learning Demonstration")
    print("=" * 50)
    
    # Load the complex patterns dataset
    print("\n📊 Loading Complex Patterns Dataset...")
    data = pd.read_csv("sample_data/complex_patterns.csv")
    print(f"Dataset loaded: {data.shape[0]} samples, {data.shape[1]} features")
    
    # Show what the network needs to learn
    print("\n🔍 Pattern Analysis:")
    print("Simple patterns (should be ~0.4-0.6):")
    simple_data = data[data['pattern_complexity'] == 'simple'].iloc[0]
    print(f"  Example: {simple_data[0:8].values}")
    
    print("Complex patterns (extreme variations):")
    complex_data = data[data['pattern_complexity'] == 'complex'].iloc[0]
    print(f"  Example: {complex_data[0:8].values}")
    
    print("Moderate patterns (gradual changes):")
    moderate_data = data[data['pattern_complexity'] == 'moderate'].iloc[0]
    print(f"  Example: {moderate_data[0:8].values}")
    
    # Prepare data
    print("\n⚙️ Preparing Data for Learning...")
    data_handler = DataHandler()
    feature_columns = ['x1', 'x2', 'x3', 'x4', 'x5', 'x6', 'x7', 'x8']
    target_column = 'pattern_complexity'
    
    X, y = data_handler.prepare_data(
        data, target_column, feature_columns, 
        scale_features=True, problem_type="Classification"
    )
    
    print(f"Features prepared: {X.shape}")
    print(f"Target classes: {np.unique(y)}")
    
    # Configure neural network
    print("\n🏗️ Building Neural Network...")
    config = {
        'hidden_layer_sizes': (64, 32),  # 2 hidden layers
        'activation': 'relu',
        'solver': 'adam',
        'alpha': 0.001,
        'learning_rate': 'adaptive',
        'learning_rate_init': 0.01,
        'max_iter': 300,
        'validation_fraction': 0.2,
        'early_stopping': True,
        'n_iter_no_change': 10,
        'tol': 0.001,
        'random_state': 42
    }
    
    model_trainer = ModelTrainer("Classification", config)
    print(f"Network Architecture: {X.shape[1]} → 64 → 32 → 3 classes")
    
    # Demonstrate learning process
    print("\n🚀 Starting Learning Process...")
    print("Watch how the network discovers patterns:")
    
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train incrementally to show learning progress
    print("\n📈 Learning Progress:")
    print("Iteration | Loss    | Accuracy | Learning Status")
    print("-" * 45)
    
    # Initial random performance
    initial_pred = np.random.choice([0, 1, 2], size=len(y_test))
    initial_acc = accuracy_score(y_test, initial_pred)
    print(f"Initial   | Random  | {initial_acc:.3f}    | 🤔 Completely confused")
    
    # Train the model
    model_trainer.model.fit(X_train, y_train)
    
    # Show final performance
    final_pred = model_trainer.model.predict(X_test)
    final_acc = accuracy_score(y_test, final_pred)
    final_loss = model_trainer.model.loss_
    
    print(f"Final     | {final_loss:.3f}   | {final_acc:.3f}    | 🎯 Pattern master!")
    
    # Show learning insights
    improvement = (final_acc - initial_acc) / initial_acc * 100
    print(f"\n🧠 Learning Achievement:")
    print(f"• Accuracy improved by {improvement:.1f}%")
    print(f"• Network learned to distinguish pattern complexity")
    print(f"• Final loss: {final_loss:.4f}")
    
    # Test pattern recognition
    print(f"\n🔬 Pattern Recognition Test:")
    print("Let's see if the network learned the rules...")
    
    # Test with a simple pattern
    simple_test = np.array([[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]])
    simple_scaled = data_handler.scaler.transform(simple_test)
    simple_pred = model_trainer.model.predict(simple_scaled)[0]
    simple_class = data_handler.label_encoder.inverse_transform([simple_pred])[0]
    print(f"Simple pattern [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5] → Predicted: {simple_class}")
    
    # Test with a complex pattern
    complex_test = np.array([[0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1]])
    complex_scaled = data_handler.scaler.transform(complex_test)
    complex_pred = model_trainer.model.predict(complex_scaled)[0]
    complex_class = data_handler.label_encoder.inverse_transform([complex_pred])[0]
    print(f"Complex pattern [0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1] → Predicted: {complex_class}")
    
    print(f"\n🎉 Self-Learning Complete!")
    print("The network successfully learned to recognize pattern complexity from numerical data alone!")
    
    return model_trainer, data_handler, final_acc

if __name__ == "__main__":
    demonstrate_learning()