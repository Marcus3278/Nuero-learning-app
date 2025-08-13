import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from utils.data_handler import DataHandler
from utils.model_trainer import ModelTrainer
from utils.visualizer import Visualizer

# Set page configuration
st.set_page_config(
    page_title="Neural Network Training Lab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'model_trainer' not in st.session_state:
    st.session_state.model_trainer = None
if 'training_history' not in st.session_state:
    st.session_state.training_history = None
if 'trained_model' not in st.session_state:
    st.session_state.trained_model = None
if 'data_handler' not in st.session_state:
    st.session_state.data_handler = DataHandler()
if 'visualizer' not in st.session_state:
    st.session_state.visualizer = Visualizer()

def main():
    st.title("🧠 Neural Network Training Lab")
    st.markdown("### Interactive Machine Learning with Real-time Visualization")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a section:", 
                               ["Data Upload & Preprocessing", 
                                "Model Configuration", 
                                "Training & Visualization", 
                                "Model Testing", 
                                "Model Management"])
    
    if page == "Data Upload & Preprocessing":
        data_upload_page()
    elif page == "Model Configuration":
        model_configuration_page()
    elif page == "Training & Visualization":
        training_visualization_page()
    elif page == "Model Testing":
        model_testing_page()
    elif page == "Model Management":
        model_management_page()

def data_upload_page():
    st.header("📊 Data Upload & Preprocessing")
    
    # Quick demo option
    st.subheader("🚀 Quick Demo")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Load Complex Patterns Demo"):
            demo_data = pd.read_csv("sample_data/complex_patterns.csv")
            st.session_state.demo_data = demo_data
            st.success("Demo dataset loaded!")
    
    with col2:
        if st.button("Load Adaptive Learning Demo"):
            demo_data = pd.read_csv("sample_data/adaptive_learning_dataset.csv")
            st.session_state.demo_data = demo_data
            st.success("Demo dataset loaded!")
    
    with col3:
        if st.button("Load Weather Patterns 62451"):
            demo_data = pd.read_csv("sample_data/weather_patterns_62451.csv")
            st.session_state.demo_data = demo_data
            st.success("Weather data for Palestine, IL loaded!")
    
    # File upload
    st.subheader("📁 Upload Your Own Data")
    uploaded_file = st.file_uploader("Upload your dataset (CSV format)", type=['csv'])
    
    # Use demo data or uploaded file
    data = None
    if hasattr(st.session_state, 'demo_data') and st.session_state.demo_data is not None:
        data = st.session_state.demo_data
        st.info("Using demo dataset")
    elif uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
    
    if data is not None:
        try:
            st.success(f"Dataset loaded successfully! Shape: {data.shape}")
            
            # Display data preview
            st.subheader("Data Preview")
            st.dataframe(data.head())
            
            # Data information
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Dataset Info")
                st.write(f"**Rows:** {data.shape[0]}")
                st.write(f"**Columns:** {data.shape[1]}")
                st.write(f"**Memory Usage:** {data.memory_usage(deep=True).sum() / 1024:.2f} KB")
            
            with col2:
                st.subheader("Data Types")
                st.dataframe(data.dtypes.to_frame('Type'))
            
            # Missing values
            st.subheader("Missing Values")
            missing_data = data.isnull().sum()
            if missing_data.sum() > 0:
                st.dataframe(missing_data[missing_data > 0].to_frame('Missing Count'))
                
                # Handle missing values
                handle_missing = st.selectbox("Handle missing values:", 
                                            ["Remove rows", "Fill with mean", "Fill with median", "Fill with mode"])
                
                if st.button("Apply Missing Value Treatment"):
                    data = st.session_state.data_handler.handle_missing_values(data, handle_missing)
                    st.success("Missing values handled!")
            else:
                st.success("No missing values found!")
            
            # Target variable selection
            st.subheader("Target Variable Selection")
            target_column = st.selectbox("Select target variable:", data.columns)
            
            if target_column:
                # Determine problem type
                unique_values = data[target_column].nunique()
                if unique_values <= 20:
                    problem_type = st.selectbox("Problem type:", ["Classification", "Regression"])
                else:
                    problem_type = "Regression"
                    st.info("Detected as regression problem (many unique values)")
                
                # Feature selection
                st.subheader("Feature Selection")
                feature_columns = [col for col in data.columns if col != target_column]
                selected_features = st.multiselect("Select features:", feature_columns, default=feature_columns)
                
                if selected_features:
                    # Preprocessing options
                    st.subheader("Preprocessing Options")
                    scale_features = st.checkbox("Scale features (StandardScaler)", value=True)
                    
                    if st.button("Prepare Dataset"):
                        X, y = st.session_state.data_handler.prepare_data(
                            data, target_column, selected_features, scale_features, problem_type
                        )
                        
                        # Store in session state
                        st.session_state.X = X
                        st.session_state.y = y
                        st.session_state.problem_type = problem_type
                        st.session_state.feature_names = selected_features
                        st.session_state.target_name = target_column
                        
                        st.success("Dataset prepared successfully!")
                        st.write(f"**Features shape:** {X.shape}")
                        st.write(f"**Target shape:** {y.shape}")
                        
                        # Display class distribution for classification
                        if problem_type == "Classification":
                            st.subheader("Class Distribution")
                            class_dist = pd.Series(y).value_counts().sort_index()
                            st.bar_chart(class_dist)
        
        except Exception as e:
            st.error(f"Error loading dataset: {str(e)}")

def model_configuration_page():
    st.header("⚙️ Model Configuration")
    
    if 'X' not in st.session_state:
        st.warning("Please upload and prepare a dataset first!")
        return
    
    st.success(f"Dataset ready: {st.session_state.X.shape[0]} samples, {st.session_state.X.shape[1]} features")
    
    # Neural network configuration
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Network Architecture")
        
        # Hidden layers configuration
        num_layers = st.slider("Number of hidden layers:", 1, 5, 2)
        hidden_layers = []
        
        for i in range(num_layers):
            layer_size = st.slider(f"Layer {i+1} neurons:", 10, 500, 100)
            hidden_layers.append(layer_size)
        
        st.write(f"**Architecture:** {st.session_state.X.shape[1]} → {' → '.join(map(str, hidden_layers))} → Output")
    
    with col2:
        st.subheader("Training Parameters")
        
        learning_rate = st.selectbox("Learning rate:", ['constant', 'invscaling', 'adaptive'], index=2)
        initial_learning_rate = st.slider("Initial learning rate:", 0.001, 0.1, 0.01)
        max_iterations = st.slider("Maximum iterations:", 100, 2000, 500)
        batch_size = st.selectbox("Batch size:", ['auto', 32, 64, 128, 256], index=0)
        
        activation = st.selectbox("Activation function:", ['relu', 'tanh', 'logistic'], index=0)
        solver = st.selectbox("Solver:", ['adam', 'lbfgs', 'sgd'], index=0)
        
        alpha = st.slider("Regularization (alpha):", 0.0001, 0.01, 0.001, format="%.4f")
        validation_fraction = st.slider("Validation fraction:", 0.1, 0.3, 0.2)
    
    # Early stopping
    st.subheader("Early Stopping")
    early_stopping = st.checkbox("Enable early stopping", value=True)
    n_iter_no_change = 10
    tol = 0.001
    if early_stopping:
        n_iter_no_change = st.slider("Patience (iterations):", 5, 50, 10)
        tol = st.slider("Tolerance:", 0.0001, 0.01, 0.001, format="%.4f")
    
    # Create model trainer
    if st.button("Initialize Model"):
        config = {
            'hidden_layer_sizes': tuple(hidden_layers),
            'activation': activation,
            'solver': solver,
            'alpha': alpha,
            'learning_rate': learning_rate,
            'learning_rate_init': initial_learning_rate,
            'max_iter': max_iterations,
            'validation_fraction': validation_fraction,
            'early_stopping': early_stopping,
            'n_iter_no_change': n_iter_no_change if early_stopping else 10,
            'tol': tol if early_stopping else 1e-4,
            'batch_size': batch_size if batch_size != 'auto' else 'auto',
            'random_state': 42
        }
        
        st.session_state.model_trainer = ModelTrainer(
            st.session_state.problem_type, config
        )
        
        st.success("Model initialized successfully!")
        st.json(config)

def training_visualization_page():
    st.header("🎯 Training & Real-time Visualization")
    
    if 'model_trainer' not in st.session_state or st.session_state.model_trainer is None:
        st.warning("Please configure the model first!")
        return
    
    if 'X' not in st.session_state:
        st.warning("Please upload and prepare a dataset first!")
        return
    
    # Training controls
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Start Training", type="primary"):
            # Create placeholders for real-time updates
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Create containers for plots
            metrics_container = st.container()
            
            with metrics_container:
                col_loss, col_score = st.columns(2)
                with col_loss:
                    loss_plot = st.empty()
                with col_score:
                    score_plot = st.empty()
            
            # Train model with real-time updates
            history = st.session_state.model_trainer.train_with_progress(
                st.session_state.X, 
                st.session_state.y,
                progress_bar,
                status_text,
                loss_plot,
                score_plot,
                st.session_state.visualizer
            )
            
            st.session_state.training_history = history
            st.session_state.trained_model = st.session_state.model_trainer.model
            
            st.success("Training completed!")
    
    with col2:
        if st.button("Reset Model"):
            st.session_state.model_trainer.reset_model()
            st.session_state.training_history = None
            st.session_state.trained_model = None
            st.success("Model reset!")
    
    with col3:
        if st.session_state.training_history is not None:
            st.metric("Final Loss", f"{st.session_state.training_history['loss'][-1]:.4f}")
    
    # Display training results if available
    if st.session_state.training_history is not None:
        st.subheader("🧠 Self-Learning Results")
        
        # Final metrics
        history = st.session_state.training_history
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            improvement = history['train_score'][-1] - history['train_score'][0] if len(history['train_score']) > 1 else 0
            st.metric("Training Score", f"{history['train_score'][-1]:.4f}", f"+{improvement:.4f}")
        with col2:
            val_improvement = history['validation_score'][-1] - history['validation_score'][0] if len(history['validation_score']) > 1 else 0
            st.metric("Validation Score", f"{history['validation_score'][-1]:.4f}", f"+{val_improvement:.4f}")
        with col3:
            st.metric("Learning Iterations", len(history['loss']))
        with col4:
            loss_reduction = (history['loss'][0] - history['loss'][-1]) / history['loss'][0] * 100 if len(history['loss']) > 1 else 0
            st.metric("Loss Reduction", f"{loss_reduction:.1f}%")
        
        # Learning insights
        st.subheader("🔍 Learning Insights")
        if len(history['loss']) > 5:
            early_loss = np.mean(history['loss'][:5])
            late_loss = np.mean(history['loss'][-5:])
            learning_rate = (early_loss - late_loss) / early_loss * 100
            
            if learning_rate > 20:
                st.success(f"🚀 Excellent learning! The network reduced error by {learning_rate:.1f}% - it discovered strong patterns in your data.")
            elif learning_rate > 10:
                st.info(f"📈 Good learning! The network improved by {learning_rate:.1f}% - it found useful patterns.")
            elif learning_rate > 0:
                st.warning(f"⚠️ Slow learning. The network improved by {learning_rate:.1f}% - try adjusting the architecture or learning rate.")
            else:
                st.error("❌ No learning detected. The network struggled to find patterns - try different settings.")
        
        # Final training plots
        fig_loss = st.session_state.visualizer.plot_training_curves(history)
        st.plotly_chart(fig_loss, use_container_width=True)

def model_testing_page():
    st.header("🔬 Model Testing")
    
    if st.session_state.trained_model is None:
        st.warning("Please train a model first!")
        return
    
    # Model performance
    st.subheader("Model Performance")
    
    # Test on training data (for demonstration)
    train_score = st.session_state.trained_model.score(st.session_state.X, st.session_state.y)
    st.metric("Training Accuracy/R²", f"{train_score:.4f}")
    
    # Feature importance (for demonstration)
    if hasattr(st.session_state.trained_model, 'coefs_'):
        st.subheader("Network Weights Visualization")
        fig_weights = st.session_state.visualizer.plot_network_weights(
            st.session_state.trained_model.coefs_
        )
        st.plotly_chart(fig_weights, use_container_width=True)
    
    # Manual prediction interface
    st.subheader("Make Predictions")
    
    if st.session_state.problem_type == "Classification":
        st.write("Enter feature values to make a prediction:")
        
        # Create input fields for each feature
        input_values = []
        cols = st.columns(min(len(st.session_state.feature_names), 3))
        
        for i, feature in enumerate(st.session_state.feature_names):
            with cols[i % 3]:
                value = st.number_input(f"{feature}:", key=f"input_{i}")
                input_values.append(value)
        
        if st.button("Predict"):
            input_array = np.array(input_values).reshape(1, -1)
            
            # Make prediction
            prediction = st.session_state.trained_model.predict(input_array)[0]
            
            # Get prediction probabilities if available
            if hasattr(st.session_state.trained_model, 'predict_proba'):
                probabilities = st.session_state.trained_model.predict_proba(input_array)[0]
                
                st.success(f"Predicted Class: {prediction}")
                
                # Display probabilities
                st.subheader("Class Probabilities")
                prob_df = pd.DataFrame({
                    'Class': st.session_state.trained_model.classes_,
                    'Probability': probabilities
                })
                st.bar_chart(prob_df.set_index('Class'))
            else:
                st.success(f"Prediction: {prediction}")
    
    else:  # Regression
        st.write("Enter feature values to make a prediction:")
        
        input_values = []
        cols = st.columns(min(len(st.session_state.feature_names), 3))
        
        for i, feature in enumerate(st.session_state.feature_names):
            with cols[i % 3]:
                value = st.number_input(f"{feature}:", key=f"input_{i}")
                input_values.append(value)
        
        if st.button("Predict"):
            input_array = np.array(input_values).reshape(1, -1)
            prediction = st.session_state.trained_model.predict(input_array)[0]
            st.success(f"Predicted Value: {prediction:.4f}")

def model_management_page():
    st.header("💾 Model Management")
    
    # Save model
    st.subheader("Save Model")
    
    if st.session_state.trained_model is not None:
        model_name = st.text_input("Model name:", "neural_network_model")
        
        if st.button("Save Model"):
            try:
                # Create models directory if it doesn't exist
                os.makedirs("models", exist_ok=True)
                
                # Save model and metadata
                model_data = {
                    'model': st.session_state.trained_model,
                    'training_history': st.session_state.training_history,
                    'problem_type': st.session_state.problem_type,
                    'feature_names': st.session_state.feature_names,
                    'target_name': st.session_state.target_name,
                    'data_handler': st.session_state.data_handler
                }
                
                filename = f"models/{model_name}.pkl"
                with open(filename, 'wb') as f:
                    pickle.dump(model_data, f)
                
                st.success(f"Model saved as {filename}")
                
            except Exception as e:
                st.error(f"Error saving model: {str(e)}")
    else:
        st.warning("No trained model to save!")
    
    # Load model
    st.subheader("Load Model")
    
    # List available models
    if os.path.exists("models"):
        model_files = [f for f in os.listdir("models") if f.endswith('.pkl')]
        
        if model_files:
            selected_model = st.selectbox("Select model to load:", model_files)
            
            if st.button("Load Model"):
                try:
                    filename = f"models/{selected_model}"
                    with open(filename, 'rb') as f:
                        model_data = pickle.load(f)
                    
                    # Restore session state
                    st.session_state.trained_model = model_data['model']
                    st.session_state.training_history = model_data['training_history']
                    st.session_state.problem_type = model_data['problem_type']
                    st.session_state.feature_names = model_data['feature_names']
                    st.session_state.target_name = model_data['target_name']
                    st.session_state.data_handler = model_data['data_handler']
                    
                    st.success(f"Model {selected_model} loaded successfully!")
                    
                except Exception as e:
                    st.error(f"Error loading model: {str(e)}")
        else:
            st.info("No saved models found.")
    else:
        st.info("No models directory found.")
    
    # Model export
    st.subheader("Export Model")
    
    if st.session_state.trained_model is not None:
        if st.button("Download Model"):
            try:
                model_data = {
                    'model': st.session_state.trained_model,
                    'training_history': st.session_state.training_history,
                    'problem_type': st.session_state.problem_type,
                    'feature_names': st.session_state.feature_names,
                    'target_name': st.session_state.target_name
                }
                
                # Convert to bytes for download
                import io
                buffer = io.BytesIO()
                pickle.dump(model_data, buffer)
                buffer.seek(0)
                
                st.download_button(
                    label="Download Model File",
                    data=buffer.getvalue(),
                    file_name="neural_network_model.pkl",
                    mime="application/octet-stream"
                )
                
            except Exception as e:
                st.error(f"Error preparing download: {str(e)}")

if __name__ == "__main__":
    main()
