# Neural Network Training Lab

## Overview

This is an interactive machine learning web application built with Streamlit that provides a comprehensive environment for training and visualizing neural networks. The application offers a user-friendly interface for data preprocessing, model configuration, real-time training visualization, and model testing. It supports both classification and regression problems with automated data handling, feature scaling, and performance monitoring.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit-based web interface with multi-page navigation
- **Layout**: Wide layout with expandable sidebar for section navigation
- **Session Management**: Streamlit session state for persistent data across user interactions
- **Visualization**: Plotly integration for interactive charts and real-time training plots

### Application Structure
- **Modular Design**: Separated into utility modules for specific functionality
- **Page-based Navigation**: Five main sections (Data Upload, Model Configuration, Training, Testing, Model Management)
- **State Persistence**: Training history, models, and data handlers maintained in session state

### Data Processing Pipeline
- **Data Handler**: Centralized class for data preprocessing and transformation
- **Missing Value Handling**: Multiple strategies (removal, mean/median/mode imputation)
- **Feature Engineering**: Automatic categorical encoding with LabelEncoder
- **Data Scaling**: Optional StandardScaler for feature normalization
- **Train-Test Split**: Automated data splitting for validation

### Model Training System
- **Scikit-learn Integration**: Uses MLPClassifier and MLPRegressor for neural networks
- **Problem Type Support**: Automatic model selection based on classification vs regression
- **Real-time Training**: Custom callback system for progress tracking and live visualization
- **Performance Metrics**: Accuracy for classification, R² and MSE for regression

### Visualization Engine
- **Interactive Plots**: Plotly-based charts for loss curves and performance metrics
- **Real-time Updates**: Live plotting during training with configurable refresh rates
- **Color Scheme**: Consistent color palette across all visualizations
- **Multi-metric Display**: Simultaneous tracking of training and validation performance

## External Dependencies

### Core Libraries
- **Streamlit**: Web application framework for the user interface
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing operations
- **Scikit-learn**: Machine learning algorithms and preprocessing tools

### Visualization
- **Plotly**: Interactive plotting and charting library

### Model Persistence
- **Pickle**: Python object serialization for model saving/loading

### Data Processing
- **StandardScaler**: Feature scaling and normalization
- **LabelEncoder**: Categorical variable encoding
- **Train-test split**: Data partitioning utilities

Note: The application is designed to work with CSV data uploads and supports various data types through automatic preprocessing pipelines.

## Recent Changes

### Weather Pattern Learning System (August 13, 2025)
- Added weather pattern learning capability for zipcode 62451 (Palestine, Illinois)
- Created weather_learning_system.py with realistic meteorological data generation
- Generated 365 days of weather data with seasonal patterns for Illinois climate
- Achieved 89% accuracy in weather type prediction (partly_cloudy, rain, sunny, cloudy, snow)
- Network successfully learned relationships between temperature, humidity, pressure, and weather conditions
- Added weather dataset to Streamlit demo options for interactive exploration

### Advanced Pattern Recognition
- Enhanced neural network with incremental training for better learning visualization
- Added mathematical pattern recognition (exponential decay, fibonacci, oscillating, linear sequences)
- Improved learning insights showing percentage improvements and pattern discovery feedback
- Created multiple sample datasets for different complexity levels