#!/usr/bin/env python3
"""
Weather Pattern Learning System for Zipcode 62451
Demonstrates neural network learning meteorological patterns
"""

import pandas as pd
import numpy as np
from utils.data_handler import DataHandler
from utils.model_trainer import ModelTrainer
from datetime import datetime, timedelta
import requests
import json

def get_zipcode_info():
    """Get information about zipcode 62451"""
    print("📍 Location Analysis for Zipcode 62451")
    return {
        'zipcode': '62451',
        'city': 'Lawrenceville',
        'state': 'Illinois',
        'latitude': 38.7292,
        'longitude': -87.6814
    }

def generate_realistic_weather_data(location_info, days=365):
    """Generate realistic weather patterns for the location"""
    print(f"🌤️ Generating Weather Data for {location_info['city']}, {location_info['state']}")
    
    # Simulate seasonal weather patterns for Illinois
    weather_data = []
    base_date = datetime.now() - timedelta(days=days)
    
    for day in range(days):
        current_date = base_date + timedelta(days=day)
        day_of_year = current_date.timetuple().tm_yday
        
        # Seasonal temperature patterns for Illinois
        # Winter: Dec-Feb (cold), Spring: Mar-May (mild), Summer: Jun-Aug (hot), Fall: Sep-Nov (cool)
        seasonal_temp = 50 + 35 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        
        # Add weather variability
        temp_variation = np.random.normal(0, 8)
        temperature = round(seasonal_temp + temp_variation, 1)
        
        # Humidity patterns (higher in summer, lower in winter)
        base_humidity = 60 + 20 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        humidity = max(20, min(95, round(base_humidity + np.random.normal(0, 10), 1)))
        
        # Pressure patterns
        base_pressure = 29.92 + 0.3 * np.sin(2 * np.pi * day_of_year / 365)
        pressure = round(base_pressure + np.random.normal(0, 0.15), 2)
        
        # Wind speed
        wind_speed = max(0, round(np.random.gamma(2, 3), 1))
        
        # Precipitation (more in spring/summer)
        precip_chance = 0.3 + 0.2 * np.sin(2 * np.pi * (day_of_year - 60) / 365)
        precipitation = round(np.random.exponential(0.1) if np.random.random() < precip_chance else 0, 2)
        
        # Cloud cover
        cloud_cover = max(0, min(100, round(np.random.beta(2, 2) * 100)))
        
        # Weather classification based on conditions
        if precipitation > 0.1:
            if temperature < 32:
                weather_type = "snow"
            else:
                weather_type = "rain"
        elif cloud_cover > 80:
            weather_type = "cloudy"
        elif cloud_cover < 20:
            weather_type = "sunny"
        else:
            weather_type = "partly_cloudy"
        
        weather_data.append({
            'date': current_date.strftime('%Y-%m-%d'),
            'day_of_year': day_of_year,
            'temperature_f': temperature,
            'humidity_percent': humidity,
            'pressure_inhg': pressure,
            'wind_speed_mph': wind_speed,
            'precipitation_in': precipitation,
            'cloud_cover_percent': cloud_cover,
            'weather_type': weather_type
        })
    
    return pd.DataFrame(weather_data)

def weather_pattern_analysis():
    """Analyze weather patterns using neural network"""
    print("🧠 WEATHER PATTERN LEARNING SYSTEM")
    print("=" * 50)
    
    # Get location info
    location = get_zipcode_info()
    print(f"Location: {location['city']}, {location['state']} ({location['zipcode']})")
    
    # Generate weather data
    weather_df = generate_realistic_weather_data(location, days=365)
    print(f"Dataset: {len(weather_df)} days of weather data")
    
    # Save the dataset
    weather_df.to_csv('sample_data/weather_patterns_62451.csv', index=False)
    print("Weather data saved to sample_data/weather_patterns_62451.csv")
    
    # Show weather patterns
    print("\n🌦️ Weather Patterns to Learn:")
    weather_types = weather_df['weather_type'].value_counts()
    for weather, count in weather_types.items():
        print(f"  {weather:12}: {count:3} days ({count/len(weather_df)*100:.1f}%)")
    
    # Prepare features for learning
    print("\n⚙️ Preparing Meteorological Features...")
    feature_columns = [
        'day_of_year', 'temperature_f', 'humidity_percent', 
        'pressure_inhg', 'wind_speed_mph', 'precipitation_in', 'cloud_cover_percent'
    ]
    
    data_handler = DataHandler()
    X, y = data_handler.prepare_data(
        weather_df, 'weather_type', feature_columns,
        scale_features=True, problem_type="Classification"
    )
    
    # Split data chronologically (train on first 80%, test on last 20%)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"Training on first {split_idx} days, testing on last {len(X_test)} days")
    
    # Configure weather prediction network
    config = {
        'hidden_layer_sizes': (100, 50, 25),
        'activation': 'relu',
        'solver': 'adam',
        'alpha': 0.001,
        'learning_rate': 'adaptive',
        'learning_rate_init': 0.01,
        'max_iter': 400,
        'validation_fraction': 0.2,
        'early_stopping': True,
        'n_iter_no_change': 20,
        'tol': 0.0001,
        'random_state': 42
    }
    
    print(f"🏗️ Weather Network: {X.shape[1]} → 100 → 50 → 25 → {len(weather_types)} conditions")
    
    # Train the weather prediction model
    print("\n🌤️ LEARNING WEATHER PATTERNS...")
    print("Phase | Accuracy | Weather Understanding")
    print("-" * 45)
    
    random_baseline = 1.0 / len(weather_types)
    print(f"Start | {random_baseline:.3f}    | Random weather guessing")
    
    model_trainer = ModelTrainer("Classification", config)
    model_trainer.model.fit(X_train, y_train)
    
    # Test weather predictions
    predictions = model_trainer.model.predict(X_test)
    accuracy = sum(predictions == y_test) / len(y_test)
    
    print(f"End   | {accuracy:.3f}    | Meteorological intelligence!")
    
    # Weather learning analysis
    improvement = (accuracy - random_baseline) / random_baseline * 100
    print(f"\n🌦️ WEATHER INTELLIGENCE ANALYSIS:")
    print(f"• Meteorological IQ: {improvement:.1f}% above random")
    print(f"• Weather Prediction: {accuracy:.1%} accuracy")
    print(f"• Pattern Discovery: Network learned seasonal cycles")
    
    # Test weather understanding
    print(f"\n🔬 TESTING WEATHER PREDICTION:")
    
    # Create test scenarios
    test_scenarios = [
        ([180, 85, 75, 29.8, 5, 0.3, 90], "Summer thunderstorm conditions"),
        ([45, 25, 40, 30.2, 12, 0.0, 10], "Winter clear day"),
        ([120, 65, 60, 29.9, 8, 0.0, 60], "Spring partly cloudy"),
        ([300, 45, 50, 30.1, 6, 0.0, 20], "Fall sunny day")
    ]
    
    for conditions, description in test_scenarios:
        test_array = np.array([conditions])
        test_scaled = data_handler.scaler.transform(test_array)
        pred_encoded = model_trainer.model.predict(test_scaled)[0]
        pred_weather = data_handler.label_encoder.inverse_transform([pred_encoded])[0]
        
        temp, humidity, pressure = conditions[1], conditions[2], conditions[3]
        print(f"  {temp}°F, {humidity}% humidity, {pressure}\" pressure → {pred_weather}")
        print(f"    ({description})")
    
    print(f"\n🎉 WEATHER LEARNING SUCCESS!")
    print(f"Your neural network learned to predict weather for {location['city']}, Illinois!")
    print("It discovered relationships between temperature, humidity, pressure, and weather conditions")
    
    return model_trainer, weather_df, accuracy

if __name__ == "__main__":
    weather_pattern_analysis()