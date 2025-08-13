import numpy as np
import time
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error

class ModelTrainer:
    def __init__(self, problem_type, config):
        self.problem_type = problem_type
        self.config = config
        self.model = None
        self.training_history = None
        self.create_model()
    
    def create_model(self):
        """Create a neural network model based on problem type"""
        if self.problem_type == "Classification":
            self.model = MLPClassifier(**self.config)
        else:
            self.model = MLPRegressor(**self.config)
    
    def reset_model(self):
        """Reset the model to initial state"""
        self.create_model()
        self.training_history = None
    
    def train_with_progress(self, X, y, progress_bar, status_text, loss_plot, score_plot, visualizer):
        """Train model with real-time progress updates"""
        # Split data for validation
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Initialize history tracking
        history = {
            'loss': [],
            'train_score': [],
            'validation_score': [],
            'iteration': []
        }
        
        # Create a custom callback for progress tracking
        class ProgressCallback:
            def __init__(self, model_trainer, X_train, X_val, y_train, y_val, history, 
                        progress_bar, status_text, loss_plot, score_plot, visualizer):
                self.model_trainer = model_trainer
                self.X_train = X_train
                self.X_val = X_val
                self.y_train = y_train
                self.y_val = y_val
                self.history = history
                self.progress_bar = progress_bar
                self.status_text = status_text
                self.loss_plot = loss_plot
                self.score_plot = score_plot
                self.visualizer = visualizer
                self.iteration = 0
            
            def __call__(self, model):
                self.iteration += 1
                
                # Update progress
                progress = min(self.iteration / model.max_iter, 1.0)
                self.progress_bar.progress(progress)
                
                # Get current loss
                current_loss = model.loss_
                
                # Calculate scores
                train_pred = model.predict(self.X_train)
                val_pred = model.predict(self.X_val)
                
                if self.model_trainer.problem_type == "Classification":
                    train_score = accuracy_score(self.y_train, train_pred)
                    val_score = accuracy_score(self.y_val, val_pred)
                    score_name = "Accuracy"
                else:
                    train_score = r2_score(self.y_train, train_pred)
                    val_score = r2_score(self.y_val, val_pred)
                    score_name = "R² Score"
                
                # Update history
                self.history['loss'].append(current_loss)
                self.history['train_score'].append(train_score)
                self.history['validation_score'].append(val_score)
                self.history['iteration'].append(self.iteration)
                
                # Update status
                self.status_text.text(f"Iteration {self.iteration}/{model.max_iter} | "
                                    f"Loss: {current_loss:.4f} | "
                                    f"Train {score_name}: {train_score:.4f} | "
                                    f"Val {score_name}: {val_score:.4f}")
                
                # Update plots every 10 iterations or at the end
                if self.iteration % 10 == 0 or progress >= 1.0:
                    # Loss plot
                    fig_loss = self.visualizer.plot_loss_curve(self.history['loss'])
                    self.loss_plot.plotly_chart(fig_loss, use_container_width=True)
                    
                    # Score plot
                    fig_score = self.visualizer.plot_score_curves(
                        self.history['train_score'], 
                        self.history['validation_score'],
                        score_name
                    )
                    self.score_plot.plotly_chart(fig_score, use_container_width=True)
                
                return False  # Continue training
        
        # Create callback
        callback = ProgressCallback(self, X_train, X_val, y_train, y_val, history,
                                  progress_bar, status_text, loss_plot, score_plot, visualizer)
        
        # Custom training loop with callback
        try:
            status_text.text("Starting training...")
            
            # Enhanced training with iterative learning demonstration
            import time
            
            # Train model incrementally to show learning progress
            self.model.warm_start = True
            batch_iterations = min(50, self.model.max_iter // 10)
            
            for epoch in range(0, self.model.max_iter, batch_iterations):
                # Set current max iterations
                current_max_iter = min(epoch + batch_iterations, self.model.max_iter)
                self.model.max_iter = current_max_iter
                
                # Train for this batch
                self.model.fit(X_train, y_train)
                
                # Update callback to show learning progress
                callback(self.model)
                
                # Small delay to visualize learning
                time.sleep(0.1)
                
                # Break if converged
                if hasattr(self.model, 'n_iter_') and self.model.n_iter_ < current_max_iter:
                    break
            
            progress_bar.progress(1.0)
            status_text.text("Training completed! Network learned the patterns.")
            
        except Exception as e:
            status_text.text(f"Training error: {str(e)}")
            raise e
        
        # Store final history
        self.training_history = history
        return history
    
    def predict(self, X):
        """Make predictions with the trained model"""
        if self.model is None:
            raise ValueError("Model has not been trained yet")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities (classification only)"""
        if self.problem_type != "Classification":
            raise ValueError("predict_proba only available for classification")
        if self.model is None:
            raise ValueError("Model has not been trained yet")
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            raise ValueError("Model does not support probability predictions")
    
    def get_model_info(self):
        """Get information about the trained model"""
        if self.model is None:
            return "Model not initialized"
        
        info = {
            'problem_type': self.problem_type,
            'n_features': self.model.n_features_in_ if hasattr(self.model, 'n_features_in_') else 'Unknown',
            'n_layers': self.model.n_layers_ if hasattr(self.model, 'n_layers_') else 'Unknown',
            'n_iter': self.model.n_iter_ if hasattr(self.model, 'n_iter_') else 'Unknown',
            'loss': self.model.loss_ if hasattr(self.model, 'loss_') else 'Unknown'
        }
        
        return info
