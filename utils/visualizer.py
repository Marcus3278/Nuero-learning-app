import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np

class Visualizer:
    def __init__(self):
        self.colors = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e', 
            'success': '#2ca02c',
            'danger': '#d62728',
            'warning': '#ff7f0e',
            'info': '#17a2b8'
        }
    
    def plot_loss_curve(self, loss_history):
        """Plot training loss curve"""
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=list(range(1, len(loss_history) + 1)),
            y=loss_history,
            mode='lines',
            name='Training Loss',
            line=dict(color=self.colors['danger'], width=2)
        ))
        
        fig.update_layout(
            title='Training Loss Over Time',
            xaxis_title='Iteration',
            yaxis_title='Loss',
            hovermode='x unified',
            height=400
        )
        
        return fig
    
    def plot_score_curves(self, train_scores, val_scores, score_name="Score"):
        """Plot training and validation score curves"""
        fig = go.Figure()
        
        iterations = list(range(1, len(train_scores) + 1))
        
        fig.add_trace(go.Scatter(
            x=iterations,
            y=train_scores,
            mode='lines',
            name=f'Training {score_name}',
            line=dict(color=self.colors['primary'], width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=iterations,
            y=val_scores,
            mode='lines',
            name=f'Validation {score_name}',
            line=dict(color=self.colors['secondary'], width=2)
        ))
        
        fig.update_layout(
            title=f'{score_name} Over Time',
            xaxis_title='Iteration',
            yaxis_title=score_name,
            hovermode='x unified',
            height=400
        )
        
        return fig
    
    def plot_training_curves(self, history):
        """Plot comprehensive training curves"""
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Loss Curve', 'Training vs Validation Score', 
                          'Score Distribution', 'Learning Progress'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        iterations = list(range(1, len(history['loss']) + 1))
        
        # Loss curve
        fig.add_trace(
            go.Scatter(x=iterations, y=history['loss'], 
                      mode='lines', name='Loss',
                      line=dict(color=self.colors['danger'])),
            row=1, col=1
        )
        
        # Training vs Validation scores
        fig.add_trace(
            go.Scatter(x=iterations, y=history['train_score'], 
                      mode='lines', name='Training Score',
                      line=dict(color=self.colors['primary'])),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(x=iterations, y=history['validation_score'], 
                      mode='lines', name='Validation Score',
                      line=dict(color=self.colors['secondary'])),
            row=1, col=2
        )
        
        # Score distribution (histogram)
        fig.add_trace(
            go.Histogram(x=history['train_score'], name='Train Score Dist',
                        opacity=0.7, nbinsx=20),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Histogram(x=history['validation_score'], name='Val Score Dist',
                        opacity=0.7, nbinsx=20),
            row=2, col=1
        )
        
        # Learning progress (improvement rate)
        if len(history['loss']) > 1:
            loss_diff = np.diff(history['loss'])
            fig.add_trace(
                go.Scatter(x=iterations[1:], y=loss_diff, 
                          mode='lines', name='Loss Change',
                          line=dict(color=self.colors['success'])),
                row=2, col=2
            )
        
        fig.update_layout(height=800, title_text="Complete Training Analysis")
        return fig
    
    def plot_network_weights(self, weights_list):
        """Visualize neural network weights"""
        fig = make_subplots(
            rows=1, cols=len(weights_list),
            subplot_titles=[f'Layer {i+1} Weights' for i in range(len(weights_list))]
        )
        
        for i, weights in enumerate(weights_list):
            # Create heatmap for weights
            heatmap = go.Heatmap(
                z=weights,
                colorscale='RdBu',
                name=f'Layer {i+1}'
            )
            
            fig.add_trace(heatmap, row=1, col=i+1)
        
        fig.update_layout(
            height=400,
            title_text="Neural Network Weight Matrices"
        )
        
        return fig
    
    def plot_prediction_distribution(self, y_true, y_pred, problem_type):
        """Plot prediction vs actual values"""
        if problem_type == "Classification":
            # Confusion matrix style plot
            fig = px.scatter(x=y_true, y=y_pred, 
                           title="Predictions vs Actual Values",
                           labels={'x': 'Actual', 'y': 'Predicted'})
            
            # Add diagonal line
            min_val, max_val = min(min(y_true), min(y_pred)), max(max(y_true), max(y_pred))
            fig.add_trace(go.Scatter(x=[min_val, max_val], y=[min_val, max_val],
                                   mode='lines', name='Perfect Prediction',
                                   line=dict(dash='dash', color='red')))
        else:
            # Regression scatter plot
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=y_true, y=y_pred,
                mode='markers',
                name='Predictions',
                marker=dict(color=self.colors['primary'], opacity=0.6)
            ))
            
            # Add diagonal line for perfect predictions
            min_val, max_val = min(min(y_true), min(y_pred)), max(max(y_true), max(y_pred))
            fig.add_trace(go.Scatter(
                x=[min_val, max_val], y=[min_val, max_val],
                mode='lines', name='Perfect Prediction',
                line=dict(dash='dash', color='red')
            ))
            
            fig.update_layout(
                title="Predictions vs Actual Values",
                xaxis_title="Actual Values",
                yaxis_title="Predicted Values"
            )
        
        return fig
    
    def plot_feature_importance(self, importance_scores, feature_names):
        """Plot feature importance (if available)"""
        fig = go.Figure(data=[
            go.Bar(
                x=importance_scores,
                y=feature_names,
                orientation='h',
                marker_color=self.colors['primary']
            )
        ])
        
        fig.update_layout(
            title="Feature Importance",
            xaxis_title="Importance Score",
            yaxis_title="Features",
            height=max(300, len(feature_names) * 30)
        )
        
        return fig
