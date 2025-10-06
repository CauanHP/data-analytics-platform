"""
Advanced Visualization Service for Data Analytics Platform
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from typing import Dict, Any, List, Optional
import io
import base64


class VisualizationService:
    """Advanced Visualization Service"""
    
    def __init__(self):
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def create_correlation_heatmap(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Create correlation heatmap"""
        # Select only numeric columns
        numeric_df = df.select_dtypes(include=[np.number])
        
        # Calculate correlation matrix
        corr_matrix = numeric_df.corr()
        
        # Create plotly heatmap
        fig = px.imshow(
            corr_matrix,
            text_auto=True,
            aspect="auto",
            title="Correlation Heatmap",
            color_continuous_scale="RdBu_r"
        )
        
        return {
            "plot": fig.to_json(),
            "correlation_matrix": corr_matrix.to_dict()
        }
    
    def create_distribution_plots(self, df: pd.DataFrame, columns: List[str]) -> Dict[str, Any]:
        """Create distribution plots for specified columns"""
        plots = {}
        
        for col in columns:
            if col in df.columns:
                if df[col].dtype in ['int64', 'float64']:
                    # Histogram
                    fig = px.histogram(
                        df, x=col, 
                        title=f"Distribution of {col}",
                        nbins=30
                    )
                    plots[f"{col}_histogram"] = fig.to_json()
                    
                    # Box plot
                    fig = px.box(
                        df, y=col,
                        title=f"Box Plot of {col}"
                    )
                    plots[f"{col}_boxplot"] = fig.to_json()
                    
                elif df[col].dtype == 'object':
                    # Bar plot for categorical
                    value_counts = df[col].value_counts().head(20)
                    fig = px.bar(
                        x=value_counts.index,
                        y=value_counts.values,
                        title=f"Distribution of {col}",
                        labels={'x': col, 'y': 'Count'}
                    )
                    plots[f"{col}_barplot"] = fig.to_json()
        
        return plots
    
    def create_scatter_matrix(self, df: pd.DataFrame, columns: List[str]) -> Dict[str, Any]:
        """Create scatter matrix plot"""
        # Select only numeric columns
        numeric_columns = [col for col in columns if col in df.columns and df[col].dtype in ['int64', 'float64']]
        
        if len(numeric_columns) < 2:
            return {"error": "Need at least 2 numeric columns"}
        
        # Create scatter matrix
        fig = px.scatter_matrix(
            df[numeric_columns],
            title="Scatter Matrix",
            dimensions=numeric_columns
        )
        
        return {"plot": fig.to_json()}
    
    def create_time_series_plot(self, df: pd.DataFrame, date_column: str, 
                               value_columns: List[str]) -> Dict[str, Any]:
        """Create time series plot"""
        if date_column not in df.columns:
            return {"error": f"Date column {date_column} not found"}
        
        # Convert date column to datetime
        df[date_column] = pd.to_datetime(df[date_column])
        
        # Create subplots
        fig = make_subplots(
            rows=len(value_columns), cols=1,
            subplot_titles=value_columns,
            vertical_spacing=0.1
        )
        
        for i, col in enumerate(value_columns, 1):
            if col in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df[date_column],
                        y=df[col],
                        mode='lines',
                        name=col
                    ),
                    row=i, col=1
                )
        
        fig.update_layout(
            title="Time Series Analysis",
            height=300 * len(value_columns),
            showlegend=True
        )
        
        return {"plot": fig.to_json()}
    
    def create_clustering_visualization(self, df: pd.DataFrame, cluster_column: str, 
                                      x_column: str, y_column: str) -> Dict[str, Any]:
        """Create clustering visualization"""
        if cluster_column not in df.columns or x_column not in df.columns or y_column not in df.columns:
            return {"error": "Required columns not found"}
        
        # Create scatter plot with clusters
        fig = px.scatter(
            df, x=x_column, y=y_column, color=cluster_column,
            title=f"Clustering Visualization: {x_column} vs {y_column}",
            hover_data=df.columns.tolist()
        )
        
        return {"plot": fig.to_json()}
    
    def create_pca_visualization(self, pca_data: Dict[str, Any], 
                               color_column: Optional[str] = None) -> Dict[str, Any]:
        """Create PCA visualization"""
        if "transformed_data" not in pca_data:
            return {"error": "PCA data not found"}
        
        df_pca = pd.DataFrame(pca_data["transformed_data"])
        
        if len(df_pca.columns) >= 2:
            # 2D PCA plot
            fig = px.scatter(
                df_pca, x='PC1', y='PC2',
                title="PCA Visualization (2D)",
                color=color_column if color_column and color_column in df_pca.columns else None
            )
            
            # Add explained variance to title
            explained_var = pca_data.get("explained_variance_ratio", [0, 0])
            fig.update_layout(
                title=f"PCA Visualization (2D) - Explained Variance: PC1={explained_var[0]:.2%}, PC2={explained_var[1]:.2%}"
            )
            
            return {"plot_2d": fig.to_json()}
        
        return {"error": "Insufficient PCA components"}
    
    def create_feature_importance_plot(self, feature_importance: Dict[str, float]) -> Dict[str, Any]:
        """Create feature importance plot"""
        if not feature_importance:
            return {"error": "No feature importance data"}
        
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        features, importance = zip(*sorted_features)
        
        # Create bar plot
        fig = px.bar(
            x=list(importance),
            y=list(features),
            orientation='h',
            title="Feature Importance",
            labels={'x': 'Importance', 'y': 'Features'}
        )
        
        return {"plot": fig.to_json()}
    
    def create_advanced_dashboard(self, df: pd.DataFrame, 
                                target_column: Optional[str] = None) -> Dict[str, Any]:
        """Create an advanced dashboard with multiple visualizations"""
        dashboard = {}
        
        # Basic statistics
        dashboard["statistics"] = {
            "shape": df.shape,
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "numeric_summary": df.describe().to_dict() if len(df.select_dtypes(include=[np.number]).columns) > 0 else {}
        }
        
        # Correlation heatmap
        if len(df.select_dtypes(include=[np.number]).columns) > 1:
            dashboard["correlation"] = self.create_correlation_heatmap(df)
        
        # Distribution plots for numeric columns
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_columns:
            dashboard["distributions"] = self.create_distribution_plots(df, numeric_columns[:5])
        
        # Categorical analysis
        categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
        if categorical_columns:
            dashboard["categorical"] = self.create_distribution_plots(df, categorical_columns[:3])
        
        # Scatter matrix for numeric columns
        if len(numeric_columns) >= 2:
            dashboard["scatter_matrix"] = self.create_scatter_matrix(df, numeric_columns[:4])
        
        return dashboard
    
    def create_prediction_visualization(self, actual: List[float], predicted: List[float], 
                                      title: str = "Prediction vs Actual") -> Dict[str, Any]:
        """Create prediction visualization"""
        # Create scatter plot
        fig = px.scatter(
            x=actual, y=predicted,
            title=title,
            labels={'x': 'Actual', 'y': 'Predicted'}
        )
        
        # Add perfect prediction line
        min_val = min(min(actual), min(predicted))
        max_val = max(max(actual), max(predicted))
        
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='Perfect Prediction',
                line=dict(dash='dash', color='red')
            )
        )
        
        # Calculate R²
        correlation_matrix = np.corrcoef(actual, predicted)
        r_squared = correlation_matrix[0, 1] ** 2
        
        fig.update_layout(
            title=f"{title} (R² = {r_squared:.3f})"
        )
        
        return {"plot": fig.to_json(), "r_squared": r_squared}
    
    def export_plot_as_image(self, plot_json: str, format: str = "png", 
                           width: int = 800, height: int = 600) -> str:
        """Export plot as base64 encoded image"""
        try:
            fig = go.Figure(json.loads(plot_json))
            img_bytes = fig.to_image(format=format, width=width, height=height)
            return base64.b64encode(img_bytes).decode()
        except Exception as e:
            return f"Error exporting plot: {str(e)}"

