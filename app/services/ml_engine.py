"""
Machine Learning Engine for Data Analytics Platform
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC, SVR
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
import joblib
import json
from typing import Dict, Any, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class MLEngine:
    """Advanced Machine Learning Engine"""
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.feature_importance = {}
    
    def prepare_data(self, df: pd.DataFrame, target_column: str, 
                    test_size: float = 0.2, random_state: int = 42) -> Tuple:
        """Prepare data for machine learning"""
        # Separate features and target
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Handle categorical variables
        categorical_columns = X.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col not in self.encoders:
                self.encoders[col] = LabelEncoder()
                X[col] = self.encoders[col].fit_transform(X[col].astype(str))
            else:
                X[col] = self.encoders[col].transform(X[col].astype(str))
        
        # Handle missing values
        X = X.fillna(X.mean())
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scalers[target_column] = scaler
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=random_state
        )
        
        return X_train, X_test, y_train, y_test, X.columns.tolist()
    
    def train_classification_model(self, df: pd.DataFrame, target_column: str, 
                                 model_type: str = "random_forest") -> Dict[str, Any]:
        """Train a classification model"""
        X_train, X_test, y_train, y_test, feature_names = self.prepare_data(df, target_column)
        
        # Select model
        if model_type == "random_forest":
            model = RandomForestClassifier(n_estimators=100, random_state=42)
        elif model_type == "logistic_regression":
            model = LogisticRegression(random_state=42)
        elif model_type == "svm":
            model = SVC(random_state=42)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        # Feature importance
        if hasattr(model, 'feature_importances_'):
            importance = dict(zip(feature_names, model.feature_importances_))
            self.feature_importance[target_column] = importance
        
        # Store model
        self.models[target_column] = model
        
        return {
            "model_type": model_type,
            "accuracy": accuracy,
            "classification_report": report,
            "feature_importance": self.feature_importance.get(target_column, {}),
            "test_size": len(X_test),
            "train_size": len(X_train)
        }
    
    def train_regression_model(self, df: pd.DataFrame, target_column: str, 
                             model_type: str = "random_forest") -> Dict[str, Any]:
        """Train a regression model"""
        X_train, X_test, y_train, y_test, feature_names = self.prepare_data(df, target_column)
        
        # Select model
        if model_type == "random_forest":
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        elif model_type == "linear_regression":
            model = LinearRegression()
        elif model_type == "svr":
            model = SVR()
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Feature importance
        if hasattr(model, 'feature_importances_'):
            importance = dict(zip(feature_names, model.feature_importances_))
            self.feature_importance[target_column] = importance
        
        # Store model
        self.models[target_column] = model
        
        return {
            "model_type": model_type,
            "mse": mse,
            "r2_score": r2,
            "rmse": np.sqrt(mse),
            "feature_importance": self.feature_importance.get(target_column, {}),
            "test_size": len(X_test),
            "train_size": len(X_train)
        }
    
    def perform_clustering(self, df: pd.DataFrame, n_clusters: int = 3, 
                          algorithm: str = "kmeans") -> Dict[str, Any]:
        """Perform clustering analysis"""
        # Prepare data
        X = df.select_dtypes(include=[np.number])
        X = X.fillna(X.mean())
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Select algorithm
        if algorithm == "kmeans":
            model = KMeans(n_clusters=n_clusters, random_state=42)
        elif algorithm == "dbscan":
            model = DBSCAN(eps=0.5, min_samples=5)
        else:
            raise ValueError(f"Unsupported clustering algorithm: {algorithm}")
        
        # Fit model
        clusters = model.fit_predict(X_scaled)
        
        # Add clusters to dataframe
        df_clustered = df.copy()
        df_clustered['cluster'] = clusters
        
        # Calculate cluster statistics
        cluster_stats = {}
        for cluster_id in np.unique(clusters):
            if cluster_id == -1:  # Noise points in DBSCAN
                continue
            cluster_data = df_clustered[df_clustered['cluster'] == cluster_id]
            cluster_stats[f"cluster_{cluster_id}"] = {
                "size": len(cluster_data),
                "percentage": len(cluster_data) / len(df_clustered) * 100,
                "mean_values": cluster_data.select_dtypes(include=[np.number]).mean().to_dict()
            }
        
        return {
            "algorithm": algorithm,
            "n_clusters": n_clusters,
            "cluster_distribution": cluster_stats,
            "silhouette_score": self._calculate_silhouette_score(X_scaled, clusters),
            "clustered_data": df_clustered.to_dict('records')
        }
    
    def perform_pca(self, df: pd.DataFrame, n_components: int = 2) -> Dict[str, Any]:
        """Perform Principal Component Analysis"""
        # Prepare data
        X = df.select_dtypes(include=[np.number])
        X = X.fillna(X.mean())
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Perform PCA
        pca = PCA(n_components=n_components)
        X_pca = pca.fit_transform(X_scaled)
        
        # Create results dataframe
        pca_df = pd.DataFrame(X_pca, columns=[f'PC{i+1}' for i in range(n_components)])
        
        return {
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "cumulative_variance_ratio": np.cumsum(pca.explained_variance_ratio_).tolist(),
            "components": pca.components_.tolist(),
            "feature_names": X.columns.tolist(),
            "transformed_data": pca_df.to_dict('records')
        }
    
    def feature_selection(self, df: pd.DataFrame, target_column: str, 
                         k: int = 10) -> Dict[str, Any]:
        """Perform feature selection"""
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Handle categorical variables
        categorical_columns = X.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col not in self.encoders:
                self.encoders[col] = LabelEncoder()
                X[col] = self.encoders[col].fit_transform(X[col].astype(str))
            else:
                X[col] = self.encoders[col].transform(X[col].astype(str))
        
        # Handle missing values
        X = X.fillna(X.mean())
        
        # Feature selection
        selector = SelectKBest(score_func=f_classif, k=min(k, len(X.columns)))
        X_selected = selector.fit_transform(X, y)
        
        # Get selected features
        selected_features = X.columns[selector.get_support()].tolist()
        feature_scores = dict(zip(X.columns, selector.scores_))
        
        return {
            "selected_features": selected_features,
            "feature_scores": feature_scores,
            "selected_data": X_selected.tolist()
        }
    
    def predict(self, model_name: str, data: List[Dict[str, Any]]) -> List[Any]:
        """Make predictions using a trained model"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]
        scaler = self.scalers.get(model_name)
        
        # Convert data to DataFrame
        df = pd.DataFrame(data)
        
        # Apply same preprocessing
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col in self.encoders:
                df[col] = self.encoders[col].transform(df[col].astype(str))
        
        df = df.fillna(df.mean())
        
        if scaler:
            df_scaled = scaler.transform(df)
        else:
            df_scaled = df.values
        
        # Make predictions
        predictions = model.predict(df_scaled)
        
        return predictions.tolist()
    
    def _calculate_silhouette_score(self, X: np.ndarray, clusters: np.ndarray) -> float:
        """Calculate silhouette score for clustering"""
        try:
            from sklearn.metrics import silhouette_score
            return silhouette_score(X, clusters)
        except:
            return 0.0
    
    def save_model(self, model_name: str, filepath: str):
        """Save a trained model"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model_data = {
            "model": self.models[model_name],
            "scaler": self.scalers.get(model_name),
            "encoders": self.encoders,
            "feature_importance": self.feature_importance.get(model_name, {})
        }
        
        joblib.dump(model_data, filepath)
    
    def load_model(self, filepath: str, model_name: str):
        """Load a trained model"""
        model_data = joblib.load(filepath)
        
        self.models[model_name] = model_data["model"]
        if model_data["scaler"]:
            self.scalers[model_name] = model_data["scaler"]
        self.encoders.update(model_data["encoders"])
        self.feature_importance[model_name] = model_data["feature_importance"]

