"""
Advanced Data Processing Service
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import re
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer, KNNImputer
import warnings
warnings.filterwarnings('ignore')


class DataProcessor:
    """Advanced Data Processing Service"""
    
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.imputers = {}
    
    def clean_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Clean and preprocess data"""
        original_shape = df.shape
        cleaning_report = {
            "original_shape": original_shape,
            "operations": [],
            "final_shape": None,
            "removed_columns": [],
            "removed_rows": 0
        }
        
        # Remove completely empty columns
        empty_columns = df.columns[df.isnull().all()].tolist()
        if empty_columns:
            df = df.drop(columns=empty_columns)
            cleaning_report["removed_columns"].extend(empty_columns)
            cleaning_report["operations"].append(f"Removed {len(empty_columns)} empty columns")
        
        # Remove duplicate rows
        initial_rows = len(df)
        df = df.drop_duplicates()
        removed_rows = initial_rows - len(df)
        if removed_rows > 0:
            cleaning_report["removed_rows"] = removed_rows
            cleaning_report["operations"].append(f"Removed {removed_rows} duplicate rows")
        
        # Clean column names
        df.columns = [self._clean_column_name(col) for col in df.columns]
        
        cleaning_report["final_shape"] = df.shape
        cleaning_report["operations"].append("Cleaned column names")
        
        return df, cleaning_report
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = "auto") -> Dict[str, Any]:
        """Handle missing values in the dataset"""
        missing_report = {
            "missing_before": df.isnull().sum().to_dict(),
            "strategy_used": {},
            "missing_after": {}
        }
        
        for column in df.columns:
            if df[column].isnull().sum() > 0:
                if strategy == "auto":
                    # Auto-select strategy based on data type
                    if df[column].dtype in ['int64', 'float64']:
                        col_strategy = "mean"
                    else:
                        col_strategy = "most_frequent"
                else:
                    col_strategy = strategy
                
                missing_report["strategy_used"][column] = col_strategy
                
                if col_strategy == "mean":
                    df[column] = df[column].fillna(df[column].mean())
                elif col_strategy == "median":
                    df[column] = df[column].fillna(df[column].median())
                elif col_strategy == "mode":
                    df[column] = df[column].fillna(df[column].mode()[0] if not df[column].mode().empty else "")
                elif col_strategy == "most_frequent":
                    df[column] = df[column].fillna(df[column].value_counts().index[0])
                elif col_strategy == "drop":
                    df = df.dropna(subset=[column])
                elif col_strategy == "knn":
                    if column not in self.imputers:
                        self.imputers[column] = KNNImputer(n_neighbors=5)
                    numeric_data = df.select_dtypes(include=[np.number])
                    if len(numeric_data.columns) > 1:
                        imputed_data = self.imputers[column].fit_transform(numeric_data)
                        df[numeric_data.columns] = imputed_data
        
        missing_report["missing_after"] = df.isnull().sum().to_dict()
        return df, missing_report
    
    def detect_outliers(self, df: pd.DataFrame, method: str = "iqr") -> Dict[str, Any]:
        """Detect outliers in numeric columns"""
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        outlier_report = {
            "method": method,
            "outliers": {},
            "outlier_indices": set()
        }
        
        for column in numeric_columns:
            if method == "iqr":
                Q1 = df[column].quantile(0.25)
                Q3 = df[column].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
                
            elif method == "zscore":
                z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
                outliers = df[z_scores > 3]
            
            elif method == "modified_zscore":
                median = df[column].median()
                mad = np.median(np.abs(df[column] - median))
                modified_z_scores = 0.6745 * (df[column] - median) / mad
                outliers = df[np.abs(modified_z_scores) > 3.5]
            
            outlier_report["outliers"][column] = {
                "count": len(outliers),
                "percentage": len(outliers) / len(df) * 100,
                "indices": outliers.index.tolist()
            }
            outlier_report["outlier_indices"].update(outliers.index.tolist())
        
        return outlier_report
    
    def remove_outliers(self, df: pd.DataFrame, outlier_indices: List[int]) -> pd.DataFrame:
        """Remove outliers from dataset"""
        return df.drop(index=outlier_indices)
    
    def encode_categorical_variables(self, df: pd.DataFrame, method: str = "label") -> Dict[str, Any]:
        """Encode categorical variables"""
        categorical_columns = df.select_dtypes(include=['object']).columns
        encoding_report = {
            "method": method,
            "encoded_columns": {},
            "mappings": {}
        }
        
        for column in categorical_columns:
            if method == "label":
                if column not in self.encoders:
                    self.encoders[column] = LabelEncoder()
                    df[column] = self.encoders[column].fit_transform(df[column].astype(str))
                else:
                    df[column] = self.encoders[column].transform(df[column].astype(str))
                
                encoding_report["encoded_columns"][column] = "label_encoded"
                encoding_report["mappings"][column] = dict(zip(
                    self.encoders[column].classes_,
                    self.encoders[column].transform(self.encoders[column].classes_)
                ))
            
            elif method == "onehot":
                # Create dummy variables
                dummies = pd.get_dummies(df[column], prefix=column)
                df = pd.concat([df.drop(columns=[column]), dummies], axis=1)
                encoding_report["encoded_columns"][column] = f"onehot_{len(dummies.columns)}_columns"
        
        return df, encoding_report
    
    def scale_features(self, df: pd.DataFrame, method: str = "standard", 
                      columns: Optional[List[str]] = None) -> Dict[str, Any]:
        """Scale numeric features"""
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        scaling_report = {
            "method": method,
            "scaled_columns": columns,
            "scaler_info": {}
        }
        
        for column in columns:
            if column in df.columns:
                if method == "standard":
                    scaler = StandardScaler()
                elif method == "minmax":
                    scaler = MinMaxScaler()
                else:
                    raise ValueError(f"Unsupported scaling method: {method}")
                
                df[column] = scaler.fit_transform(df[[column]]).flatten()
                self.scalers[column] = scaler
                
                scaling_report["scaler_info"][column] = {
                    "mean": scaler.mean_[0] if hasattr(scaler, 'mean_') else None,
                    "scale": scaler.scale_[0] if hasattr(scaler, 'scale_') else None,
                    "min": scaler.data_min_[0] if hasattr(scaler, 'data_min_') else None,
                    "max": scaler.data_max_[0] if hasattr(scaler, 'data_max_') else None
                }
        
        return df, scaling_report
    
    def create_features(self, df: pd.DataFrame, operations: List[str]) -> Dict[str, Any]:
        """Create new features from existing ones"""
        feature_creation_report = {
            "operations": operations,
            "created_features": [],
            "failed_operations": []
        }
        
        for operation in operations:
            try:
                if operation == "date_features":
                    df, created = self._create_date_features(df)
                    feature_creation_report["created_features"].extend(created)
                
                elif operation == "interaction_features":
                    df, created = self._create_interaction_features(df)
                    feature_creation_report["created_features"].extend(created)
                
                elif operation == "polynomial_features":
                    df, created = self._create_polynomial_features(df)
                    feature_creation_report["created_features"].extend(created)
                
                elif operation == "statistical_features":
                    df, created = self._create_statistical_features(df)
                    feature_creation_report["created_features"].extend(created)
                
            except Exception as e:
                feature_creation_report["failed_operations"].append({
                    "operation": operation,
                    "error": str(e)
                })
        
        return df, feature_creation_report
    
    def _clean_column_name(self, name: str) -> str:
        """Clean column name"""
        # Remove special characters and replace with underscore
        name = re.sub(r'[^a-zA-Z0-9_]', '_', str(name))
        # Remove multiple underscores
        name = re.sub(r'_+', '_', name)
        # Remove leading/trailing underscores
        name = name.strip('_')
        # Convert to lowercase
        return name.lower()
    
    def _create_date_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Create date-related features"""
        created_features = []
        date_columns = []
        
        # Find date columns
        for column in df.columns:
            if df[column].dtype == 'object':
                try:
                    pd.to_datetime(df[column].head(10))
                    date_columns.append(column)
                except:
                    pass
        
        for column in date_columns:
            df[column] = pd.to_datetime(df[column])
            
            # Extract date components
            df[f"{column}_year"] = df[column].dt.year
            df[f"{column}_month"] = df[column].dt.month
            df[f"{column}_day"] = df[column].dt.day
            df[f"{column}_weekday"] = df[column].dt.weekday
            df[f"{column}_quarter"] = df[column].dt.quarter
            
            created_features.extend([
                f"{column}_year", f"{column}_month", f"{column}_day",
                f"{column}_weekday", f"{column}_quarter"
            ])
        
        return df, created_features
    
    def _create_interaction_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Create interaction features between numeric columns"""
        created_features = []
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Create pairwise interactions for first few columns
        for i, col1 in enumerate(numeric_columns[:3]):
            for col2 in numeric_columns[i+1:4]:
                interaction_name = f"{col1}_x_{col2}"
                df[interaction_name] = df[col1] * df[col2]
                created_features.append(interaction_name)
        
        return df, created_features
    
    def _create_polynomial_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Create polynomial features"""
        created_features = []
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Create squared features for first few columns
        for column in numeric_columns[:3]:
            squared_name = f"{column}_squared"
            df[squared_name] = df[column] ** 2
            created_features.append(squared_name)
        
        return df, created_features
    
    def _create_statistical_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Create statistical features"""
        created_features = []
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_columns) > 1:
            # Row-wise statistics
            df["row_sum"] = df[numeric_columns].sum(axis=1)
            df["row_mean"] = df[numeric_columns].mean(axis=1)
            df["row_std"] = df[numeric_columns].std(axis=1)
            df["row_max"] = df[numeric_columns].max(axis=1)
            df["row_min"] = df[numeric_columns].min(axis=1)
            
            created_features.extend(["row_sum", "row_mean", "row_std", "row_max", "row_min"])
        
        return df, created_features
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get comprehensive data summary"""
        summary = {
            "basic_info": {
                "shape": df.shape,
                "columns": df.columns.tolist(),
                "dtypes": df.dtypes.to_dict(),
                "memory_usage": df.memory_usage(deep=True).sum()
            },
            "missing_values": df.isnull().sum().to_dict(),
            "duplicate_rows": df.duplicated().sum(),
            "numeric_summary": df.describe().to_dict() if len(df.select_dtypes(include=[np.number]).columns) > 0 else {},
            "categorical_summary": {}
        }
        
        # Categorical summary
        categorical_columns = df.select_dtypes(include=['object']).columns
        for column in categorical_columns:
            summary["categorical_summary"][column] = {
                "unique_values": df[column].nunique(),
                "most_common": df[column].value_counts().head(5).to_dict(),
                "missing_percentage": (df[column].isnull().sum() / len(df)) * 100
            }
        
        return summary

