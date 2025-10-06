"""
Streamlit Dashboard for Data Analytics Platform
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import json
from typing import Dict, Any, List

# Import our services
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.services.data_processor import DataProcessor
from app.services.ml_engine import MLEngine
from app.services.visualization import VisualizationService


def main():
    st.set_page_config(
        page_title="Advanced Data Analytics Platform",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("📊 Advanced Data Analytics Platform")
    st.markdown("---")
    
    # Initialize services
    if 'data_processor' not in st.session_state:
        st.session_state.data_processor = DataProcessor()
    if 'ml_engine' not in st.session_state:
        st.session_state.ml_engine = MLEngine()
    if 'viz_service' not in st.session_state:
        st.session_state.viz_service = VisualizationService()
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["Data Upload", "Data Exploration", "Data Processing", "Machine Learning", "Visualizations"]
    )
    
    if page == "Data Upload":
        data_upload_page()
    elif page == "Data Exploration":
        data_exploration_page()
    elif page == "Data Processing":
        data_processing_page()
    elif page == "Machine Learning":
        machine_learning_page()
    elif page == "Visualizations":
        visualizations_page()


def data_upload_page():
    st.header("📁 Data Upload")
    
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=['csv', 'xlsx', 'json'],
        help="Upload CSV, Excel, or JSON files"
    )
    
    if uploaded_file is not None:
        try:
            # Load data based on file type
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith('.xlsx'):
                df = pd.read_excel(uploaded_file)
            elif uploaded_file.name.endswith('.json'):
                df = pd.read_json(uploaded_file)
            
            # Store in session state
            st.session_state.df = df
            st.session_state.original_df = df.copy()
            
            st.success(f"✅ File uploaded successfully! Shape: {df.shape}")
            
            # Display basic info
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Rows", df.shape[0])
            with col2:
                st.metric("Columns", df.shape[1])
            with col3:
                st.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            with col4:
                st.metric("Missing Values", df.isnull().sum().sum())
            
            # Show data preview
            st.subheader("Data Preview")
            st.dataframe(df.head(10))
            
            # Show data types
            st.subheader("Data Types")
            st.dataframe(pd.DataFrame({
                'Column': df.columns,
                'Type': df.dtypes,
                'Non-Null Count': df.count(),
                'Null Count': df.isnull().sum()
            }))
            
        except Exception as e:
            st.error(f"Error loading file: {str(e)}")


def data_exploration_page():
    st.header("🔍 Data Exploration")
    
    if 'df' not in st.session_state:
        st.warning("Please upload a dataset first.")
        return
    
    df = st.session_state.df
    
    # Basic statistics
    st.subheader("📈 Basic Statistics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Numeric Columns Summary**")
        if len(df.select_dtypes(include=[np.number]).columns) > 0:
            st.dataframe(df.describe())
        else:
            st.info("No numeric columns found")
    
    with col2:
        st.write("**Missing Values**")
        missing_data = df.isnull().sum()
        missing_data = missing_data[missing_data > 0]
        if len(missing_data) > 0:
            st.dataframe(missing_data.to_frame('Missing Count'))
        else:
            st.success("No missing values found!")
    
    # Correlation analysis
    st.subheader("🔗 Correlation Analysis")
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    if len(numeric_columns) > 1:
        corr_matrix = df[numeric_columns].corr()
        
        # Create correlation heatmap
        fig = px.imshow(
            corr_matrix,
            text_auto=True,
            aspect="auto",
            title="Correlation Heatmap",
            color_continuous_scale="RdBu_r"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Show correlation table
        st.write("**Correlation Matrix**")
        st.dataframe(corr_matrix)
    else:
        st.info("Need at least 2 numeric columns for correlation analysis")
    
    # Distribution analysis
    st.subheader("📊 Distribution Analysis")
    
    # Select columns for distribution plots
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    if numeric_cols:
        selected_numeric = st.multiselect(
            "Select numeric columns for distribution plots",
            numeric_cols,
            default=numeric_cols[:3] if len(numeric_cols) >= 3 else numeric_cols
        )
        
        if selected_numeric:
            for col in selected_numeric:
                col1, col2 = st.columns(2)
                
                with col1:
                    # Histogram
                    fig = px.histogram(df, x=col, title=f"Distribution of {col}")
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    # Box plot
                    fig = px.box(df, y=col, title=f"Box Plot of {col}")
                    st.plotly_chart(fig, use_container_width=True)
    
    if categorical_cols:
        selected_categorical = st.multiselect(
            "Select categorical columns for analysis",
            categorical_cols,
            default=categorical_cols[:2] if len(categorical_cols) >= 2 else categorical_cols
        )
        
        if selected_categorical:
            for col in selected_categorical:
                value_counts = df[col].value_counts().head(10)
                fig = px.bar(
                    x=value_counts.index,
                    y=value_counts.values,
                    title=f"Top 10 values in {col}",
                    labels={'x': col, 'y': 'Count'}
                )
                st.plotly_chart(fig, use_container_width=True)


def data_processing_page():
    st.header("⚙️ Data Processing")
    
    if 'df' not in st.session_state:
        st.warning("Please upload a dataset first.")
        return
    
    df = st.session_state.df.copy()
    processor = st.session_state.data_processor
    
    st.subheader("🧹 Data Cleaning")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Clean Data"):
            df_cleaned, report = processor.clean_data(df)
            st.session_state.df = df_cleaned
            st.success("Data cleaned successfully!")
            st.json(report)
    
    with col2:
        if st.button("Reset to Original"):
            if 'original_df' in st.session_state:
                st.session_state.df = st.session_state.original_df.copy()
                st.success("Data reset to original!")
    
    st.subheader("🔧 Missing Values Handling")
    
    missing_strategy = st.selectbox(
        "Select strategy for missing values",
        ["auto", "mean", "median", "mode", "most_frequent", "drop", "knn"]
    )
    
    if st.button("Handle Missing Values"):
        df_processed, report = processor.handle_missing_values(df, missing_strategy)
        st.session_state.df = df_processed
        st.success("Missing values handled!")
        st.json(report)
    
    st.subheader("🎯 Outlier Detection")
    
    outlier_method = st.selectbox(
        "Select outlier detection method",
        ["iqr", "zscore", "modified_zscore"]
    )
    
    if st.button("Detect Outliers"):
        outlier_report = processor.detect_outliers(df, outlier_method)
        st.json(outlier_report)
        
        # Show outlier removal option
        if outlier_report["outlier_indices"]:
            if st.button("Remove Outliers"):
                df_no_outliers = processor.remove_outliers(df, list(outlier_report["outlier_indices"]))
                st.session_state.df = df_no_outliers
                st.success(f"Removed {len(outlier_report['outlier_indices'])} outliers!")
    
    st.subheader("🏷️ Feature Engineering")
    
    feature_operations = st.multiselect(
        "Select feature engineering operations",
        ["date_features", "interaction_features", "polynomial_features", "statistical_features"]
    )
    
    if st.button("Create Features") and feature_operations:
        df_features, report = processor.create_features(df, feature_operations)
        st.session_state.df = df_features
        st.success("Features created successfully!")
        st.json(report)
    
    st.subheader("📊 Current Data Summary")
    if 'df' in st.session_state:
        summary = processor.get_data_summary(st.session_state.df)
        st.json(summary)


def machine_learning_page():
    st.header("🤖 Machine Learning")
    
    if 'df' not in st.session_state:
        st.warning("Please upload a dataset first.")
        return
    
    df = st.session_state.df
    ml_engine = st.session_state.ml_engine
    
    st.subheader("🎯 Model Training")
    
    # Select target column
    target_column = st.selectbox(
        "Select target column",
        df.columns.tolist()
    )
    
    # Determine problem type
    if df[target_column].dtype in ['int64', 'float64']:
        if df[target_column].nunique() < 20:
            problem_type = "classification"
        else:
            problem_type = "regression"
    else:
        problem_type = "classification"
    
    st.info(f"Detected problem type: **{problem_type}**")
    
    # Select model type
    if problem_type == "classification":
        model_type = st.selectbox(
            "Select model type",
            ["random_forest", "logistic_regression", "svm"]
        )
    else:
        model_type = st.selectbox(
            "Select model type",
            ["random_forest", "linear_regression", "svr"]
        )
    
    # Train model
    if st.button("Train Model"):
        with st.spinner("Training model..."):
            try:
                if problem_type == "classification":
                    results = ml_engine.train_classification_model(df, target_column, model_type)
                else:
                    results = ml_engine.train_regression_model(df, target_column, model_type)
                
                st.success("Model trained successfully!")
                
                # Display results
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Model Performance**")
                    if problem_type == "classification":
                        st.metric("Accuracy", f"{results['accuracy']:.3f}")
                    else:
                        st.metric("R² Score", f"{results['r2_score']:.3f}")
                        st.metric("RMSE", f"{results['rmse']:.3f}")
                
                with col2:
                    st.write("**Dataset Info**")
                    st.metric("Training Size", results['train_size'])
                    st.metric("Test Size", results['test_size'])
                
                # Feature importance
                if results.get('feature_importance'):
                    st.subheader("🎯 Feature Importance")
                    importance_df = pd.DataFrame(
                        list(results['feature_importance'].items()),
                        columns=['Feature', 'Importance']
                    ).sort_values('Importance', ascending=True)
                    
                    fig = px.bar(
                        importance_df,
                        x='Importance',
                        y='Feature',
                        orientation='h',
                        title="Feature Importance"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                # Store results
                st.session_state.ml_results = results
                
            except Exception as e:
                st.error(f"Error training model: {str(e)}")
    
    # Clustering
    st.subheader("🔍 Clustering Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        n_clusters = st.slider("Number of clusters", 2, 10, 3)
    
    with col2:
        clustering_algorithm = st.selectbox(
            "Clustering algorithm",
            ["kmeans", "dbscan"]
        )
    
    if st.button("Perform Clustering"):
        with st.spinner("Performing clustering..."):
            try:
                clustering_results = ml_engine.perform_clustering(df, n_clusters, clustering_algorithm)
                st.success("Clustering completed!")
                
                # Display cluster distribution
                cluster_dist = clustering_results['cluster_distribution']
                cluster_df = pd.DataFrame([
                    {
                        'Cluster': cluster,
                        'Size': info['size'],
                        'Percentage': info['percentage']
                    }
                    for cluster, info in cluster_dist.items()
                ])
                
                fig = px.pie(
                    cluster_df,
                    values='Size',
                    names='Cluster',
                    title="Cluster Distribution"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                st.session_state.clustering_results = clustering_results
                
            except Exception as e:
                st.error(f"Error performing clustering: {str(e)}")
    
    # PCA Analysis
    st.subheader("📐 Principal Component Analysis")
    
    n_components = st.slider("Number of components", 2, min(10, len(df.select_dtypes(include=[np.number]).columns)), 2)
    
    if st.button("Perform PCA"):
        with st.spinner("Performing PCA..."):
            try:
                pca_results = ml_engine.perform_pca(df, n_components)
                st.success("PCA completed!")
                
                # Display explained variance
                explained_var = pca_results['explained_variance_ratio']
                cum_var = pca_results['cumulative_variance_ratio']
                
                fig = make_subplots(
                    rows=1, cols=2,
                    subplot_titles=('Explained Variance', 'Cumulative Variance')
                )
                
                fig.add_trace(
                    go.Bar(x=[f'PC{i+1}' for i in range(len(explained_var))], y=explained_var),
                    row=1, col=1
                )
                
                fig.add_trace(
                    go.Bar(x=[f'PC{i+1}' for i in range(len(cum_var))], y=cum_var),
                    row=1, col=2
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                st.session_state.pca_results = pca_results
                
            except Exception as e:
                st.error(f"Error performing PCA: {str(e)}")


def visualizations_page():
    st.header("📊 Advanced Visualizations")
    
    if 'df' not in st.session_state:
        st.warning("Please upload a dataset first.")
        return
    
    df = st.session_state.df
    viz_service = st.session_state.viz_service
    
    st.subheader("🎨 Interactive Visualizations")
    
    # Scatter plot
    st.write("**Scatter Plot**")
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_columns) >= 2:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            x_column = st.selectbox("X-axis", numeric_columns)
        with col2:
            y_column = st.selectbox("Y-axis", numeric_columns)
        with col3:
            color_column = st.selectbox("Color by", ['None'] + df.columns.tolist())
        
        if color_column == 'None':
            color_column = None
        
        fig = px.scatter(
            df, x=x_column, y=y_column, color=color_column,
            title=f"{x_column} vs {y_column}",
            hover_data=df.columns.tolist()
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Time series plot
    st.write("**Time Series Analysis**")
    date_columns = []
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                pd.to_datetime(df[col].head(10))
                date_columns.append(col)
            except:
                pass
    
    if date_columns:
        col1, col2 = st.columns(2)
        
        with col1:
            date_column = st.selectbox("Date column", date_columns)
        with col2:
            value_columns = st.multiselect(
                "Value columns",
                numeric_columns,
                default=numeric_columns[:2] if len(numeric_columns) >= 2 else numeric_columns
            )
        
        if value_columns:
            try:
                ts_results = viz_service.create_time_series_plot(df, date_column, value_columns)
                if 'plot' in ts_results:
                    fig = go.Figure(json.loads(ts_results['plot']))
                    st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Error creating time series plot: {str(e)}")
    
    # Clustering visualization
    if 'clustering_results' in st.session_state:
        st.write("**Clustering Visualization**")
        
        clustering_data = pd.DataFrame(st.session_state.clustering_results['clustered_data'])
        
        if len(numeric_columns) >= 2:
            col1, col2 = st.columns(2)
            
            with col1:
                x_cluster = st.selectbox("X-axis for clustering", numeric_columns)
            with col2:
                y_cluster = st.selectbox("Y-axis for clustering", numeric_columns)
            
            fig = px.scatter(
                clustering_data,
                x=x_cluster, y=y_cluster, color='cluster',
                title=f"Clustering: {x_cluster} vs {y_cluster}",
                hover_data=clustering_data.columns.tolist()
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # PCA visualization
    if 'pca_results' in st.session_state:
        st.write("**PCA Visualization**")
        
        pca_data = pd.DataFrame(st.session_state.pca_results['transformed_data'])
        
        if len(pca_data.columns) >= 2:
            fig = px.scatter(
                pca_data,
                x='PC1', y='PC2',
                title="PCA Visualization (2D)",
                hover_data=pca_data.columns.tolist()
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Export options
    st.subheader("📤 Export Options")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Export as CSV"):
            csv = df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name="processed_data.csv",
                mime="text/csv"
            )
    
    with col2:
        if st.button("Export as Excel"):
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                df.to_excel(writer, sheet_name='Data', index=False)
            st.download_button(
                label="Download Excel",
                data=output.getvalue(),
                file_name="processed_data.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
    
    with col3:
        if st.button("Export as JSON"):
            json_data = df.to_json(orient='records')
            st.download_button(
                label="Download JSON",
                data=json_data,
                file_name="processed_data.json",
                mime="application/json"
            )


if __name__ == "__main__":
    main()

