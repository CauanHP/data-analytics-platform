"""
Advanced Data Analytics Platform
Features: Data Processing, Machine Learning, Visualization, Real-time Analytics
"""

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from contextlib import asynccontextmanager
import pandas as pd
import numpy as np
from typing import List, Dict, Any
import io
import json

from app.core.config import settings
from app.core.database import get_db
from app.services.data_processor import DataProcessor
from app.services.ml_engine import MLEngine
from app.services.visualization import VisualizationService
from app.api.v1.api import api_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    app.state.data_processor = DataProcessor()
    app.state.ml_engine = MLEngine()
    app.state.viz_service = VisualizationService()
    yield
    # Shutdown
    pass


app = FastAPI(
    title="Advanced Data Analytics Platform",
    description="A comprehensive platform for data analysis, machine learning, and visualization",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_HOSTS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API router
app.include_router(api_router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "message": "Advanced Data Analytics Platform",
        "version": "1.0.0",
        "features": [
            "Data Processing",
            "Machine Learning",
            "Real-time Analytics",
            "Interactive Visualizations"
        ]
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy", "services": ["data_processor", "ml_engine", "viz_service"]}


@app.post("/upload")
async def upload_data(file: UploadFile = File(...)):
    """Upload and process data files"""
    if not file.filename.endswith(('.csv', '.xlsx', '.json')):
        raise HTTPException(status_code=400, detail="Unsupported file format")
    
    content = await file.read()
    
    try:
        if file.filename.endswith('.csv'):
            df = pd.read_csv(io.StringIO(content.decode('utf-8')))
        elif file.filename.endswith('.xlsx'):
            df = pd.read_excel(io.BytesIO(content))
        elif file.filename.endswith('.json'):
            df = pd.read_json(io.StringIO(content.decode('utf-8')))
        
        # Basic data info
        data_info = {
            "filename": file.filename,
            "shape": df.shape,
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "sample_data": df.head().to_dict('records')
        }
        
        return data_info
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing file: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )

