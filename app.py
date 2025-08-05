"""
Gemma 3n Auto Labeler - Production API

FastAPI backend for the comprehensive auto-labeling system with advanced features:
- Text and image processing
- Web scraping for data collection
- Advanced annotation capabilities
- Data cleaning and preprocessing
- Multimodal analysis
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Union
import uvicorn
import asyncio
import logging
import os
from pathlib import Path
import json
import tempfile
import shutil

# Import our custom modules
from src.models.gemma3n_auto_labeler import Gemma3nAutoLabeler, LabelingTask
from src.processors.data_processor import DataProcessor
from src.processors.web_scraper import WebScraper
from src.processors.annotation_processor import AnnotationProcessor
from src.utils.file_handler import FileHandler
from src.utils.config import Config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Gemma 3n Auto Labeler API",
    description="Advanced multimodal data labeling system powered by Gemma 3n",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Global instances
config = Config()
file_handler = FileHandler()
data_processor = DataProcessor()
web_scraper = WebScraper()
annotation_processor = AnnotationProcessor()

# Initialize the auto labeler
try:
    auto_labeler = Gemma3nAutoLabeler(enable_mock=config.get("enable_mock", False))
    logger.info("✅ Auto labeler initialized successfully")
except Exception as e:
    logger.error(f"❌ Failed to initialize auto labeler: {e}")
    auto_labeler = None

# Pydantic models for API requests/responses
class TextAnalysisRequest(BaseModel):
    text: str = Field(..., description="Text to analyze")
    analysis_type: str = Field("sentiment", description="Type of analysis: sentiment, classification, topic")
    categories: Optional[List[str]] = Field(None, description="Categories for classification")
    include_emotion: bool = Field(True, description="Include emotion analysis")

class ImageAnalysisRequest(BaseModel):
    analysis_type: str = Field("detection", description="Type of analysis: detection, classification, segmentation")
    categories: Optional[List[str]] = Field(None, description="Categories for classification")
    confidence_threshold: float = Field(0.5, description="Confidence threshold")
    annotation_type: str = Field("bbox", description="Annotation type: bbox, segmentation, keypoints, polygon")

class WebScrapingRequest(BaseModel):
    query: str = Field(..., description="Search query")
    data_type: str = Field("text", description="Type of data to scrape: text, image, both")
    source: str = Field("google", description="Source: google, bing, unsplash, etc.")
    max_results: int = Field(10, description="Maximum number of results")

class BatchProcessingRequest(BaseModel):
    task_type: str = Field(..., description="Type of labeling task")
    data_path: str = Field(..., description="Path to data directory")
    output_path: str = Field(..., description="Output directory path")
    preprocessing: bool = Field(True, description="Apply data preprocessing")
    annotation_type: str = Field("bbox", description="Annotation type for images")

class ProcessingResponse(BaseModel):
    success: bool
    message: str
    data: Optional[Dict[str, Any]] = None
    processing_time: float = 0.0

# API Routes

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Gemma 3n Auto Labeler API",
        "version": "2.0.0",
        "status": "running",
        "docs": "/docs",
        "features": [
            "Text Analysis (Sentiment, Classification, Topic)",
            "Image Analysis (Detection, Classification, Segmentation)",
            "Web Scraping for Data Collection",
            "Data Preprocessing and Cleaning",
            "Advanced Annotation (BBox, Segmentation, Keypoints, Polygon)",
            "Multimodal Analysis",
            "Batch Processing"
        ]
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "auto_labeler": auto_labeler is not None,
        "model_info": auto_labeler.get_model_info() if auto_labeler else None
    }

@app.post("/api/analyze/text", response_model=ProcessingResponse)
async def analyze_text(request: TextAnalysisRequest):
    """Analyze text for sentiment, classification, or topic analysis."""
    try:
        start_time = asyncio.get_event_loop().time()
        
        # Preprocess text
        cleaned_text = data_processor.clean_text(request.text)
        
        # Perform analysis based on type
        if request.analysis_type == "sentiment":
            result = auto_labeler.label_text_for_sentiment(cleaned_text)
        elif request.analysis_type == "classification":
            if not request.categories:
                raise HTTPException(status_code=400, detail="Categories required for classification")
            result = auto_labeler.label_text_for_classification(cleaned_text, request.categories)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported analysis type: {request.analysis_type}")
        
        processing_time = asyncio.get_event_loop().time() - start_time
        
        return ProcessingResponse(
            success=True,
            message="Text analysis completed successfully",
            data=result,
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Text analysis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/analyze/image", response_model=ProcessingResponse)
async def analyze_image(
    file: UploadFile = File(...),
    analysis_type: str = "detection",
    categories: Optional[str] = None,
    confidence_threshold: float = 0.5,
    annotation_type: str = "bbox"
):
    """Analyze uploaded image for detection, classification, or segmentation."""
    try:
        start_time = asyncio.get_event_loop().time()
        
        # Save uploaded file temporarily
        temp_path = file_handler.save_uploaded_file(file)
        
        # Parse categories if provided
        category_list = categories.split(",") if categories else None
        
        # Perform analysis based on type
        if analysis_type == "detection":
            result = auto_labeler.label_image_for_detection(temp_path)
        elif analysis_type == "classification":
            if not category_list:
                raise HTTPException(status_code=400, detail="Categories required for classification")
            result = auto_labeler.label_image_for_classification(temp_path, category_list)
        elif analysis_type == "segmentation":
            result = annotation_processor.perform_segmentation(temp_path, auto_labeler)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported analysis type: {analysis_type}")
        
        # Apply advanced annotation if requested
        if annotation_type in ["segmentation", "keypoints", "polygon"]:
            result = annotation_processor.apply_advanced_annotation(
                temp_path, result, annotation_type
            )
        
        processing_time = asyncio.get_event_loop().time() - start_time
        
        # Clean up temporary file
        os.unlink(temp_path)
        
        return ProcessingResponse(
            success=True,
            message="Image analysis completed successfully",
            data={"boxes": result} if analysis_type == "detection" else {"result": result},
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Image analysis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/scrape-data", response_model=ProcessingResponse)
async def scrape_data(request: WebScrapingRequest, background_tasks: BackgroundTasks):
    """Scrape data from the web based on user query."""
    try:
        start_time = asyncio.get_event_loop().time()
        
        # Start scraping in background
        scraping_task = asyncio.create_task(
            web_scraper.scrape_data(
                query=request.query,
                data_type=request.data_type,
                source=request.source,
                max_results=request.max_results
            )
        )
        
        # Add to background tasks for cleanup
        background_tasks.add_task(web_scraper.cleanup_temp_files)
        
        result = await scraping_task
        processing_time = asyncio.get_event_loop().time() - start_time
        
        return ProcessingResponse(
            success=True,
            message="Data scraping completed successfully",
            data=result,
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Data scraping error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/process-batch", response_model=ProcessingResponse)
async def process_batch(request: BatchProcessingRequest, background_tasks: BackgroundTasks):
    """Process batch of files for labeling."""
    try:
        start_time = asyncio.get_event_loop().time()
        
        # Validate data path
        if not os.path.exists(request.data_path):
            raise HTTPException(status_code=400, detail="Data path does not exist")
        
        # Start batch processing in background
        processing_task = asyncio.create_task(
            process_batch_files(request)
        )
        
        result = await processing_task
        processing_time = asyncio.get_event_loop().time() - start_time
        
        return ProcessingResponse(
            success=True,
            message="Batch processing completed successfully",
            data=result,
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Batch processing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/preprocess-data")
async def preprocess_data(
    files: List[UploadFile] = File(...),
    preprocessing_type: str = "text",
    options: Optional[str] = None
):
    """Preprocess uploaded data files."""
    try:
        # Parse preprocessing options
        preprocess_options = json.loads(options) if options else {}
        
        results = []
        for file in files:
            temp_path = file_handler.save_uploaded_file(file)
            
            if preprocessing_type == "text":
                processed_data = data_processor.preprocess_text_file(temp_path, preprocess_options)
            elif preprocessing_type == "image":
                processed_data = data_processor.preprocess_image_file(temp_path, preprocess_options)
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported preprocessing type: {preprocessing_type}")
            
            results.append({
                "filename": file.filename,
                "processed_data": processed_data
            })
            
            # Clean up
            os.unlink(temp_path)
        
        return {
            "success": True,
            "message": f"Preprocessed {len(results)} files",
            "results": results
        }
        
    except Exception as e:
        logger.error(f"Data preprocessing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/model-info")
async def get_model_info():
    """Get information about the loaded model."""
    if not auto_labeler:
        raise HTTPException(status_code=503, detail="Auto labeler not available")
    
    return auto_labeler.get_model_info()

# Helper functions

async def process_batch_files(request: BatchProcessingRequest):
    """Process batch files asynchronously."""
    try:
        # Determine task type
        if request.task_type == "sentiment":
            task = LabelingTask.SENTIMENT_ANALYSIS
        elif request.task_type == "classification":
            task = LabelingTask.TEXT_CLASSIFICATION
        elif request.task_type == "detection":
            task = LabelingTask.OBJECT_DETECTION
        else:
            raise ValueError(f"Unsupported task type: {request.task_type}")
        
        # Get file paths
        file_paths = file_handler.get_files_from_directory(request.data_path)
        
        # Preprocess if requested
        if request.preprocessing:
            file_paths = await data_processor.preprocess_batch(file_paths, task)
        
        # Create labeled dataset
        dataset = auto_labeler.create_labeled_dataset(
            task=task,
            data_paths=file_paths
        )
        
        # Save results
        output_file = os.path.join(request.output_path, f"batch_results_{request.task_type}.json")
        file_handler.save_json(dataset, output_file)
        
        return {
            "total_files": len(file_paths),
            "processed_files": len(dataset.get("results", [])),
            "output_file": output_file,
            "dataset": dataset
        }
        
    except Exception as e:
        logger.error(f"Batch processing error: {e}")
        raise

# Error handlers

@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"message": "Endpoint not found", "detail": str(exc)}
    )

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"message": "Internal server error", "detail": str(exc)}
    )

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    ) 