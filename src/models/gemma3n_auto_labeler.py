"""
Gemma 3n Auto Labeler - Production Ready

A complete, production-ready automatic data labeling system using Gemma 3n:e4b
via Ollama for multimodal text and image annotation tasks.

This is the main implementation that replaces the three separate files:
- auto_labeler_simple.py (mock version)
- auto_labeler.py (broken implementation)  
- real_auto_labeler.py (working but separate)

Features:
- Real Gemma 3n:e4b integration via Ollama
- Multimodal text and image processing
- Object detection with bounding boxes
- Image and text classification
- Sentiment analysis
- Batch processing capabilities
- Error handling and logging
- Production-ready architecture
"""

import json
import re
import base64
import requests
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass, asdict
from enum import Enum
import logging
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LabelingTask(Enum):
    """Types of labeling tasks supported by the system."""
    OBJECT_DETECTION = "object_detection"
    IMAGE_CLASSIFICATION = "image_classification"
    SENTIMENT_ANALYSIS = "sentiment_analysis"
    TEXT_CLASSIFICATION = "text_classification"
    IMAGE_SEGMENTATION = "image_segmentation"

@dataclass
class BoundingBox:
    """Represents a bounding box for object detection."""
    class_name: str
    x: float  # percentage of image width
    y: float  # percentage of image height
    width: float  # percentage of image width
    height: float  # percentage of image height
    confidence: float

@dataclass
class ClassificationResult:
    """Represents a classification result."""
    category: str
    confidence: float

class OllamaGemma3n:
    """
    Integration class for Gemma 3n:e4b model via Ollama API
    """
    
    def __init__(self, model_name: str = "gemma3n:e4b", base_url: str = "http://localhost:11434"):
        """
        Initialize Ollama integration
        
        Args:
            model_name: Name of the model to use (default: gemma3n:e4b)
            base_url: Ollama API base URL (default: localhost:11434)
        """
        self.model_name = model_name
        self.base_url = base_url
        self.api_url = f"{base_url}/api"
        
        # Test connection
        self._test_connection()
    
    def _test_connection(self) -> bool:
        """Test connection to Ollama API"""
        try:
            response = requests.get(f"{self.api_url}/tags", timeout=10)
            if response.status_code == 200:
                logger.info(f"✅ Connected to Ollama API at {self.base_url}")
                return True
            else:
                logger.error(f"❌ Failed to connect to Ollama API: {response.status_code}")
                return False
        except Exception as e:
            logger.error(f"❌ Connection error: {e}")
            return False
    
    def _encode_image(self, image_path: Union[str, Path]) -> str:
        """Encode image to base64 for Ollama API"""
        try:
            with open(image_path, "rb") as image_file:
                encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
                return encoded_string
        except Exception as e:
            logger.error(f"❌ Error encoding image {image_path}: {e}")
            raise
    
    def _create_multimodal_prompt(self, text: str, image_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """Create multimodal prompt for Ollama API"""
        prompt_data = {
            "model": self.model_name,
            "prompt": text,
            "stream": False
        }
        
        if image_path:
            # Add image to the prompt
            image_data = self._encode_image(image_path)
            prompt_data["images"] = [image_data]
        
        return prompt_data
    
    def generate_response(self, text: str, image_path: Optional[Union[str, Path]] = None) -> str:
        """
        Generate response from Gemma 3n model
        
        Args:
            text: Text prompt
            image_path: Optional path to image file
            
        Returns:
            Generated response text
        """
        try:
            prompt_data = self._create_multimodal_prompt(text, image_path)
            
            logger.info(f"🤖 Sending request to {self.model_name}...")
            response = requests.post(
                f"{self.api_url}/generate",
                json=prompt_data,
                timeout=120  # 2 minutes timeout for model inference
            )
            
            if response.status_code == 200:
                result = response.json()
                logger.info("✅ Response received successfully")
                return result.get("response", "")
            else:
                logger.error(f"❌ API Error: {response.status_code} - {response.text}")
                return f"Error: {response.status_code} - {response.text}"
                
        except Exception as e:
            logger.error(f"❌ Error generating response: {e}")
            return f"Error: {str(e)}"
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        try:
            response = requests.get(f"{self.api_url}/tags", timeout=10)
            if response.status_code == 200:
                models = response.json().get("models", [])
                for model in models:
                    if model.get("name") == self.model_name:
                        return {
                            "model_name": model.get("name"),
                            "size": model.get("size"),
                            "modified": model.get("modified"),
                            "api_url": self.api_url,
                            "status": "connected"
                        }
            
            return {
                "model_name": self.model_name,
                "status": "unknown",
                "api_url": self.api_url
            }
        except Exception as e:
            logger.error(f"❌ Error getting model info: {e}")
            return {
                "model_name": self.model_name,
                "status": "error",
                "error": str(e)
            }
    
    def test_model(self) -> bool:
        """Test if the model is working correctly"""
        try:
            test_prompt = "Hello! Can you confirm you're working? Please respond with 'Yes, I am working correctly!'"
            response = self.generate_response(test_prompt)
            
            if "working correctly" in response.lower():
                logger.info("✅ Model test successful!")
                return True
            else:
                logger.warning(f"⚠️ Model test response: {response}")
                return False
                
        except Exception as e:
            logger.error(f"❌ Model test failed: {e}")
            return False

class Gemma3nAutoLabeler:
    """
    Production-ready automatic data labeling system using Gemma 3n:e4b
    
    This is the main class that provides all labeling capabilities:
    - Object detection with bounding boxes
    - Image classification
    - Text sentiment analysis
    - Text classification
    - Batch processing
    - Dataset creation
    """
    
    def __init__(self, model_name: str = "gemma3n:e4b", enable_mock: bool = False):
        """
        Initialize the auto labeler
        
        Args:
            model_name: Name of the Gemma 3n model to use
            enable_mock: If True, use mock responses (for testing without model)
        """
        self.model_name = model_name
        self.enable_mock = enable_mock
        
        if not enable_mock:
            self.gemma_model = OllamaGemma3n(model_name=model_name)
            # Test the model
            if not self.gemma_model.test_model():
                logger.warning("⚠️ Model test failed, but continuing...")
        else:
            self.gemma_model = None
            logger.info("🧪 Mock mode enabled - using simulated responses")
        
        logger.info(f"🚀 Gemma3nAutoLabeler initialized with {model_name}")
    
    def _create_detection_prompt(self, image_path: Union[str, Path]) -> str:
        """Create prompt for object detection"""
        return f"""Analyze this image and identify all objects present. For each object, provide:
1. Object name/class
2. Bounding box coordinates (x, y, width, height) as percentages of image dimensions
3. Confidence level (0-1)

Please respond in this exact JSON format:
{{
    "objects": [
        {{
            "class": "object_name",
            "bbox": [x_percent, y_percent, width_percent, height_percent],
            "confidence": 0.95
        }}
    ]
}}

Focus on the most prominent and clearly visible objects in the image."""

    def _create_classification_prompt(self, image_path: Union[str, Path], categories: List[str]) -> str:
        """Create prompt for image classification"""
        categories_str = ", ".join(categories)
        return f"""Analyze this image and classify it into one or more of these categories: {categories_str}

For each applicable category, provide a confidence score (0-1).

Please respond in this exact JSON format:
{{
    "classifications": [
        {{
            "category": "category_name",
            "confidence": 0.95
        }}
    ]
}}

Only include categories that are clearly present in the image."""

    def _create_sentiment_prompt(self, text: str) -> str:
        """Create prompt for sentiment analysis"""
        return f"""Analyze the sentiment of this text: "{text}"

Please respond in this exact JSON format:
{{
    "sentiment": "positive|negative|neutral",
    "confidence": 0.95,
    "emotion": "joy|sadness|anger|fear|surprise|disgust|neutral",
    "intensity": "low|medium|high"
}}"""

    def _create_text_classification_prompt(self, text: str, categories: List[str]) -> str:
        """Create prompt for text classification"""
        categories_str = ", ".join(categories)
        return f"""Classify this text into one or more of these categories: {categories_str}

Text: "{text}"

Please respond in this exact JSON format:
{{
    "classifications": [
        {{
            "category": "category_name",
            "confidence": 0.95
        }}
    ]
}}

Only include categories that are clearly relevant to the text content."""

    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """Parse JSON response from model"""
        try:
            # Try to extract JSON from response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                return json.loads(json_str)
            else:
                logger.warning(f"⚠️ No JSON found in response: {response}")
                return {}
        except json.JSONDecodeError as e:
            logger.error(f"❌ JSON parsing error: {e}")
            logger.error(f"Response: {response}")
            return {}

    def _mock_sentiment_analysis(self, text: str) -> Dict[str, Any]:
        """Mock sentiment analysis for testing"""
        positive_words = ["love", "great", "amazing", "excellent", "wonderful", "fantastic"]
        negative_words = ["hate", "terrible", "awful", "disappointing", "bad", "worst"]
        
        text_lower = text.lower()
        positive_count = sum(1 for word in positive_words if word in text_lower)
        negative_count = sum(1 for word in negative_words if word in text_lower)
        
        if positive_count > negative_count:
            sentiment = "positive"
            confidence = 0.85
            emotion = "joy"
        elif negative_count > positive_count:
            sentiment = "negative"
            confidence = 0.80
            emotion = "sadness"
        else:
            sentiment = "neutral"
            confidence = 0.70
            emotion = "neutral"
        
        return {
            "sentiment": sentiment,
            "confidence": confidence,
            "emotion": emotion,
            "intensity": "medium"
        }

    def label_image_for_detection(self, image_path: Union[str, Path]) -> List[BoundingBox]:
        """
        Label image for object detection using Gemma 3n model
        
        Args:
            image_path: Path to the image file
            
        Returns:
            List of bounding boxes with detected objects
        """
        try:
            logger.info(f"🔍 Detecting objects in {image_path}")
            
            if self.enable_mock:
                # Return mock bounding boxes
                return [
                    BoundingBox(class_name="person", x=20, y=30, width=15, height=40, confidence=0.85),
                    BoundingBox(class_name="car", x=60, y=50, width=25, height=20, confidence=0.92)
                ]
            
            prompt = self._create_detection_prompt(image_path)
            response = self.gemma_model.generate_response(prompt, image_path)
            
            parsed = self._parse_json_response(response)
            objects = parsed.get("objects", [])
            
            bounding_boxes = []
            for obj in objects:
                bbox_data = obj.get("bbox", [0, 0, 0, 0])
                bbox = BoundingBox(
                    class_name=obj.get("class", "unknown"),
                    x=bbox_data[0] if len(bbox_data) > 0 else 0,
                    y=bbox_data[1] if len(bbox_data) > 1 else 0,
                    width=bbox_data[2] if len(bbox_data) > 2 else 0,
                    height=bbox_data[3] if len(bbox_data) > 3 else 0,
                    confidence=obj.get("confidence", 0.0)
                )
                bounding_boxes.append(bbox)
            
            logger.info(f"✅ Detected {len(bounding_boxes)} objects")
            return bounding_boxes
            
        except Exception as e:
            logger.error(f"❌ Error in object detection: {e}")
            return []

    def label_image_for_classification(self, image_path: Union[str, Path], categories: List[str]) -> List[ClassificationResult]:
        """
        Label image for classification using Gemma 3n model
        
        Args:
            image_path: Path to the image file
            categories: List of possible categories
            
        Returns:
            List of classification results
        """
        try:
            logger.info(f"🏷️ Classifying image {image_path} into categories: {categories}")
            
            if self.enable_mock:
                # Return mock classifications
                return [
                    ClassificationResult(category=categories[0] if categories else "unknown", confidence=0.88),
                    ClassificationResult(category=categories[1] if len(categories) > 1 else "unknown", confidence=0.75)
                ]
            
            prompt = self._create_classification_prompt(image_path, categories)
            response = self.gemma_model.generate_response(prompt, image_path)
            
            parsed = self._parse_json_response(response)
            classifications = parsed.get("classifications", [])
            
            results = []
            for cls in classifications:
                result = ClassificationResult(
                    category=cls.get("category", "unknown"),
                    confidence=cls.get("confidence", 0.0)
                )
                results.append(result)
            
            logger.info(f"✅ Classified into {len(results)} categories")
            return results
            
        except Exception as e:
            logger.error(f"❌ Error in image classification: {e}")
            return []

    def label_text_for_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Label text for sentiment analysis using Gemma 3n model
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentiment analysis results
        """
        try:
            logger.info(f"😊 Analyzing sentiment of text: {text[:50]}...")
            
            if self.enable_mock:
                return self._mock_sentiment_analysis(text)
            
            prompt = self._create_sentiment_prompt(text)
            response = self.gemma_model.generate_response(prompt)
            
            parsed = self._parse_json_response(response)
            
            result = {
                "sentiment": parsed.get("sentiment", "neutral"),
                "confidence": parsed.get("confidence", 0.0),
                "emotion": parsed.get("emotion", "neutral"),
                "intensity": parsed.get("intensity", "medium")
            }
            
            logger.info(f"✅ Sentiment: {result['sentiment']} ({result['confidence']:.2f})")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error in sentiment analysis: {e}")
            return {
                "sentiment": "neutral",
                "confidence": 0.0,
                "emotion": "neutral",
                "intensity": "medium"
            }

    def label_text_for_classification(self, text: str, categories: List[str]) -> List[ClassificationResult]:
        """
        Label text for classification using Gemma 3n model
        
        Args:
            text: Text to classify
            categories: List of possible categories
            
        Returns:
            List of classification results
        """
        try:
            logger.info(f"📝 Classifying text into categories: {categories}")
            
            if self.enable_mock:
                # Return mock classifications
                return [
                    ClassificationResult(category=categories[0] if categories else "unknown", confidence=0.82),
                    ClassificationResult(category=categories[1] if len(categories) > 1 else "unknown", confidence=0.68)
                ]
            
            prompt = self._create_text_classification_prompt(text, categories)
            response = self.gemma_model.generate_response(prompt)
            
            parsed = self._parse_json_response(response)
            classifications = parsed.get("classifications", [])
            
            results = []
            for cls in classifications:
                result = ClassificationResult(
                    category=cls.get("category", "unknown"),
                    confidence=cls.get("confidence", 0.0)
                )
                results.append(result)
            
            logger.info(f"✅ Classified into {len(results)} categories")
            return results
            
        except Exception as e:
            logger.error(f"❌ Error in text classification: {e}")
            return []

    def create_labeled_dataset(self, 
                             task: LabelingTask,
                             data_paths: List[Union[str, Path]],
                             categories: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Create a labeled dataset using Gemma 3n model
        
        Args:
            task: Type of labeling task
            data_paths: List of file paths (images or text files)
            categories: Optional list of categories for classification tasks
            
        Returns:
            Dictionary containing the labeled dataset
        """
        try:
            logger.info(f"📊 Creating labeled dataset for {task.value} task")
            
            dataset = {
                "task": task.value,
                "model": self.model_name,
                "total_samples": len(data_paths),
                "results": []
            }
            
            for i, data_path in enumerate(data_paths):
                logger.info(f"Processing {i+1}/{len(data_paths)}: {data_path}")
                
                if task == LabelingTask.OBJECT_DETECTION:
                    results = self.label_image_for_detection(data_path)
                    dataset["results"].append({
                        "file_path": str(data_path),
                        "bounding_boxes": [asdict(bbox) for bbox in results]
                    })
                    
                elif task == LabelingTask.IMAGE_CLASSIFICATION:
                    if not categories:
                        categories = ["animal", "vehicle", "person", "object", "scene"]
                    results = self.label_image_for_classification(data_path, categories)
                    dataset["results"].append({
                        "file_path": str(data_path),
                        "classifications": [asdict(result) for result in results]
                    })
                    
                elif task == LabelingTask.SENTIMENT_ANALYSIS:
                    # Read text from file
                    with open(data_path, 'r', encoding='utf-8') as f:
                        text = f.read().strip()
                    results = self.label_text_for_sentiment(text)
                    dataset["results"].append({
                        "file_path": str(data_path),
                        "text": text,
                        "sentiment": results
                    })
                    
                elif task == LabelingTask.TEXT_CLASSIFICATION:
                    if not categories:
                        categories = ["positive", "negative", "neutral"]
                    # Read text from file
                    with open(data_path, 'r', encoding='utf-8') as f:
                        text = f.read().strip()
                    results = self.label_text_for_classification(text, categories)
                    dataset["results"].append({
                        "file_path": str(data_path),
                        "text": text,
                        "classifications": [asdict(result) for result in results]
                    })
            
            logger.info(f"✅ Dataset created with {len(dataset['results'])} samples")
            return dataset
            
        except Exception as e:
            logger.error(f"❌ Error creating dataset: {e}")
            return {
                "task": task.value,
                "error": str(e),
                "results": []
            }

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the model"""
        if self.enable_mock:
            return {
                "model_name": f"{self.model_name} (mock)",
                "status": "mock",
                "device": "cpu",
                "api_url": "mock://localhost:11434"
            }
        return self.gemma_model.get_model_info()

    def save_dataset(self, dataset: Dict[str, Any], output_path: Union[str, Path]) -> bool:
        """
        Save the labeled dataset to a JSON file
        
        Args:
            dataset: The dataset dictionary to save
            output_path: Path where to save the JSON file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(dataset, f, indent=2, ensure_ascii=False)
            logger.info(f"✅ Dataset saved to {output_path}")
            return True
        except Exception as e:
            logger.error(f"❌ Error saving dataset: {e}")
            return False 