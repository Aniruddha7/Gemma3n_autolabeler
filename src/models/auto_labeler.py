"""
Automatic Data Labeling System using Gemma 3n Multimodal VLM

This module provides an agentic system for automatically labeling text and image data
for machine learning tasks like object detection, segmentation, classification, and sentiment analysis.
"""

import torch
import logging
import json
from typing import Union, List, Dict, Any, Optional, Tuple
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import cv2
from dataclasses import dataclass
from enum import Enum

from .gemma3n_multimodal import Gemma3nMultimodal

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
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    label: str
    confidence: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "x_min": self.x_min,
            "y_min": self.y_min,
            "x_max": self.x_max,
            "y_max": self.y_max,
            "label": self.label,
            "confidence": self.confidence
        }


@dataclass
class SegmentationMask:
    """Represents a segmentation mask."""
    mask: np.ndarray
    label: str
    confidence: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "mask_shape": self.mask.shape,
            "label": self.label,
            "confidence": self.confidence
        }


@dataclass
class ClassificationResult:
    """Represents a classification result."""
    label: str
    confidence: float
    alternatives: List[Tuple[str, float]]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "alternatives": self.alternatives
        }


class AutoLabeler:
    """
    Automatic data labeling system using Gemma 3n multimodal capabilities.
    
    This class provides methods for automatically labeling various types of data
    for machine learning tasks, leveraging the multimodal understanding of Gemma 3n.
    """
    
    def __init__(self, model_name: str = "google/gemma-3n-2b", device: str = "auto"):
        """
        Initialize the automatic labeling system.
        
        Args:
            model_name: Name of the Gemma 3n model variant
            device: Device to run the model on
        """
        self.gemma_model = Gemma3nMultimodal(model_name, device)
        self.labeling_prompts = self._setup_labeling_prompts()
        
        logger.info("AutoLabeler initialized successfully")
    
    def _setup_labeling_prompts(self) -> Dict[LabelingTask, Dict[str, str]]:
        """Setup specialized prompts for different labeling tasks."""
        return {
            LabelingTask.OBJECT_DETECTION: {
                "detection": """Analyze this image and identify all objects present. For each object, provide:
1. Object name/class
2. Approximate location (top-left and bottom-right coordinates as percentages of image size)
3. Confidence level (0-1)

Format your response as JSON:
{
    "objects": [
        {
            "label": "object_name",
            "x_min": 0.1,
            "y_min": 0.2,
            "x_max": 0.8,
            "y_max": 0.9,
            "confidence": 0.95
        }
    ]
}""",
                "refinement": "Review the detected objects in this image and refine the bounding boxes. Consider overlapping objects and ensure accurate labeling."
            },
            
            LabelingTask.IMAGE_CLASSIFICATION: {
                "classification": """Classify this image into one of the following categories: {categories}

Provide your response as JSON:
{
    "primary_label": "category_name",
    "confidence": 0.95,
    "alternatives": [
        {"label": "alt_category", "confidence": 0.05}
    ]
}""",
                "multi_label": """Identify all relevant categories that apply to this image from: {categories}

Provide your response as JSON:
{
    "labels": [
        {"label": "category_name", "confidence": 0.95}
    ]
}"""
            },
            
            LabelingTask.SENTIMENT_ANALYSIS: {
                "sentiment": """Analyze the sentiment of this text and classify it as:
- Positive
- Negative
- Neutral

Provide your response as JSON:
{
    "sentiment": "positive/negative/neutral",
    "confidence": 0.95,
    "intensity": "mild/moderate/strong"
}""",
                "emotion": """Analyze the emotional content of this text and identify the primary emotion:
- Joy, Sadness, Anger, Fear, Surprise, Disgust, Trust, Anticipation

Provide your response as JSON:
{
    "primary_emotion": "emotion_name",
    "confidence": 0.95,
    "secondary_emotions": ["emotion1", "emotion2"]
}"""
            },
            
            LabelingTask.TEXT_CLASSIFICATION: {
                "topic": """Classify this text into one of the following topics: {categories}

Provide your response as JSON:
{
    "topic": "topic_name",
    "confidence": 0.95,
    "keywords": ["keyword1", "keyword2"]
}""",
                "intent": """Classify the intent of this text:
- Question, Statement, Command, Request, Complaint, Praise

Provide your response as JSON:
{
    "intent": "intent_type",
    "confidence": 0.95
}"""
            },
            
            LabelingTask.IMAGE_SEGMENTATION: {
                "segmentation": """Analyze this image and identify regions for segmentation. For each region, provide:
1. Object/region name
2. Approximate boundary description
3. Confidence level

Format your response as JSON:
{
    "segments": [
        {
            "label": "object_name",
            "boundary_description": "description of region boundaries",
            "confidence": 0.95
        }
    ]
}"""
            }
        }
    
    def label_image_for_detection(self, image_path: Union[str, Path], 
                                 confidence_threshold: float = 0.5) -> List[BoundingBox]:
        """
        Automatically label an image for object detection.
        
        Args:
            image_path: Path to the image file
            confidence_threshold: Minimum confidence for detections
            
        Returns:
            List of detected objects with bounding boxes
        """
        try:
            prompt = self.labeling_prompts[LabelingTask.OBJECT_DETECTION]["detection"]
            
            # Get model response
            response = self.gemma_model.generate_response(prompt, image_input=image_path)
            
            # Parse JSON response
            try:
                result = json.loads(response)
                bounding_boxes = []
                
                for obj in result.get("objects", []):
                    if obj.get("confidence", 0) >= confidence_threshold:
                        bbox = BoundingBox(
                            x_min=obj["x_min"],
                            y_min=obj["y_min"],
                            x_max=obj["x_max"],
                            y_max=obj["y_max"],
                            label=obj["label"],
                            confidence=obj["confidence"]
                        )
                        bounding_boxes.append(bbox)
                
                logger.info(f"Detected {len(bounding_boxes)} objects in image")
                return bounding_boxes
                
            except json.JSONDecodeError:
                logger.warning("Failed to parse JSON response, attempting to extract bounding boxes")
                return self._extract_bboxes_from_text(response, confidence_threshold)
                
        except Exception as e:
            logger.error(f"Error in object detection labeling: {e}")
            return []
    
    def label_image_for_classification(self, image_path: Union[str, Path], 
                                     categories: List[str],
                                     multi_label: bool = False) -> Union[ClassificationResult, List[ClassificationResult]]:
        """
        Automatically label an image for classification.
        
        Args:
            image_path: Path to the image file
            categories: List of possible categories
            multi_label: Whether to allow multiple labels per image
            
        Returns:
            Classification result(s)
        """
        try:
            categories_str = ", ".join(categories)
            
            if multi_label:
                prompt = self.labeling_prompts[LabelingTask.IMAGE_CLASSIFICATION]["multi_label"].format(
                    categories=categories_str
                )
            else:
                prompt = self.labeling_prompts[LabelingTask.IMAGE_CLASSIFICATION]["classification"].format(
                    categories=categories_str
                )
            
            # Get model response
            response = self.gemma_model.generate_response(prompt, image_input=image_path)
            
            # Parse JSON response
            try:
                result = json.loads(response)
                
                if multi_label:
                    classifications = []
                    for label_info in result.get("labels", []):
                        classification = ClassificationResult(
                            label=label_info["label"],
                            confidence=label_info["confidence"],
                            alternatives=[]
                        )
                        classifications.append(classification)
                    return classifications
                else:
                    alternatives = [(alt["label"], alt["confidence"]) 
                                  for alt in result.get("alternatives", [])]
                    
                    return ClassificationResult(
                        label=result["primary_label"],
                        confidence=result["confidence"],
                        alternatives=alternatives
                    )
                    
            except json.JSONDecodeError:
                logger.warning("Failed to parse JSON response")
                return self._extract_classification_from_text(response, categories)
                
        except Exception as e:
            logger.error(f"Error in image classification labeling: {e}")
            return ClassificationResult("unknown", 0.0, [])
    
    def label_text_for_sentiment(self, text: str, 
                               include_emotion: bool = False) -> Dict[str, Any]:
        """
        Automatically label text for sentiment analysis.
        
        Args:
            text: Text to analyze
            include_emotion: Whether to also analyze emotions
            
        Returns:
            Sentiment analysis results
        """
        try:
            # Basic sentiment analysis
            sentiment_prompt = self.labeling_prompts[LabelingTask.SENTIMENT_ANALYSIS]["sentiment"]
            sentiment_response = self.gemma_model.generate_response(sentiment_prompt, text_prompt=text)
            
            result = {"text": text}
            
            try:
                sentiment_result = json.loads(sentiment_response)
                result.update(sentiment_result)
            except json.JSONDecodeError:
                result["sentiment"] = "neutral"
                result["confidence"] = 0.5
            
            # Emotion analysis if requested
            if include_emotion:
                emotion_prompt = self.labeling_prompts[LabelingTask.SENTIMENT_ANALYSIS]["emotion"]
                emotion_response = self.gemma_model.generate_response(emotion_prompt, text_prompt=text)
                
                try:
                    emotion_result = json.loads(emotion_response)
                    result.update(emotion_result)
                except json.JSONDecodeError:
                    result["primary_emotion"] = "neutral"
            
            return result
            
        except Exception as e:
            logger.error(f"Error in sentiment analysis labeling: {e}")
            return {"text": text, "sentiment": "neutral", "confidence": 0.0}
    
    def label_text_for_classification(self, text: str, 
                                    categories: List[str],
                                    task_type: str = "topic") -> ClassificationResult:
        """
        Automatically label text for classification.
        
        Args:
            text: Text to classify
            categories: List of possible categories
            task_type: Type of classification ('topic' or 'intent')
            
        Returns:
            Classification result
        """
        try:
            categories_str = ", ".join(categories)
            
            if task_type == "intent":
                prompt = self.labeling_prompts[LabelingTask.TEXT_CLASSIFICATION]["intent"]
            else:
                prompt = self.labeling_prompts[LabelingTask.TEXT_CLASSIFICATION]["topic"].format(
                    categories=categories_str
                )
            
            # Get model response
            response = self.gemma_model.generate_response(prompt, text_prompt=text)
            
            # Parse JSON response
            try:
                result = json.loads(response)
                
                alternatives = []
                if "keywords" in result:
                    # Convert keywords to alternative classifications
                    for keyword in result["keywords"][:3]:  # Top 3 keywords
                        alternatives.append((keyword, 0.3))
                
                return ClassificationResult(
                    label=result.get("topic", result.get("intent", "unknown")),
                    confidence=result.get("confidence", 0.5),
                    alternatives=alternatives
                )
                
            except json.JSONDecodeError:
                logger.warning("Failed to parse JSON response")
                return self._extract_classification_from_text(response, categories)
                
        except Exception as e:
            logger.error(f"Error in text classification labeling: {e}")
            return ClassificationResult("unknown", 0.0, [])
    
    def create_labeled_dataset(self, data_path: Union[str, Path], 
                             task: LabelingTask,
                             output_path: Union[str, Path],
                             **kwargs) -> Dict[str, Any]:
        """
        Create a labeled dataset from a directory of data files.
        
        Args:
            data_path: Path to directory containing data files
            task: Type of labeling task
            output_path: Path to save labeled dataset
            **kwargs: Additional arguments for specific tasks
            
        Returns:
            Summary of labeling results
        """
        data_path = Path(data_path)
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        results = {
            "task": task.value,
            "total_files": 0,
            "labeled_files": 0,
            "errors": 0,
            "results": []
        }
        
        # Process files based on task type
        if task in [LabelingTask.OBJECT_DETECTION, LabelingTask.IMAGE_CLASSIFICATION, LabelingTask.IMAGE_SEGMENTATION]:
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
            files = [f for f in data_path.iterdir() if f.suffix.lower() in image_extensions]
        else:
            text_extensions = {'.txt', '.json', '.csv'}
            files = [f for f in data_path.iterdir() if f.suffix.lower() in text_extensions]
        
        results["total_files"] = len(files)
        
        for file_path in files:
            try:
                if task == LabelingTask.OBJECT_DETECTION:
                    bboxes = self.label_image_for_detection(file_path, **kwargs)
                    result = {
                        "file": str(file_path),
                        "bounding_boxes": [bbox.to_dict() for bbox in bboxes]
                    }
                    
                elif task == LabelingTask.IMAGE_CLASSIFICATION:
                    categories = kwargs.get("categories", ["unknown"])
                    multi_label = kwargs.get("multi_label", False)
                    classification = self.label_image_for_classification(
                        file_path, categories, multi_label
                    )
                    result = {
                        "file": str(file_path),
                        "classification": classification.to_dict() if not multi_label else [c.to_dict() for c in classification]
                    }
                    
                elif task == LabelingTask.SENTIMENT_ANALYSIS:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read().strip()
                    sentiment = self.label_text_for_sentiment(text, **kwargs)
                    result = {
                        "file": str(file_path),
                        "sentiment": sentiment
                    }
                    
                elif task == LabelingTask.TEXT_CLASSIFICATION:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read().strip()
                    categories = kwargs.get("categories", ["unknown"])
                    task_type = kwargs.get("task_type", "topic")
                    classification = self.label_text_for_classification(text, categories, task_type)
                    result = {
                        "file": str(file_path),
                        "classification": classification.to_dict()
                    }
                
                results["results"].append(result)
                results["labeled_files"] += 1
                
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
                results["errors"] += 1
        
        # Save results
        with open(output_path / "labeled_dataset.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Labeled {results['labeled_files']} out of {results['total_files']} files")
        return results
    
    def _extract_bboxes_from_text(self, text: str, confidence_threshold: float) -> List[BoundingBox]:
        """Extract bounding boxes from text response when JSON parsing fails."""
        # This is a fallback method - in practice, you'd want more sophisticated parsing
        bboxes = []
        # Simple pattern matching for coordinates
        import re
        patterns = [
            r'(\w+).*?(\d+\.?\d*).*?(\d+\.?\d*).*?(\d+\.?\d*).*?(\d+\.?\d*)',
            r'(\w+).*?x_min.*?(\d+\.?\d*).*?y_min.*?(\d+\.?\d*).*?x_max.*?(\d+\.?\d*).*?y_max.*?(\d+\.?\d*)'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                try:
                    label = match[0]
                    coords = [float(x) for x in match[1:]]
                    if len(coords) == 4:
                        bbox = BoundingBox(
                            x_min=coords[0], y_min=coords[1],
                            x_max=coords[2], y_max=coords[3],
                            label=label, confidence=0.7
                        )
                        bboxes.append(bbox)
                except (ValueError, IndexError):
                    continue
        
        return bboxes
    
    def _extract_classification_from_text(self, text: str, categories: List[str]) -> ClassificationResult:
        """Extract classification from text response when JSON parsing fails."""
        # Simple keyword matching as fallback
        text_lower = text.lower()
        best_match = "unknown"
        best_confidence = 0.0
        
        for category in categories:
            if category.lower() in text_lower:
                best_match = category
                best_confidence = 0.8
                break
        
        return ClassificationResult(best_match, best_confidence, [])
    
    def visualize_detections(self, image_path: Union[str, Path], 
                           bounding_boxes: List[BoundingBox],
                           output_path: Optional[Union[str, Path]] = None) -> Image.Image:
        """
        Visualize object detections on an image.
        
        Args:
            image_path: Path to the image
            bounding_boxes: List of detected bounding boxes
            output_path: Optional path to save the visualization
            
        Returns:
            Image with bounding boxes drawn
        """
        image = Image.open(image_path).convert('RGB')
        draw = ImageDraw.Draw(image)
        
        width, height = image.size
        
        for bbox in bounding_boxes:
            # Convert percentages to pixel coordinates
            x1 = int(bbox.x_min * width)
            y1 = int(bbox.y_min * height)
            x2 = int(bbox.x_max * width)
            y2 = int(bbox.y_max * height)
            
            # Draw bounding box
            draw.rectangle([x1, y1, x2, y2], outline='red', width=3)
            
            # Draw label
            label_text = f"{bbox.label} ({bbox.confidence:.2f})"
            draw.text((x1, y1-20), label_text, fill='red')
        
        if output_path:
            image.save(output_path)
        
        return image 