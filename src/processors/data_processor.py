"""
Data Processor for Gemma 3n Auto Labeler

Handles comprehensive data preprocessing including:
- Text cleaning and normalization
- Lemmatization and stemming
- Special character removal
- Image preprocessing
- Batch processing utilities
"""

import re
import string
import unicodedata
import logging
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import asyncio
import json

# Text processing libraries
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tag import pos_tag

# Image processing
from PIL import Image, ImageEnhance, ImageFilter
import cv2
import numpy as np

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')

logger = logging.getLogger(__name__)

class DataProcessor:
    """
    Comprehensive data processor for text and image preprocessing.
    """
    
    def __init__(self):
        """Initialize the data processor with NLTK components."""
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        
        # Common text cleaning patterns
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        self.phone_pattern = re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b')
        self.html_pattern = re.compile(r'<[^>]+>')
        
        logger.info("✅ Data processor initialized successfully")
    
    def clean_text(self, text: str, options: Optional[Dict[str, bool]] = None) -> str:
        """
        Comprehensive text cleaning with configurable options.
        
        Args:
            text: Input text to clean
            options: Dictionary of cleaning options
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Default options
        default_options = {
            "remove_urls": True,
            "remove_emails": True,
            "remove_phones": True,
            "remove_html": True,
            "remove_special_chars": True,
            "remove_numbers": False,
            "remove_punctuation": False,
            "normalize_whitespace": True,
            "lowercase": True,
            "remove_stopwords": False,
            "lemmatize": False,
            "stem": False
        }
        
        # Update with provided options
        if options:
            default_options.update(options)
        
        cleaned_text = text
        
        # Remove URLs
        if default_options["remove_urls"]:
            cleaned_text = self.url_pattern.sub('', cleaned_text)
        
        # Remove emails
        if default_options["remove_emails"]:
            cleaned_text = self.email_pattern.sub('', cleaned_text)
        
        # Remove phone numbers
        if default_options["remove_phones"]:
            cleaned_text = self.phone_pattern.sub('', cleaned_text)
        
        # Remove HTML tags
        if default_options["remove_html"]:
            cleaned_text = self.html_pattern.sub('', cleaned_text)
        
        # Remove special characters
        if default_options["remove_special_chars"]:
            # Keep alphanumeric, spaces, and basic punctuation
            cleaned_text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', '', cleaned_text)
        
        # Remove numbers
        if default_options["remove_numbers"]:
            cleaned_text = re.sub(r'\d+', '', cleaned_text)
        
        # Remove punctuation
        if default_options["remove_punctuation"]:
            cleaned_text = cleaned_text.translate(str.maketrans('', '', string.punctuation))
        
        # Normalize whitespace
        if default_options["normalize_whitespace"]:
            cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
        
        # Convert to lowercase
        if default_options["lowercase"]:
            cleaned_text = cleaned_text.lower()
        
        # Tokenize for further processing
        if default_options["remove_stopwords"] or default_options["lemmatize"] or default_options["stem"]:
            tokens = word_tokenize(cleaned_text)
            
            # Remove stopwords
            if default_options["remove_stopwords"]:
                tokens = [token for token in tokens if token.lower() not in self.stop_words]
            
            # Lemmatization
            if default_options["lemmatize"]:
                tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
            
            # Stemming
            if default_options["stem"]:
                tokens = [self.stemmer.stem(token) for token in tokens]
            
            cleaned_text = ' '.join(tokens)
        
        return cleaned_text
    
    def preprocess_text_file(self, file_path: Union[str, Path], options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Preprocess a text file with comprehensive cleaning.
        
        Args:
            file_path: Path to the text file
            options: Preprocessing options
            
        Returns:
            Dictionary with preprocessing results
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            # Clean the text
            cleaned_text = self.clean_text(text, options)
            
            # Analyze the text
            analysis = self.analyze_text(cleaned_text)
            
            return {
                "original_length": len(text),
                "cleaned_length": len(cleaned_text),
                "cleaned_text": cleaned_text,
                "analysis": analysis,
                "file_path": str(file_path)
            }
            
        except Exception as e:
            logger.error(f"Error preprocessing text file {file_path}: {e}")
            return {"error": str(e), "file_path": str(file_path)}
    
    def analyze_text(self, text: str) -> Dict[str, Any]:
        """
        Analyze text characteristics.
        
        Args:
            text: Text to analyze
            
        Returns:
            Analysis results
        """
        if not text:
            return {}
        
        # Tokenize
        tokens = word_tokenize(text)
        sentences = sent_tokenize(text)
        
        # Basic statistics
        analysis = {
            "word_count": len(tokens),
            "sentence_count": len(sentences),
            "character_count": len(text),
            "average_sentence_length": len(tokens) / len(sentences) if sentences else 0,
            "unique_words": len(set(tokens)),
            "vocabulary_diversity": len(set(tokens)) / len(tokens) if tokens else 0
        }
        
        # Part of speech analysis
        try:
            pos_tags = pos_tag(tokens)
            pos_counts = {}
            for _, tag in pos_tags:
                pos_counts[tag] = pos_counts.get(tag, 0) + 1
            analysis["pos_distribution"] = pos_counts
        except Exception as e:
            logger.warning(f"POS analysis failed: {e}")
        
        # Sentiment indicators (simple heuristics)
        positive_words = ["good", "great", "excellent", "amazing", "wonderful", "fantastic", "love", "like"]
        negative_words = ["bad", "terrible", "awful", "horrible", "hate", "dislike", "worst"]
        
        text_lower = text.lower()
        positive_count = sum(1 for word in positive_words if word in text_lower)
        negative_count = sum(1 for word in negative_words if word in text_lower)
        
        analysis["sentiment_indicators"] = {
            "positive_words": positive_count,
            "negative_words": negative_count,
            "sentiment_ratio": positive_count / (positive_count + negative_count + 1)
        }
        
        return analysis
    
    def preprocess_image_file(self, file_path: Union[str, Path], options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Preprocess an image file.
        
        Args:
            file_path: Path to the image file
            options: Preprocessing options
            
        Returns:
            Dictionary with preprocessing results
        """
        try:
            # Default options
            default_options = {
                "resize": True,
                "max_size": (1024, 1024),
                "normalize": True,
                "enhance_contrast": False,
                "remove_noise": False,
                "convert_to_rgb": True
            }
            
            if options:
                default_options.update(options)
            
            # Load image
            image = Image.open(file_path)
            
            # Convert to RGB if needed
            if default_options["convert_to_rgb"] and image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize if needed
            if default_options["resize"]:
                image.thumbnail(default_options["max_size"], Image.Resampling.LANCZOS)
            
            # Enhance contrast
            if default_options["enhance_contrast"]:
                enhancer = ImageEnhance.Contrast(image)
                image = enhancer.enhance(1.2)
            
            # Remove noise
            if default_options["remove_noise"]:
                image = image.filter(ImageFilter.MedianFilter(size=3))
            
            # Convert to numpy array for normalization
            if default_options["normalize"]:
                img_array = np.array(image)
                img_array = img_array.astype(np.float32) / 255.0
                image = Image.fromarray((img_array * 255).astype(np.uint8))
            
            # Save processed image
            processed_path = str(file_path).replace('.', '_processed.')
            image.save(processed_path)
            
            return {
                "original_size": Image.open(file_path).size,
                "processed_size": image.size,
                "processed_path": processed_path,
                "file_path": str(file_path)
            }
            
        except Exception as e:
            logger.error(f"Error preprocessing image file {file_path}: {e}")
            return {"error": str(e), "file_path": str(file_path)}
    
    async def preprocess_batch(self, file_paths: List[Union[str, Path]], task_type: str) -> List[Union[str, Path]]:
        """
        Preprocess a batch of files asynchronously.
        
        Args:
            file_paths: List of file paths to process
            task_type: Type of task (sentiment, classification, detection)
            
        Returns:
            List of processed file paths
        """
        processed_paths = []
        
        # Determine preprocessing options based on task type
        if task_type in ["sentiment", "classification"]:
            # Text preprocessing
            text_options = {
                "remove_urls": True,
                "remove_emails": True,
                "remove_html": True,
                "normalize_whitespace": True,
                "lowercase": True,
                "remove_stopwords": task_type == "classification",  # Remove stopwords for classification
                "lemmatize": task_type == "classification"  # Lemmatize for classification
            }
            
            for file_path in file_paths:
                if file_path.suffix.lower() in ['.txt', '.json', '.csv']:
                    result = self.preprocess_text_file(file_path, text_options)
                    if "error" not in result:
                        # Save cleaned text to new file
                        cleaned_path = str(file_path).replace('.', '_cleaned.')
                        with open(cleaned_path, 'w', encoding='utf-8') as f:
                            f.write(result["cleaned_text"])
                        processed_paths.append(cleaned_path)
                    else:
                        processed_paths.append(str(file_path))
                else:
                    processed_paths.append(str(file_path))
        
        elif task_type == "detection":
            # Image preprocessing
            image_options = {
                "resize": True,
                "max_size": (1024, 1024),
                "normalize": True,
                "convert_to_rgb": True
            }
            
            for file_path in file_paths:
                if file_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    result = self.preprocess_image_file(file_path, image_options)
                    if "error" not in result:
                        processed_paths.append(result["processed_path"])
                    else:
                        processed_paths.append(str(file_path))
                else:
                    processed_paths.append(str(file_path))
        
        else:
            # No preprocessing for other task types
            processed_paths = [str(path) for path in file_paths]
        
        return processed_paths
    
    def extract_text_from_file(self, file_path: Union[str, Path]) -> str:
        """
        Extract text from various file formats.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Extracted text
        """
        try:
            file_path = Path(file_path)
            
            if file_path.suffix.lower() == '.json':
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # Try to extract text from common JSON structures
                    if isinstance(data, dict):
                        # Look for common text fields
                        text_fields = ['text', 'content', 'body', 'message', 'description']
                        for field in text_fields:
                            if field in data:
                                return str(data[field])
                        # If no specific field, convert entire dict to string
                        return json.dumps(data, ensure_ascii=False)
                    else:
                        return str(data)
            
            elif file_path.suffix.lower() == '.csv':
                import pandas as pd
                df = pd.read_csv(file_path)
                # Combine all text columns
                text_columns = df.select_dtypes(include=['object']).columns
                return ' '.join(df[text_columns].astype(str).values.flatten())
            
            else:
                # Default to reading as text
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
                    
        except Exception as e:
            logger.error(f"Error extracting text from {file_path}: {e}")
            return ""
    
    def create_preprocessing_pipeline(self, pipeline_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create a configurable preprocessing pipeline.
        
        Args:
            pipeline_config: Configuration for the pipeline
            
        Returns:
            Pipeline configuration
        """
        pipeline = {
            "text_cleaning": {
                "enabled": pipeline_config.get("text_cleaning", True),
                "steps": [
                    "remove_urls",
                    "remove_emails", 
                    "remove_html",
                    "normalize_whitespace",
                    "lowercase"
                ]
            },
            "text_analysis": {
                "enabled": pipeline_config.get("text_analysis", True),
                "steps": [
                    "tokenization",
                    "pos_tagging",
                    "sentiment_indicators"
                ]
            },
            "image_processing": {
                "enabled": pipeline_config.get("image_processing", True),
                "steps": [
                    "resize",
                    "normalize",
                    "convert_to_rgb"
                ]
            },
            "quality_checks": {
                "enabled": pipeline_config.get("quality_checks", True),
                "steps": [
                    "file_size_check",
                    "format_validation",
                    "content_validation"
                ]
            }
        }
        
        return pipeline
    
    def validate_data_quality(self, file_path: Union[str, Path], data_type: str) -> Dict[str, Any]:
        """
        Validate data quality for a file.
        
        Args:
            file_path: Path to the file
            data_type: Type of data (text, image)
            
        Returns:
            Quality validation results
        """
        try:
            file_path = Path(file_path)
            
            # Basic file checks
            if not file_path.exists():
                return {"valid": False, "error": "File does not exist"}
            
            file_size = file_path.stat().st_size
            
            # Size limits
            if data_type == "text" and file_size > 10 * 1024 * 1024:  # 10MB
                return {"valid": False, "error": "Text file too large"}
            
            if data_type == "image" and file_size > 50 * 1024 * 1024:  # 50MB
                return {"valid": False, "error": "Image file too large"}
            
            # Format validation
            if data_type == "text":
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read(1000)  # Read first 1000 chars
                    if not content.strip():
                        return {"valid": False, "error": "Empty text file"}
                except UnicodeDecodeError:
                    return {"valid": False, "error": "Invalid text encoding"}
            
            elif data_type == "image":
                try:
                    with Image.open(file_path) as img:
                        img.verify()
                except Exception:
                    return {"valid": False, "error": "Invalid image format"}
            
            return {
                "valid": True,
                "file_size": file_size,
                "file_type": file_path.suffix.lower()
            }
            
        except Exception as e:
            return {"valid": False, "error": str(e)} 