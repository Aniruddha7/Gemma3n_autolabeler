"""
Unit tests for the SimpleAutoLabeler class.
"""

import pytest
import json
from pathlib import Path

from models.auto_labeler_simple import SimpleAutoLabeler, BoundingBox, ClassificationResult, LabelingTask


class TestSimpleAutoLabeler:
    """Test cases for SimpleAutoLabeler class."""
    
    def test_initialization(self):
        """Test SimpleAutoLabeler initialization."""
        labeler = SimpleAutoLabeler()
        assert labeler.model_name == "google/gemma-3n-2b"
        assert labeler.device == "auto"
        assert len(labeler.labeling_prompts) > 0
    
    def test_labeling_prompts_structure(self):
        """Test that labeling prompts are properly structured."""
        labeler = SimpleAutoLabeler()
        
        # Check that all task types have prompts
        for task in LabelingTask:
            assert task in labeler.labeling_prompts
            assert len(labeler.labeling_prompts[task]) > 0
    
    def test_prompt_formatting(self):
        """Test prompt formatting with categories."""
        labeler = SimpleAutoLabeler()
        
        # Test image classification prompt formatting
        prompt = labeler.labeling_prompts[LabelingTask.IMAGE_CLASSIFICATION]["classification"]
        formatted = prompt.format(categories="dog, cat, bird")
        
        assert "dog, cat, bird" in formatted
        assert "{categories}" not in formatted


class TestSentimentAnalysis:
    """Test cases for sentiment analysis functionality."""
    
    def test_positive_sentiment(self, sample_labeler):
        """Test positive sentiment detection."""
        text = "I absolutely love this product! It's amazing and works perfectly."
        result = sample_labeler.label_text_for_sentiment(text)
        
        assert result["sentiment"] == "positive"
        assert result["confidence"] > 0.8
        assert "text" in result
        assert "intensity" in result
    
    def test_negative_sentiment(self, sample_labeler):
        """Test negative sentiment detection."""
        text = "This is the worst experience I've ever had. Terrible service!"
        result = sample_labeler.label_text_for_sentiment(text)
        
        assert result["sentiment"] == "negative"
        assert result["confidence"] > 0.8
    
    def test_neutral_sentiment(self, sample_labeler):
        """Test neutral sentiment detection."""
        text = "The weather is nice today. It's neither too hot nor too cold."
        result = sample_labeler.label_text_for_sentiment(text)
        
        assert result["sentiment"] == "neutral"
        assert result["confidence"] > 0.5
    
    def test_emotion_detection(self, sample_labeler):
        """Test emotion detection functionality."""
        text = "I absolutely love this product!"
        result = sample_labeler.label_text_for_sentiment(text, include_emotion=True)
        
        assert "primary_emotion" in result
        assert result["primary_emotion"] in ["joy", "neutral"]
    
    def test_sentiment_result_structure(self, sample_labeler):
        """Test that sentiment results have correct structure."""
        text = "Test text for sentiment analysis."
        result = sample_labeler.label_text_for_sentiment(text)
        
        required_keys = ["text", "sentiment", "confidence", "intensity"]
        for key in required_keys:
            assert key in result, f"Missing required key: {key}"
        
        assert result["text"] == text
        assert result["sentiment"] in ["positive", "negative", "neutral"]
        assert 0 <= result["confidence"] <= 1


class TestTextClassification:
    """Test cases for text classification functionality."""
    
    def test_topic_classification(self, sample_labeler, sample_categories):
        """Test topic classification."""
        text = "The latest developments in artificial intelligence are revolutionary."
        result = sample_labeler.label_text_for_classification(text, sample_categories, "topic")
        
        assert result.label in sample_categories
        assert result.confidence > 0.5
        assert isinstance(result.alternatives, list)
    
    def test_intent_classification(self, sample_labeler):
        """Test intent classification."""
        text = "What is the weather like today?"
        categories = ["question", "statement", "command", "request"]
        result = sample_labeler.label_text_for_classification(text, categories, "intent")
        
        assert result.label in categories
        assert result.confidence > 0.5
    
    def test_classification_with_keywords(self, sample_labeler):
        """Test classification with keyword matching."""
        text = "Technology companies are investing heavily in AI research."
        categories = ["technology", "politics", "sports"]
        result = sample_labeler.label_text_for_classification(text, categories, "topic")
        
        # Should match "technology" due to keyword presence
        assert result.label == "technology"
        assert result.confidence > 0.8
    
    def test_classification_result_structure(self, sample_labeler):
        """Test that classification results have correct structure."""
        text = "Sample text for classification."
        categories = ["category1", "category2"]
        result = sample_labeler.label_text_for_classification(text, categories)
        
        assert len(result.label) > 0
        assert 0 <= result.confidence <= 1
        assert isinstance(result.alternatives, list)


class TestObjectDetection:
    """Test cases for object detection functionality."""
    
    def test_object_detection_basic(self, sample_labeler):
        """Test basic object detection."""
        image_path = "test_image.jpg"
        bboxes = sample_labeler.label_image_for_detection(image_path)
        
        assert isinstance(bboxes, list)
        assert len(bboxes) > 0
        
        for bbox in bboxes:
            assert isinstance(bbox, BoundingBox)
            assert 0 <= bbox.x_min <= bbox.x_max <= 1
            assert 0 <= bbox.y_min <= bbox.y_max <= 1
            assert 0 <= bbox.confidence <= 1
            assert len(bbox.label) > 0
    
    def test_confidence_threshold_filtering(self, sample_labeler):
        """Test confidence threshold filtering."""
        image_path = "test_image.jpg"
        
        # Test with high threshold
        bboxes_high = sample_labeler.label_image_for_detection(image_path, confidence_threshold=0.9)
        
        # Test with low threshold
        bboxes_low = sample_labeler.label_image_for_detection(image_path, confidence_threshold=0.5)
        
        # Should have fewer detections with higher threshold
        assert len(bboxes_high) <= len(bboxes_low)
        
        # All detections should meet threshold
        for bbox in bboxes_high:
            assert bbox.confidence >= 0.9
    
    def test_bounding_box_structure(self, sample_labeler):
        """Test bounding box data structure."""
        image_path = "test_image.jpg"
        bboxes = sample_labeler.label_image_for_detection(image_path)
        
        for bbox in bboxes:
            # Test to_dict method
            bbox_dict = bbox.to_dict()
            required_keys = ["x_min", "y_min", "x_max", "y_max", "label", "confidence"]
            for key in required_keys:
                assert key in bbox_dict
            
            # Test coordinate validity
            assert bbox.x_min <= bbox.x_max
            assert bbox.y_min <= bbox.y_max
            assert 0 <= bbox.x_min <= 1
            assert 0 <= bbox.x_max <= 1
            assert 0 <= bbox.y_min <= 1
            assert 0 <= bbox.y_max <= 1


class TestImageClassification:
    """Test cases for image classification functionality."""
    
    def test_single_label_classification(self, sample_labeler):
        """Test single-label image classification."""
        image_path = "test_image.jpg"
        categories = ["dog", "cat", "bird"]
        result = sample_labeler.label_image_for_classification(image_path, categories)
        
        assert isinstance(result, ClassificationResult)
        assert result.label in categories
        assert result.confidence > 0.5
        assert isinstance(result.alternatives, list)
    
    def test_multi_label_classification(self, sample_labeler):
        """Test multi-label image classification."""
        image_path = "test_image.jpg"
        categories = ["dog", "cat", "bird"]
        results = sample_labeler.label_image_for_classification(image_path, categories, multi_label=True)
        
        assert isinstance(results, list)
        assert len(results) > 0
        
        for result in results:
            assert isinstance(result, ClassificationResult)
            assert result.label in categories
            assert result.confidence > 0.5
    
    def test_classification_with_empty_categories(self, sample_labeler):
        """Test classification with empty categories list."""
        image_path = "test_image.jpg"
        result = sample_labeler.label_image_for_classification(image_path, [])
        
        assert result.label == "unknown"
        assert result.confidence == 0.0


class TestBatchProcessing:
    """Test cases for batch processing functionality."""
    
    def test_create_labeled_dataset_sentiment(self, sample_labeler, temp_data_dir):
        """Test batch sentiment analysis dataset creation."""
        # Create test text files
        texts = ["Positive text", "Negative text", "Neutral text"]
        for i, text in enumerate(texts):
            file_path = temp_data_dir / f"text_{i}.txt"
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(text)
        
        output_path = temp_data_dir / "output"
        results = sample_labeler.create_labeled_dataset(
            temp_data_dir, 
            LabelingTask.SENTIMENT_ANALYSIS, 
            output_path
        )
        
        assert results["task"] == "sentiment_analysis"
        assert results["total_files"] == 3
        assert results["labeled_files"] == 3
        assert results["errors"] == 0
        assert len(results["results"]) == 3
        
        # Check output file exists
        output_file = output_path / "labeled_dataset.json"
        assert output_file.exists()
        
        # Verify JSON structure
        with open(output_file, 'r') as f:
            data = json.load(f)
            assert "results" in data
            assert len(data["results"]) == 3
    
    def test_create_labeled_dataset_classification(self, sample_labeler, temp_data_dir):
        """Test batch text classification dataset creation."""
        # Create test text files
        texts = ["Technology article", "Sports news", "Business report"]
        for i, text in enumerate(texts):
            file_path = temp_data_dir / f"text_{i}.txt"
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(text)
        
        output_path = temp_data_dir / "output"
        results = sample_labeler.create_labeled_dataset(
            temp_data_dir,
            LabelingTask.TEXT_CLASSIFICATION,
            output_path,
            categories=["technology", "sports", "business"],
            task_type="topic"
        )
        
        assert results["task"] == "text_classification"
        assert results["total_files"] == 3
        assert results["labeled_files"] == 3
        assert results["errors"] == 0
    
    def test_batch_processing_error_handling(self, sample_labeler, temp_data_dir):
        """Test error handling in batch processing."""
        # Create a file that will cause an error
        error_file = temp_data_dir / "error.txt"
        with open(error_file, 'w', encoding='utf-8') as f:
            f.write("Normal text")
        
        # Mock an error by creating an invalid file
        invalid_file = temp_data_dir / "invalid.xyz"
        with open(invalid_file, 'w') as f:
            f.write("Invalid file")
        
        output_path = temp_data_dir / "output"
        results = sample_labeler.create_labeled_dataset(
            temp_data_dir,
            LabelingTask.SENTIMENT_ANALYSIS,
            output_path
        )
        
        # Should handle errors gracefully
        assert results["errors"] >= 0
        assert results["labeled_files"] >= 1


class TestModelInfo:
    """Test cases for model information functionality."""
    
    def test_get_model_info(self, sample_labeler):
        """Test model information retrieval."""
        info = sample_labeler.get_model_info()
        
        required_keys = ["model_name", "device", "model_type", "parameters", "trainable_parameters"]
        for key in required_keys:
            assert key in info
        
        assert info["model_name"] == "google/gemma-3n-2b"
        assert info["device"] == "auto"
        assert info["model_type"] == "SimpleAutoLabeler"
        assert isinstance(info["parameters"], int)
        assert isinstance(info["trainable_parameters"], int)


# Integration tests
class TestIntegration:
    """Integration tests for the complete workflow."""
    
    def test_end_to_end_sentiment_workflow(self, sample_labeler):
        """Test complete sentiment analysis workflow."""
        # Test multiple texts
        texts = [
            "I love this product!",
            "This is terrible.",
            "The weather is okay."
        ]
        
        results = []
        for text in texts:
            result = sample_labeler.label_text_for_sentiment(text, include_emotion=True)
            results.append(result)
        
        # Verify all results
        assert len(results) == 3
        for result in results:
            assert "sentiment" in result
            assert "confidence" in result
            assert "primary_emotion" in result
    
    def test_end_to_end_classification_workflow(self, sample_labeler):
        """Test complete classification workflow."""
        # Test text classification
        text = "AI technology is advancing rapidly."
        categories = ["technology", "science", "business"]
        result = sample_labeler.label_text_for_classification(text, categories, "topic")
        
        # Test image classification
        image_path = "test_image.jpg"
        img_result = sample_labeler.label_image_for_classification(image_path, categories)
        
        # Verify results
        assert result.label in categories
        assert img_result.label in categories
        assert result.confidence > 0.5
        assert img_result.confidence > 0.5 