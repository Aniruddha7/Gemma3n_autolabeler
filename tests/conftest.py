"""
Pytest configuration and fixtures for the Gemma 3n Auto Labeler tests.
"""

import pytest
import tempfile
import os
from pathlib import Path
from PIL import Image
import numpy as np

# Add src to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.auto_labeler_simple import SimpleAutoLabeler, BoundingBox, ClassificationResult, LabelingTask


@pytest.fixture
def sample_labeler():
    """Provide a SimpleAutoLabeler instance for testing."""
    return SimpleAutoLabeler()


@pytest.fixture
def sample_texts():
    """Provide sample texts for sentiment analysis testing."""
    return [
        "I absolutely love this product! It's amazing and works perfectly.",
        "This is the worst experience I've ever had. Terrible service!",
        "The weather is nice today. It's neither too hot nor too cold.",
        "The new AI model shows remarkable improvements in performance.",
        "Customer service was helpful and resolved my issue quickly."
    ]


@pytest.fixture
def sample_categories():
    """Provide sample categories for classification testing."""
    return ["technology", "politics", "sports", "entertainment", "science", "business"]


@pytest.fixture
def sample_bounding_boxes():
    """Provide sample bounding boxes for testing."""
    return [
        BoundingBox(0.1, 0.2, 0.8, 0.9, "dog", 0.95),
        BoundingBox(0.3, 0.4, 0.7, 0.8, "cat", 0.87),
        BoundingBox(0.2, 0.1, 0.9, 0.6, "car", 0.92)
    ]


@pytest.fixture
def sample_classifications():
    """Provide sample classification results for testing."""
    return [
        ClassificationResult("positive", 0.95, [("neutral", 0.05)]),
        ClassificationResult("technology", 0.88, [("science", 0.10), ("business", 0.02)]),
        ClassificationResult("dog", 0.92, [("cat", 0.06), ("wolf", 0.02)])
    ]


@pytest.fixture
def temp_data_dir():
    """Provide a temporary directory for test data."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield Path(temp_dir)


@pytest.fixture
def sample_images(temp_data_dir):
    """Generate sample test images."""
    images = []
    for i in range(3):
        # Create a simple test image
        img = Image.new('RGB', (224, 224), color=(i * 80, i * 80, i * 80))
        img_path = temp_data_dir / f"test_image_{i}.jpg"
        img.save(img_path)
        images.append(str(img_path))
    return images


@pytest.fixture
def sample_text_files(temp_data_dir):
    """Create sample text files for testing."""
    texts = [
        "This is a positive review about a great product.",
        "Negative feedback about poor customer service.",
        "Neutral comment about the weather today."
    ]
    
    files = []
    for i, text in enumerate(texts):
        file_path = temp_data_dir / f"sample_text_{i}.txt"
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(text)
        files.append(str(file_path))
    
    return files


@pytest.fixture
def mock_gemma_response():
    """Mock response from Gemma 3n model."""
    return {
        "objects": [
            {
                "label": "dog",
                "x_min": 0.1,
                "y_min": 0.2,
                "x_max": 0.8,
                "y_max": 0.9,
                "confidence": 0.95
            }
        ]
    }


@pytest.fixture
def expected_sentiment_results():
    """Expected results for sentiment analysis tests."""
    return [
        {"sentiment": "positive", "confidence": 0.95, "intensity": "strong"},
        {"sentiment": "negative", "confidence": 0.92, "intensity": "strong"},
        {"sentiment": "neutral", "confidence": 0.75, "intensity": "mild"}
    ]


@pytest.fixture
def test_config():
    """Test configuration parameters."""
    return {
        "confidence_threshold": 0.5,
        "max_length": 512,
        "temperature": 0.7,
        "top_p": 0.9
    }


# Custom assertions for testing
def assert_bounding_box_valid(bbox):
    """Assert that bounding box coordinates are valid."""
    assert 0 <= bbox.x_min <= bbox.x_max <= 1, "Invalid x coordinates"
    assert 0 <= bbox.y_min <= bbox.y_max <= 1, "Invalid y coordinates"
    assert 0 <= bbox.confidence <= 1, "Invalid confidence score"
    assert len(bbox.label) > 0, "Empty label"


def assert_classification_valid(classification):
    """Assert that classification result is valid."""
    assert len(classification.label) > 0, "Empty classification label"
    assert 0 <= classification.confidence <= 1, "Invalid confidence score"
    assert isinstance(classification.alternatives, list), "Alternatives must be a list"


def assert_sentiment_result_valid(result):
    """Assert that sentiment analysis result is valid."""
    required_keys = ["text", "sentiment", "confidence"]
    for key in required_keys:
        assert key in result, f"Missing required key: {key}"
    
    valid_sentiments = ["positive", "negative", "neutral"]
    assert result["sentiment"] in valid_sentiments, f"Invalid sentiment: {result['sentiment']}"
    assert 0 <= result["confidence"] <= 1, "Invalid confidence score"


# Test data generators
def generate_test_dataset(size=10):
    """Generate a test dataset of specified size."""
    dataset = []
    for i in range(size):
        item = {
            "id": f"item_{i}",
            "text": f"Sample text {i} for testing purposes.",
            "expected_sentiment": "neutral" if i % 3 == 0 else "positive" if i % 3 == 1 else "negative"
        }
        dataset.append(item)
    return dataset


def create_mock_image(width=224, height=224, color=(128, 128, 128)):
    """Create a mock image for testing."""
    return Image.new('RGB', (width, height), color=color)


# Performance testing utilities
def measure_execution_time(func, *args, **kwargs):
    """Measure execution time of a function."""
    import time
    start_time = time.time()
    result = func(*args, **kwargs)
    end_time = time.time()
    return result, end_time - start_time


def check_memory_usage():
    """Get current memory usage."""
    import psutil
    import os
    process = psutil.Process(os.getpid())
    return process.memory_info().rss


# Cleanup utilities
@pytest.fixture(autouse=True)
def cleanup_temp_files():
    """Automatically cleanup temporary files after tests."""
    yield
    # Cleanup code can be added here if needed 