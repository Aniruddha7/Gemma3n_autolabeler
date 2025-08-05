"""
Simple test for the auto labeler
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    print("Testing import...")
    from models.gemma3n_auto_labeler import Gemma3nAutoLabeler, LabelingTask, BoundingBox, ClassificationResult
    print("✅ Import successful!")
    
    # Test basic functionality
    print("\nTesting basic functionality...")
    labeler = Gemma3nAutoLabeler(enable_mock=True)
    print("✅ Labeler created!")
    
    # Test sentiment analysis
    print("\nTesting sentiment analysis...")
    result = labeler.label_text_for_sentiment("I love this product!")
    print(f"✅ Sentiment: {result['sentiment']}, Confidence: {result['confidence']}")
    
    # Test text classification
    print("\nTesting text classification...")
    categories = ["technology", "politics", "sports", "entertainment"]
    classification = labeler.label_text_for_classification("AI technology is advancing rapidly", categories)
    print(f"✅ Classification: {classification[0].category}, Confidence: {classification[0].confidence}")
    
    # Test object detection
    print("\nTesting object detection...")
    bboxes = labeler.label_image_for_detection("test_image.jpg")
    print(f"✅ Detected {len(bboxes)} objects")
    
    print("\n🎉 All tests passed!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc() 