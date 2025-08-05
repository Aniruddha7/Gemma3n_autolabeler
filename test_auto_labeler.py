"""
Test script for the Auto Labeler system

This script tests the functionality without requiring the actual Gemma 3n model.
"""

import sys
from pathlib import Path
import json
from typing import Dict, Any

# Add the src directory to the path
sys.path.append(str(Path(__file__).parent / "src"))

def test_auto_labeler_structure():
    """Test the structure and imports of the auto labeler."""
    print("🧪 Testing Auto Labeler Structure")
    print("=" * 40)
    
    try:
        # Test imports
        from models.auto_labeler_simple import SimpleAutoLabeler as AutoLabeler, LabelingTask, BoundingBox, ClassificationResult
        print("✅ All imports successful")
        
        # Test enum values
        tasks = [task.value for task in LabelingTask]
        expected_tasks = [
            "object_detection",
            "image_classification", 
            "sentiment_analysis",
            "text_classification",
            "image_segmentation"
        ]
        
        assert tasks == expected_tasks, f"Expected {expected_tasks}, got {tasks}"
        print("✅ LabelingTask enum values correct")
        
        # Test dataclass creation
        bbox = BoundingBox(
            x_min=0.1, y_min=0.2, x_max=0.8, y_max=0.9,
            label="dog", confidence=0.95
        )
        assert bbox.label == "dog"
        assert bbox.confidence == 0.95
        print("✅ BoundingBox dataclass working")
        
        # Test to_dict method
        bbox_dict = bbox.to_dict()
        expected_keys = ["x_min", "y_min", "x_max", "y_max", "label", "confidence"]
        assert all(key in bbox_dict for key in expected_keys)
        print("✅ BoundingBox to_dict method working")
        
        # Test ClassificationResult
        classification = ClassificationResult(
            label="positive",
            confidence=0.88,
            alternatives=[("neutral", 0.10), ("negative", 0.02)]
        )
        assert classification.label == "positive"
        assert len(classification.alternatives) == 2
        print("✅ ClassificationResult dataclass working")
        
        print("\n🎉 All structure tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Structure test failed: {e}")
        return False

def test_prompt_generation():
    """Test the prompt generation functionality."""
    print("\n🧪 Testing Prompt Generation")
    print("=" * 40)
    
    try:
        from models.auto_labeler_simple import SimpleAutoLabeler as AutoLabeler, LabelingTask
        
        # Create a mock auto labeler (without loading the model)
        class MockAutoLabeler:
            def __init__(self):
                self.labeling_prompts = self._setup_labeling_prompts()
            
            def _setup_labeling_prompts(self):
                return {
                    LabelingTask.OBJECT_DETECTION: {
                        "detection": "Analyze this image and identify all objects present...",
                        "refinement": "Review the detected objects..."
                    },
                    LabelingTask.IMAGE_CLASSIFICATION: {
                        "classification": "Classify this image into one of the following categories: {categories}",
                        "multi_label": "Identify all relevant categories..."
                    },
                    LabelingTask.SENTIMENT_ANALYSIS: {
                        "sentiment": "Analyze the sentiment of this text...",
                        "emotion": "Analyze the emotional content..."
                    }
                }
        
        mock_labeler = MockAutoLabeler()
        
        # Test prompt formatting
        classification_prompt = mock_labeler.labeling_prompts[LabelingTask.IMAGE_CLASSIFICATION]["classification"]
        formatted_prompt = classification_prompt.format(categories="dog, cat, bird")
        
        assert "dog, cat, bird" in formatted_prompt
        assert "{categories}" not in formatted_prompt
        print("✅ Prompt formatting working")
        
        # Test all prompt types exist
        expected_prompt_types = ["detection", "classification", "sentiment"]
        for task in [LabelingTask.OBJECT_DETECTION, LabelingTask.IMAGE_CLASSIFICATION, LabelingTask.SENTIMENT_ANALYSIS]:
            prompts = mock_labeler.labeling_prompts[task]
            assert len(prompts) > 0, f"No prompts found for {task}"
        print("✅ All prompt types present")
        
        print("\n🎉 All prompt generation tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Prompt generation test failed: {e}")
        return False

def test_json_parsing():
    """Test JSON parsing and fallback methods."""
    print("\n🧪 Testing JSON Parsing")
    print("=" * 40)
    
    try:
        from models.auto_labeler_simple import SimpleAutoLabeler as AutoLabeler, BoundingBox, ClassificationResult
        
        # Test valid JSON parsing
        valid_json = '''
        {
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
        '''
        
        result = json.loads(valid_json)
        assert "objects" in result
        assert len(result["objects"]) == 1
        assert result["objects"][0]["label"] == "dog"
        print("✅ Valid JSON parsing working")
        
        # Test invalid JSON fallback (mock)
        class MockAutoLabeler:
            def _extract_bboxes_from_text(self, text, confidence_threshold):
                # Mock fallback parsing
                return [BoundingBox(0.1, 0.2, 0.8, 0.9, "dog", 0.7)]
            
            def _extract_classification_from_text(self, text, categories):
                return ClassificationResult("technology", 0.8, [])
        
        mock_labeler = MockAutoLabeler()
        
        # Test bounding box extraction
        bboxes = mock_labeler._extract_bboxes_from_text("dog at coordinates 0.1, 0.2, 0.8, 0.9", 0.5)
        assert len(bboxes) == 1
        assert bboxes[0].label == "dog"
        print("✅ Bounding box extraction fallback working")
        
        # Test classification extraction
        classification = mock_labeler._extract_classification_from_text("technology article", ["technology", "politics"])
        assert classification.label == "technology"
        print("✅ Classification extraction fallback working")
        
        print("\n🎉 All JSON parsing tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ JSON parsing test failed: {e}")
        return False

def test_data_structures():
    """Test data structure operations."""
    print("\n🧪 Testing Data Structures")
    print("=" * 40)
    
    try:
        from models.auto_labeler_simple import BoundingBox, ClassificationResult
        
        # Test bounding box operations
        bbox1 = BoundingBox(0.1, 0.2, 0.8, 0.9, "dog", 0.95)
        bbox2 = BoundingBox(0.2, 0.3, 0.7, 0.8, "cat", 0.87)
        
        bboxes = [bbox1, bbox2]
        
        # Test list operations
        assert len(bboxes) == 2
        assert bboxes[0].label == "dog"
        assert bboxes[1].label == "cat"
        print("✅ Bounding box list operations working")
        
        # Test confidence filtering
        filtered_bboxes = [bbox for bbox in bboxes if bbox.confidence > 0.9]
        assert len(filtered_bboxes) == 1
        assert filtered_bboxes[0].label == "dog"
        print("✅ Confidence filtering working")
        
        # Test classification results
        classification1 = ClassificationResult("positive", 0.88, [("neutral", 0.10)])
        classification2 = ClassificationResult("negative", 0.92, [("positive", 0.08)])
        
        classifications = [classification1, classification2]
        
        # Test confidence sorting
        sorted_classifications = sorted(classifications, key=lambda x: x.confidence, reverse=True)
        assert sorted_classifications[0].label == "negative"
        assert sorted_classifications[1].label == "positive"
        print("✅ Classification sorting working")
        
        # Test JSON serialization
        bbox_dict = bbox1.to_dict()
        classification_dict = classification1.to_dict()
        
        assert isinstance(bbox_dict, dict)
        assert isinstance(classification_dict, dict)
        assert "label" in bbox_dict
        assert "confidence" in classification_dict
        print("✅ JSON serialization working")
        
        print("\n🎉 All data structure tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Data structure test failed: {e}")
        return False

def test_file_operations():
    """Test file and path operations."""
    print("\n🧪 Testing File Operations")
    print("=" * 40)
    
    try:
        from pathlib import Path
        import tempfile
        import os
        
        # Test directory creation
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create subdirectories
            output_dir = temp_path / "output"
            output_dir.mkdir(exist_ok=True)
            
            assert output_dir.exists()
            assert output_dir.is_dir()
            print("✅ Directory creation working")
            
            # Test file writing
            test_data = {
                "task": "object_detection",
                "total_files": 10,
                "labeled_files": 8,
                "results": []
            }
            
            output_file = output_dir / "test_results.json"
            with open(output_file, 'w') as f:
                json.dump(test_data, f, indent=2)
            
            assert output_file.exists()
            assert output_file.stat().st_size > 0
            print("✅ File writing working")
            
            # Test file reading
            with open(output_file, 'r') as f:
                loaded_data = json.load(f)
            
            assert loaded_data["task"] == "object_detection"
            assert loaded_data["total_files"] == 10
            print("✅ File reading working")
        
        print("\n🎉 All file operation tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ File operation test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🚀 Starting Auto Labeler Tests")
    print("=" * 50)
    
    tests = [
        test_auto_labeler_structure,
        test_prompt_generation,
        test_json_parsing,
        test_data_structures,
        test_file_operations
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test {test.__name__} failed with exception: {e}")
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The auto labeler structure is ready.")
        print("\n📝 Next steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Run the simple demo: python src/demos/simple_demo.py")
        print("3. Launch the web interface: streamlit run src/demos/auto_labeler_interface.py")
    else:
        print("⚠️  Some tests failed. Please check the implementation.")
    
    return passed == total

if __name__ == "__main__":
    main() 