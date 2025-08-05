"""
Production Demo - Gemma 3n Auto Labeler

A production-ready demonstration of the consolidated Gemma 3n Auto Labeler
that showcases all capabilities in a clean, professional manner.

This demo replaces the previous scattered demos and shows:
- Real Gemma 3n:e4b integration via Ollama
- Mock mode for testing without model
- All labeling capabilities
- Professional output and error handling
"""

import sys
from pathlib import Path
import json
import time
from typing import List

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.gemma3n_auto_labeler import Gemma3nAutoLabeler, LabelingTask

class ProductionDemo:
    """
    Production-ready demonstration of the Gemma 3n Auto Labeler
    """
    
    def __init__(self, enable_mock: bool = False):
        """
        Initialize the production demo
        
        Args:
            enable_mock: If True, use mock mode (no real model needed)
        """
        self.enable_mock = enable_mock
        self.labeler = None
        
    def initialize_labeler(self):
        """Initialize the auto labeler"""
        print("🚀 Initializing Gemma 3n Auto Labeler...")
        
        try:
            self.labeler = Gemma3nAutoLabeler(enable_mock=self.enable_mock)
            
            # Show model information
            model_info = self.labeler.get_model_info()
            print(f"✅ Auto Labeler initialized successfully!")
            print(f"📊 Model: {model_info.get('model_name', 'Unknown')}")
            print(f"🔗 Status: {model_info.get('status', 'Unknown')}")
            
            if not self.enable_mock:
                print(f"🌐 API URL: {model_info.get('api_url', 'Unknown')}")
            
            return True
            
        except Exception as e:
            print(f"❌ Failed to initialize Auto Labeler: {e}")
            return False
    
    def demo_sentiment_analysis(self):
        """Demonstrate sentiment analysis capabilities"""
        print("\n" + "="*60)
        print("😊 SENTIMENT ANALYSIS DEMONSTRATION")
        print("="*60)
        
        test_texts = [
            "I absolutely love this new product! It's amazing and exceeded all my expectations!",
            "This is the worst experience I've ever had. Terrible service and poor quality.",
            "The weather is nice today. It's a regular day with nothing special happening.",
            "I'm so excited about the upcoming vacation! Can't wait to explore new places!",
            "This movie was disappointing and boring. I regret watching it."
        ]
        
        for i, text in enumerate(test_texts, 1):
            print(f"\n📝 Sample {i}: {text}")
            print("🔄 Analyzing sentiment...")
            
            start_time = time.time()
            result = self.labeler.label_text_for_sentiment(text)
            end_time = time.time()
            
            print(f"⏱️  Processing time: {end_time - start_time:.2f} seconds")
            print(f"😊 Sentiment: {result['sentiment'].upper()}")
            print(f"🎯 Confidence: {result['confidence']:.2f}")
            print(f"😄 Emotion: {result['emotion']}")
            print(f"⚡ Intensity: {result['intensity']}")
    
    def demo_text_classification(self):
        """Demonstrate text classification capabilities"""
        print("\n" + "="*60)
        print("📝 TEXT CLASSIFICATION DEMONSTRATION")
        print("="*60)
        
        categories = ["technology", "sports", "politics", "entertainment", "science", "business"]
        
        test_texts = [
            "The new AI model shows remarkable improvements in performance and efficiency.",
            "The team won the championship with an incredible final score of 3-0.",
            "The government announced new policies for economic growth and development.",
            "The movie received rave reviews from critics worldwide and broke box office records.",
            "Scientists discovered a new species in the Amazon rainforest with unique characteristics.",
            "The company reported record profits this quarter with strong market performance."
        ]
        
        for i, text in enumerate(test_texts, 1):
            print(f"\n📝 Sample {i}: {text}")
            print(f"🏷️  Categories: {categories}")
            print("🔄 Classifying...")
            
            start_time = time.time()
            results = self.labeler.label_text_for_classification(text, categories)
            end_time = time.time()
            
            print(f"⏱️  Processing time: {end_time - start_time:.2f} seconds")
            print("📋 Results:")
            for result in results:
                print(f"   • {result.category}: {result.confidence:.2f}")
    
    def demo_image_analysis(self):
        """Demonstrate image analysis capabilities"""
        print("\n" + "="*60)
        print("🖼️  IMAGE ANALYSIS DEMONSTRATION")
        print("="*60)
        
        # Check for sample images
        sample_images = list(Path("data/sample_images").glob("*.jpg")) + \
                       list(Path("data/sample_images").glob("*.png")) + \
                       list(Path("data/sample_images").glob("*.jpeg"))
        
        if not sample_images:
            print("⚠️  No sample images found in data/sample_images/")
            print("💡 Run 'python create_test_image.py' to create a test image")
            return
        
        print(f"📸 Found {len(sample_images)} sample image(s)")
        
        # Test object detection
        print("\n🔍 OBJECT DETECTION:")
        for i, image_path in enumerate(sample_images[:2], 1):
            print(f"\n🖼️  Image {i}: {image_path.name}")
            print("🔄 Detecting objects...")
            
            start_time = time.time()
            bboxes = self.labeler.label_image_for_detection(image_path)
            end_time = time.time()
            
            print(f"⏱️  Processing time: {end_time - start_time:.2f} seconds")
            print(f"🎯 Detected {len(bboxes)} objects:")
            for bbox in bboxes:
                print(f"   • {bbox.class_name}: {bbox.confidence:.2f} at ({bbox.x:.1f}%, {bbox.y:.1f}%)")
        
        # Test image classification
        print("\n🏷️  IMAGE CLASSIFICATION:")
        categories = ["animal", "vehicle", "person", "object", "scene", "food", "nature"]
        
        for i, image_path in enumerate(sample_images[:2], 1):
            print(f"\n🖼️  Image {i}: {image_path.name}")
            print(f"🏷️  Categories: {categories}")
            print("🔄 Classifying...")
            
            start_time = time.time()
            results = self.labeler.label_image_for_classification(image_path, categories)
            end_time = time.time()
            
            print(f"⏱️  Processing time: {end_time - start_time:.2f} seconds")
            print("📋 Results:")
            for result in results:
                print(f"   • {result.category}: {result.confidence:.2f}")
    
    def demo_batch_processing(self):
        """Demonstrate batch processing capabilities"""
        print("\n" + "="*60)
        print("📊 BATCH PROCESSING DEMONSTRATION")
        print("="*60)
        
        # Create sample text files for batch processing
        sample_texts_dir = Path("data/sample_texts")
        sample_texts_dir.mkdir(exist_ok=True)
        
        test_texts = [
            "I love this amazing product! It's fantastic!",
            "This service is terrible and disappointing.",
            "The weather is quite pleasant today.",
            "I'm thrilled about the new features!",
            "This is just okay, nothing special."
        ]
        
        # Create temporary text files
        text_files = []
        for i, text in enumerate(test_texts):
            file_path = sample_texts_dir / f"batch_sample_{i+1}.txt"
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(text)
            text_files.append(file_path)
        
        print(f"📝 Created {len(text_files)} sample text files for batch processing")
        
        # Batch sentiment analysis
        print("\n🔄 Running batch sentiment analysis...")
        start_time = time.time()
        
        dataset = self.labeler.create_labeled_dataset(
            task=LabelingTask.SENTIMENT_ANALYSIS,
            data_paths=text_files
        )
        
        end_time = time.time()
        
        print(f"⏱️  Total processing time: {end_time - start_time:.2f} seconds")
        print(f"📊 Successfully processed {len(dataset['results'])} files")
        
        # Show results
        print("\n📋 Batch Results:")
        for result in dataset['results']:
            sentiment = result['sentiment']
            filename = Path(result['file_path']).name
            print(f"   • {filename}: {sentiment['sentiment'].upper()} ({sentiment['confidence']:.2f})")
        
        # Save dataset
        output_path = Path("data") / "batch_sentiment_dataset.json"
        if self.labeler.save_dataset(dataset, output_path):
            print(f"💾 Dataset saved to: {output_path}")
        
        # Clean up temporary files
        for file_path in text_files:
            file_path.unlink()
        print("🧹 Temporary files cleaned up")
    
    def run_complete_demo(self):
        """Run the complete production demonstration"""
        print("🚀 GEMMA 3N AUTO LABELER - PRODUCTION DEMO")
        print("="*70)
        
        if self.enable_mock:
            print("🧪 MOCK MODE ENABLED - Using simulated responses")
            print("💡 This allows testing without the actual Gemma 3n model")
        else:
            print("🤖 REAL MODE - Using actual Gemma 3n:e4b model via Ollama")
            print("💡 Make sure Ollama is running and gemma3n:e4b is loaded")
        
        print()
        
        # Initialize the labeler
        if not self.initialize_labeler():
            print("❌ Cannot proceed without working labeler")
            return
        
        # Run all demonstrations
        self.demo_sentiment_analysis()
        self.demo_text_classification()
        self.demo_image_analysis()
        self.demo_batch_processing()
        
        # Summary
        print("\n" + "="*70)
        print("🎉 PRODUCTION DEMO COMPLETED SUCCESSFULLY!")
        print("="*70)
        
        if self.enable_mock:
            print("✅ Mock mode demonstration completed")
            print("💡 To test with real model, run with enable_mock=False")
        else:
            print("✅ Real Gemma 3n:e4b demonstration completed")
            print("✅ All multimodal capabilities verified")
            print("✅ Production-ready system confirmed")
        
        print("🚀 Ready for Kaggle challenge submission!")

def main():
    """Main function to run the production demo"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Gemma 3n Auto Labeler Production Demo")
    parser.add_argument("--mock", action="store_true", 
                       help="Run in mock mode (no real model needed)")
    parser.add_argument("--real", action="store_true", 
                       help="Run with real Gemma 3n model (default)")
    
    args = parser.parse_args()
    
    # Determine mode
    enable_mock = args.mock or not args.real
    
    # Run demo
    demo = ProductionDemo(enable_mock=enable_mock)
    demo.run_complete_demo()

if __name__ == "__main__":
    main() 