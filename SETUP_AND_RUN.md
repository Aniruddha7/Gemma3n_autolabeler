# 🚀 Setup and Run Guide

This guide will help you set up and run the Gemma 3n Auto Labeler project.

## 📋 Prerequisites

- **Python 3.8+** (recommended: Python 3.9 or 3.10)
- **Git** (for cloning the repository)
- **8GB+ RAM** (16GB+ recommended for optimal performance)
- **GPU** (optional but recommended for faster processing)

## 🛠️ Installation

### 1. **Clone the Repository**
```bash
git clone <repository-url>
cd Gemma_3n
```

### 2. **Create Virtual Environment** (Recommended)
```bash
# Using venv (Python 3.3+)
python -m venv gemma3n_env

# Activate virtual environment
# On Windows:
gemma3n_env\Scripts\activate

# On macOS/Linux:
source gemma3n_env/bin/activate
```

### 3. **Install Dependencies**
```bash
pip install -r requirements.txt
```

### 4. **Verify Installation**
```bash
python simple_test.py
```

You should see output like:
```
Testing import...
✅ Import successful!
Testing basic functionality...
✅ Labeler created!
Testing sentiment analysis...
✅ Sentiment: positive, Confidence: 0.95
Testing text classification...
✅ Classification: technology, Confidence: 0.9
Testing object detection...
✅ Detected 2 objects
🎉 All tests passed!
```

## 🎯 Running the Code

### **Option 1: Simple Command-Line Demo** (Recommended for first-time users)

```bash
python src/demos/simple_demo.py
```

This will run a basic demonstration showing:
- Text sentiment analysis
- Text classification
- Model information

### **Option 2: Web Interface** (Interactive GUI)

```bash
streamlit run src/demos/auto_labeler_interface.py
```

This launches a web interface where you can:
- Upload images for object detection
- Classify images with custom categories
- Analyze text sentiment
- Process batch datasets
- Visualize results

### **Option 3: Jupyter Notebooks** (For exploration)

```bash
jupyter notebook
```

Then navigate to the `notebooks/` directory and open:
- `01_getting_started.ipynb` - Basic introduction
- `02_text_analysis.ipynb` - Text labeling examples
- `03_image_analysis.ipynb` - Image analysis examples

### **Option 4: Run Tests**

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/unit/test_auto_labeler_simple.py
```

## 📝 Usage Examples

### **1. Basic Text Sentiment Analysis**

```python
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))

from models.auto_labeler_simple import SimpleAutoLabeler

# Initialize the labeler
labeler = SimpleAutoLabeler()

# Analyze sentiment
text = "I absolutely love this product! It's amazing!"
result = labeler.label_text_for_sentiment(text, include_emotion=True)

print(f"Sentiment: {result['sentiment']}")
print(f"Confidence: {result['confidence']:.3f}")
print(f"Emotion: {result.get('primary_emotion', 'N/A')}")
```

### **2. Text Classification**

```python
# Classify text into topics
text = "The latest developments in artificial intelligence are revolutionary."
categories = ["technology", "politics", "sports", "entertainment"]

result = labeler.label_text_for_classification(text, categories, "topic")
print(f"Topic: {result.label}")
print(f"Confidence: {result.confidence:.3f}")
```

### **3. Object Detection** (Mock)

```python
# Detect objects in an image
image_path = "path/to/your/image.jpg"
bboxes = labeler.label_image_for_detection(image_path, confidence_threshold=0.5)

for bbox in bboxes:
    print(f"Object: {bbox.label}")
    print(f"Confidence: {bbox.confidence:.3f}")
    print(f"Location: ({bbox.x_min:.2f}, {bbox.y_min:.2f}) to ({bbox.x_max:.2f}, {bbox.y_max:.2f})")
```

### **4. Batch Processing**

```python
from models.auto_labeler_simple import LabelingTask

# Process multiple text files
data_path = "data/sample_texts"
output_path = "data/labeled"

results = labeler.create_labeled_dataset(
    data_path,
    LabelingTask.SENTIMENT_ANALYSIS,
    output_path
)

print(f"Processed {results['labeled_files']} out of {results['total_files']} files")
```

## 🌐 Web Interface Features

When you run the Streamlit interface, you'll have access to:

### **Dashboard**
- Overview of capabilities
- Model information
- Performance metrics

### **Object Detection**
- Upload images
- Adjust confidence thresholds
- View bounding boxes
- Export results

### **Image Classification**
- Single and multi-label classification
- Custom category definitions
- Confidence visualization

### **Sentiment Analysis**
- Text input or file upload
- Emotion detection
- Sentiment visualization

### **Batch Processing**
- Process multiple files
- Progress tracking
- Error handling
- Export capabilities

## 🔧 Configuration

### **Model Settings**
```python
# Initialize with custom settings
labeler = SimpleAutoLabeler(
    model_name="google/gemma-3n-2b",  # Model variant
    device="auto"  # auto, cpu, cuda, mps
)
```

### **Processing Parameters**
```python
# Custom confidence thresholds
bboxes = labeler.label_image_for_detection(
    image_path, 
    confidence_threshold=0.7  # Higher threshold = fewer detections
)

# Custom categories
result = labeler.label_image_for_classification(
    image_path,
    categories=["dog", "cat", "bird", "car"],
    multi_label=True  # Allow multiple labels per image
)
```

## 🐛 Troubleshooting

### **Common Issues**

1. **Import Errors**
   ```bash
   # Make sure you're in the project directory
   cd Gemma_3n
   
   # Check Python path
   python -c "import sys; print(sys.path)"
   ```

2. **Missing Dependencies**
   ```bash
   # Reinstall requirements
   pip install -r requirements.txt --force-reinstall
   ```

3. **Memory Issues**
   ```python
   # Use smaller batch sizes
   results = labeler.create_labeled_dataset(
       data_path, task, output_path,
       batch_size=10  # Process fewer files at once
   )
   ```

4. **Path Issues**
   ```python
   # Use absolute paths
   from pathlib import Path
   data_path = Path(__file__).parent / "data" / "sample_texts"
   ```

### **Getting Help**

- Check the `docs/` directory for detailed documentation
- Review example notebooks in `notebooks/`
- Run tests to verify functionality: `pytest`
- Check logs for error messages

## 🚀 Next Steps

1. **Explore the Web Interface**: Start with the Streamlit demo
2. **Try Sample Data**: Use files in `data/sample_texts/`
3. **Run Notebooks**: Follow the Jupyter notebook tutorials
4. **Customize Prompts**: Modify labeling prompts for your domain
5. **Add Your Data**: Place your data in the `data/` directory
6. **Deploy**: Set up for production use

## 📊 Performance Tips

- **Use GPU**: Install CUDA for faster processing
- **Batch Processing**: Process multiple files together
- **Optimize Images**: Resize large images before processing
- **Memory Management**: Close unused applications
- **Caching**: Results are cached for repeated queries

## 🔒 Privacy and Security

- **Offline Processing**: All processing happens locally
- **No Data Upload**: Your data never leaves your machine
- **Secure**: No internet connection required
- **Private**: No data collection or tracking

---

**Ready to start?** Run `python src/demos/simple_demo.py` to see the system in action! 