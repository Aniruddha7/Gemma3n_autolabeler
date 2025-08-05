# Data Directory

This directory contains sample data and test files for the Gemma 3n Auto Labeler project.

## Structure

```
data/
├── images/           # Sample images for testing
├── text/            # Sample text files for testing
├── audio/           # Sample audio files (future use)
├── video/           # Sample video files (future use)
├── labeled/         # Output labeled datasets
└── README.md        # This file
```

## Sample Data

### Images
- `sample_images/` - Collection of test images for object detection and classification
- `medical_images/` - Sample medical images for healthcare applications
- `wildlife_images/` - Sample wildlife images for environmental monitoring

### Text
- `sample_texts/` - Text files for sentiment analysis and classification
- `reviews/` - Product and service reviews for sentiment analysis
- `articles/` - News articles for topic classification

### Labeled Datasets
- `output/` - Generated labeled datasets from the auto labeler
- `benchmarks/` - Benchmark datasets for performance evaluation

## Usage

1. **For Testing**: Use sample data to test the auto labeler functionality
2. **For Demos**: Demonstrate the system capabilities with real examples
3. **For Benchmarking**: Evaluate performance against known datasets
4. **For Training**: Use labeled outputs to train downstream models

## Data Formats

### Images
- Supported formats: JPG, PNG, BMP, TIFF
- Recommended size: 224x224 to 1024x1024 pixels
- Color space: RGB

### Text
- Supported formats: TXT, JSON, CSV
- Encoding: UTF-8
- Recommended length: 10-1000 words per file

### Output Formats
- JSON: Structured labeled data
- CSV: Tabular format for analysis
- YOLO: Object detection format
- COCO: Standard computer vision format

## Privacy and Ethics

- All sample data is either synthetic or publicly available
- No personally identifiable information (PII) is included
- Data is used only for demonstration and testing purposes
- Respect copyright and licensing requirements for any external data

## Adding Your Own Data

1. Create appropriate subdirectories
2. Follow the naming conventions
3. Ensure data quality and format compliance
4. Update this README with new data descriptions 