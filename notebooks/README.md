# Jupyter Notebooks

This directory contains Jupyter notebooks for exploring and experimenting with the Gemma 3n Auto Labeler.

## Notebooks Overview

### 1. `01_getting_started.ipynb`
- Introduction to the auto labeler system
- Basic setup and configuration
- First examples with text and image data

### 2. `02_text_analysis.ipynb`
- Deep dive into text labeling capabilities
- Sentiment analysis examples
- Text classification with custom categories
- Emotion detection and analysis

### 3. `03_image_analysis.ipynb`
- Image classification demonstrations
- Object detection with bounding boxes
- Visualization of results
- Performance analysis

### 4. `04_multimodal_examples.ipynb`
- Combining text and image analysis
- Context-aware labeling
- Cross-modal understanding examples

### 5. `05_batch_processing.ipynb`
- Processing large datasets
- Performance optimization
- Error handling and recovery
- Export and analysis of results

### 6. `06_custom_prompts.ipynb`
- Creating custom labeling prompts
- Domain-specific adaptations
- Prompt engineering techniques
- Best practices and tips

### 7. `07_performance_benchmarks.ipynb`
- Accuracy evaluation
- Speed and efficiency analysis
- Comparison with other tools
- Optimization strategies

### 8. `08_real_world_applications.ipynb`
- Healthcare use cases
- Environmental monitoring
- Educational applications
- Crisis response scenarios

## Setup Instructions

1. **Install Jupyter**:
   ```bash
   pip install jupyter notebook
   ```

2. **Start Jupyter**:
   ```bash
   jupyter notebook
   ```

3. **Navigate to this directory** and open the notebooks

## Requirements

- Python 3.8+
- All dependencies from `requirements.txt`
- Jupyter notebook or JupyterLab
- Sample data from the `data/` directory

## Usage Tips

### Running Notebooks
1. Start with `01_getting_started.ipynb`
2. Follow the notebooks in numerical order
3. Execute cells sequentially
4. Modify examples to suit your needs

### Customization
- Update paths to point to your data
- Modify categories for your use case
- Adjust confidence thresholds
- Experiment with different prompts

### Best Practices
- Save your work frequently
- Document your experiments
- Share interesting findings
- Contribute new examples

## Contributing

To add new notebooks:

1. Follow the naming convention: `XX_descriptive_name.ipynb`
2. Include clear documentation and comments
3. Use sample data from the `data/` directory
4. Test thoroughly before committing
5. Update this README with new notebook descriptions

## Troubleshooting

### Common Issues
- **Import errors**: Ensure all dependencies are installed
- **Path issues**: Check that data paths are correct
- **Memory issues**: Use smaller datasets or reduce batch sizes
- **Model loading**: Verify model files are accessible

### Getting Help
- Check the main project documentation
- Review example notebooks
- Consult the troubleshooting guide
- Open an issue for bugs or questions 