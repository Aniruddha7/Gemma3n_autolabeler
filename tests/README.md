# Test Suite

This directory contains comprehensive tests for the Gemma 3n Auto Labeler project.

## Test Structure

```
tests/
├── unit/             # Unit tests for individual components
├── integration/      # Integration tests for system components
├── performance/      # Performance and benchmark tests
├── data/            # Test data and fixtures
├── conftest.py      # Pytest configuration and fixtures
└── README.md        # This file
```

## Test Categories

### Unit Tests (`unit/`)
- **test_auto_labeler.py**: Core AutoLabeler class functionality
- **test_data_structures.py**: BoundingBox, ClassificationResult, etc.
- **test_prompts.py**: Prompt generation and formatting
- **test_utils.py**: Utility functions and helpers
- **test_processors.py**: Image, audio, and video processors

### Integration Tests (`integration/`)
- **test_multimodal_integration.py**: End-to-end multimodal processing
- **test_batch_processing.py**: Batch dataset creation workflows
- **test_web_interface.py**: Streamlit interface functionality
- **test_api_endpoints.py**: API endpoint testing (if applicable)

### Performance Tests (`performance/`)
- **test_speed.py**: Processing speed benchmarks
- **test_memory.py**: Memory usage analysis
- **test_scalability.py**: Scaling with dataset size
- **test_accuracy.py**: Accuracy validation against benchmarks

## Running Tests

### Prerequisites
```bash
# Install test dependencies
pip install pytest pytest-cov pytest-mock

# Install the project in development mode
pip install -e .
```

### Basic Test Execution
```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/unit/test_auto_labeler.py

# Run tests with verbose output
pytest -v

# Run tests and generate HTML coverage report
pytest --cov=src --cov-report=html
```

### Test Categories
```bash
# Run only unit tests
pytest tests/unit/

# Run only integration tests
pytest tests/integration/

# Run only performance tests
pytest tests/performance/

# Run tests matching a pattern
pytest -k "test_sentiment"
```

## Test Data

### Sample Data (`data/`)
- **images/**: Test images for object detection and classification
- **text/**: Sample text files for sentiment analysis
- **audio/**: Test audio files (future use)
- **video/**: Test video files (future use)
- **expected_results/**: Expected outputs for validation

### Fixtures (`conftest.py`)
- **sample_images()**: Provides test images
- **sample_texts()**: Provides test text data
- **mock_labeler()**: Mock AutoLabeler for testing
- **temp_data_dir()**: Temporary directory for test outputs

## Writing Tests

### Test Naming Convention
```python
def test_function_name_should_do_something():
    """Test description explaining what is being tested."""
    # Test implementation
```

### Test Structure
```python
def test_sentiment_analysis():
    """Test sentiment analysis functionality."""
    # Arrange
    labeler = SimpleAutoLabeler()
    text = "I love this product!"
    
    # Act
    result = labeler.label_text_for_sentiment(text)
    
    # Assert
    assert result["sentiment"] == "positive"
    assert result["confidence"] > 0.8
```

### Mocking External Dependencies
```python
@patch('models.gemma3n_multimodal.Gemma3nMultimodal')
def test_model_integration(mock_model):
    """Test integration with Gemma 3n model."""
    mock_model.return_value.generate_response.return_value = '{"sentiment": "positive"}'
    
    labeler = AutoLabeler()
    result = labeler.label_text_for_sentiment("test")
    
    assert result["sentiment"] == "positive"
```

## Test Coverage

### Coverage Goals
- **Unit Tests**: 90%+ coverage for core functionality
- **Integration Tests**: 80%+ coverage for workflows
- **Performance Tests**: Benchmark all critical paths
- **Edge Cases**: Test error conditions and boundary cases

### Coverage Reports
```bash
# Generate coverage report
pytest --cov=src --cov-report=html --cov-report=term

# View coverage in browser
open htmlcov/index.html
```

## Continuous Integration

### GitHub Actions
```yaml
# .github/workflows/test.yml
name: Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Set up Python
        uses: actions/setup-python@v2
        with:
          python-version: 3.8
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Run tests
        run: pytest --cov=src
```

### Pre-commit Hooks
```yaml
# .pre-commit-config.yaml
repos:
  - repo: local
    hooks:
      - id: pytest
        name: pytest
        entry: pytest
        language: system
        pass_filenames: false
```

## Performance Testing

### Benchmark Tests
```python
def test_processing_speed(benchmark):
    """Benchmark processing speed."""
    labeler = SimpleAutoLabeler()
    
    def process_text():
        return labeler.label_text_for_sentiment("Test text")
    
    result = benchmark(process_text)
    assert result["sentiment"] == "neutral"
```

### Memory Profiling
```python
def test_memory_usage():
    """Test memory usage during processing."""
    import psutil
    import os
    
    process = psutil.Process(os.getpid())
    initial_memory = process.memory_info().rss
    
    labeler = SimpleAutoLabeler()
    # Process large dataset
    
    final_memory = process.memory_info().rss
    memory_increase = final_memory - initial_memory
    
    assert memory_increase < 100 * 1024 * 1024  # Less than 100MB
```

## Test Utilities

### Custom Assertions
```python
def assert_bounding_box_valid(bbox):
    """Assert that bounding box coordinates are valid."""
    assert 0 <= bbox.x_min <= bbox.x_max <= 1
    assert 0 <= bbox.y_min <= bbox.y_max <= 1
    assert bbox.confidence >= 0 and bbox.confidence <= 1
    assert len(bbox.label) > 0
```

### Test Data Generators
```python
def generate_test_images(count=5):
    """Generate test images for testing."""
    images = []
    for i in range(count):
        # Create synthetic test images
        img = Image.new('RGB', (224, 224), color=(i * 50, i * 50, i * 50))
        images.append(img)
    return images
```

## Troubleshooting

### Common Test Issues
- **Import errors**: Check Python path and package installation
- **Missing dependencies**: Install test requirements
- **Path issues**: Use relative paths or fixtures
- **Mock issues**: Ensure proper mocking of external dependencies

### Debugging Tests
```bash
# Run tests with debug output
pytest -s -v

# Run single test with debugger
pytest -s --pdb tests/unit/test_auto_labeler.py::test_specific_function

# Run tests with detailed logging
pytest --log-cli-level=DEBUG
```

## Contributing Tests

### Adding New Tests
1. Follow the existing naming conventions
2. Include comprehensive docstrings
3. Test both success and failure cases
4. Use appropriate fixtures and mocks
5. Ensure tests are fast and reliable

### Test Review Process
1. Code review for test logic
2. Coverage analysis
3. Performance impact assessment
4. Integration with CI/CD pipeline

### Best Practices
- Write tests before implementing features (TDD)
- Keep tests independent and isolated
- Use descriptive test names
- Test edge cases and error conditions
- Maintain test data and fixtures 