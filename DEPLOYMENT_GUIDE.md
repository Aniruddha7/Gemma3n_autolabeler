# 🚀 Deployment Guide - Gemma 3n Auto Labeler

This guide provides step-by-step instructions for deploying the Gemma 3n Auto Labeler to various platforms, with a focus on Hugging Face Spaces.

## 📋 Table of Contents

1. [Hugging Face Spaces Deployment](#hugging-face-spaces-deployment)
2. [Local Docker Deployment](#local-docker-deployment)
3. [Cloud Platform Deployment](#cloud-platform-deployment)
4. [Environment Configuration](#environment-configuration)
5. [Troubleshooting](#troubleshooting)

## 🌐 Hugging Face Spaces Deployment

### Prerequisites
- Hugging Face account
- Git repository with the project code
- Ollama access (for model serving)

### Step 1: Prepare Your Repository

1. **Ensure your repository structure is correct:**
   ```
   your-repo/
   ├── app.py
   ├── Dockerfile
   ├── requirements.txt
   ├── src/
   ├── static/
   └── README.md
   ```

2. **Create a `.gitignore` file:**
   ```bash
   # .gitignore
   __pycache__/
   *.pyc
   .env
   uploads/
   temp/
   output/
   logs/
   .DS_Store
   ```

### Step 2: Create Hugging Face Space

1. **Go to [Hugging Face Spaces](https://huggingface.co/spaces)**
2. **Click "Create new Space"**
3. **Configure the Space:**
   - **Owner**: Your username
   - **Space name**: `gemma3n-auto-labeler`
   - **License**: MIT
   - **SDK**: Docker
   - **Visibility**: Public or Private

### Step 3: Configure Environment Variables

In your Space settings, add these environment variables:

```bash
# Model Configuration
MODEL_NAME=gemma3n:e4b
ENABLE_MOCK=false
OLLAMA_URL=http://localhost:11434
TIMEOUT=120

# API Configuration
HOST=0.0.0.0
PORT=7860
CORS_ORIGINS=*

# Processing Configuration
BATCH_SIZE=10
MAX_WORKERS=4
PREPROCESSING_ENABLED=true

# Optional: External API Keys
UNSPLASH_ACCESS_KEY=your_unsplash_key
NEWS_API_KEY=your_news_api_key
GOOGLE_API_KEY=your_google_api_key
```

### Step 4: Update Dockerfile for Spaces

Create a `Dockerfile` optimized for Hugging Face Spaces:

```dockerfile
# Dockerfile for Hugging Face Spaces
FROM python:3.11-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV DEBIAN_FRONTEND=noninteractive

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgcc-s1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p uploads temp output logs static

# Set permissions
RUN chmod +x app.py

# Expose port (Hugging Face Spaces uses 7860)
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

# Run the application
CMD ["python", "app.py"]
```

### Step 5: Update app.py for Spaces

Modify your `app.py` to work with Hugging Face Spaces:

```python
# Add this at the top of app.py
import os

# Update the port configuration
if __name__ == "__main__":
    port = int(os.getenv("PORT", 7860))  # Spaces uses 7860
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=port,
        reload=False,  # Disable reload in production
        log_level="info"
    )
```

### Step 6: Deploy

1. **Push your code to the Space repository:**
   ```bash
   git clone https://huggingface.co/spaces/YOUR_USERNAME/gemma3n-auto-labeler
   cd gemma3n-auto-labeler
   # Copy your project files here
   git add .
   git commit -m "Initial deployment"
   git push
   ```

2. **Monitor the build process** in the Spaces interface

3. **Access your application** at: `https://YOUR_USERNAME-gemma3n-auto-labeler.hf.space`

## 🐳 Local Docker Deployment

### Quick Start

```bash
# Clone the repository
git clone <your-repo-url>
cd Gemma_3n

# Build and run with Docker Compose
docker-compose up -d

# Access the application
open http://localhost:8000
```

### Manual Docker Build

```bash
# Build the image
docker build -t gemma3n-auto-labeler .

# Run the container
docker run -p 8000:8000 \
  -e MODEL_NAME=gemma3n:e4b \
  -e ENABLE_MOCK=false \
  -e OLLAMA_URL=http://host.docker.internal:11434 \
  gemma3n-auto-labeler
```

## ☁️ Cloud Platform Deployment

### AWS ECS/Fargate

1. **Create ECR repository:**
   ```bash
   aws ecr create-repository --repository-name gemma3n-auto-labeler
   ```

2. **Build and push image:**
   ```bash
   aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin YOUR_ACCOUNT.dkr.ecr.us-east-1.amazonaws.com
   docker build -t gemma3n-auto-labeler .
   docker tag gemma3n-auto-labeler:latest YOUR_ACCOUNT.dkr.ecr.us-east-1.amazonaws.com/gemma3n-auto-labeler:latest
   docker push YOUR_ACCOUNT.dkr.ecr.us-east-1.amazonaws.com/gemma3n-auto-labeler:latest
   ```

3. **Deploy to ECS** using the AWS Console or CLI

### Google Cloud Run

1. **Build and push to Google Container Registry:**
   ```bash
   gcloud builds submit --tag gcr.io/YOUR_PROJECT/gemma3n-auto-labeler
   ```

2. **Deploy to Cloud Run:**
   ```bash
   gcloud run deploy gemma3n-auto-labeler \
     --image gcr.io/YOUR_PROJECT/gemma3n-auto-labeler \
     --platform managed \
     --region us-central1 \
     --allow-unauthenticated \
     --set-env-vars MODEL_NAME=gemma3n:e4b
   ```

### Azure Container Instances

1. **Build and push to Azure Container Registry:**
   ```bash
   az acr build --registry YOUR_REGISTRY --image gemma3n-auto-labeler .
   ```

2. **Deploy to Container Instances:**
   ```bash
   az container create \
     --resource-group YOUR_RESOURCE_GROUP \
     --name gemma3n-auto-labeler \
     --image YOUR_REGISTRY.azurecr.io/gemma3n-auto-labeler:latest \
     --ports 8000 \
     --environment-variables MODEL_NAME=gemma3n:e4b
   ```

## ⚙️ Environment Configuration

### Required Environment Variables

```bash
# Model Configuration
MODEL_NAME=gemma3n:e4b                    # Model to use
ENABLE_MOCK=false                         # Enable mock mode for testing
OLLAMA_URL=http://localhost:11434         # Ollama server URL
TIMEOUT=120                               # Request timeout in seconds

# API Configuration
HOST=0.0.0.0                              # Host to bind to
PORT=8000                                 # Port to run on
CORS_ORIGINS=*                            # CORS origins

# Processing Configuration
BATCH_SIZE=10                             # Batch processing size
MAX_WORKERS=4                             # Maximum worker threads
PREPROCESSING_ENABLED=true                # Enable data preprocessing

# File Handling
UPLOAD_DIR=uploads                        # Upload directory
TEMP_DIR=temp                             # Temporary files directory
OUTPUT_DIR=output                         # Output directory
MAX_FILE_SIZE=104857600                   # Max file size (100MB)

# Web Scraping
SCRAPING_ENABLED=true                     # Enable web scraping
MAX_SCRAPING_RESULTS=10                   # Max scraping results
SCRAPING_DELAY=1.0                        # Delay between requests

# Security
API_KEY_REQUIRED=false                    # Require API key
RATE_LIMIT_ENABLED=true                   # Enable rate limiting
MAX_REQUESTS_PER_MINUTE=60                # Rate limit

# External APIs (Optional)
UNSPLASH_ACCESS_KEY=                      # Unsplash API key
NEWS_API_KEY=                             # News API key
GOOGLE_API_KEY=                           # Google API key

# Features
SEGMENTATION_ENABLED=true                 # Enable segmentation
KEYPOINT_DETECTION_ENABLED=true           # Enable keypoint detection
POLYGON_ANNOTATION_ENABLED=true           # Enable polygon annotation
MULTIMODAL_LINKING_ENABLED=true           # Enable multimodal linking

# Performance
ENABLE_CACHING=true                       # Enable caching
ENABLE_COMPRESSION=true                   # Enable compression
ENABLE_ASYNC=true                         # Enable async processing

# Monitoring
ENABLE_METRICS=true                       # Enable metrics
ENABLE_HEALTH_CHECKS=true                 # Enable health checks
LOG_REQUESTS=true                         # Log all requests
```

### Configuration File

Create a `config.json` file for local development:

```json
{
    "model_name": "gemma3n:e4b",
    "enable_mock": false,
    "ollama_url": "http://localhost:11434",
    "timeout": 120,
    "host": "0.0.0.0",
    "port": 8000,
    "cors_origins": ["*"],
    "batch_size": 10,
    "max_workers": 4,
    "preprocessing_enabled": true,
    "segmentation_enabled": true,
    "keypoint_detection_enabled": true,
    "polygon_annotation_enabled": true,
    "multimodal_linking_enabled": true
}
```

## 🔧 Troubleshooting

### Common Issues

#### 1. **Model Loading Issues**

**Problem:** Model fails to load or initialize

**Solutions:**
```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Pull the model if not available
ollama pull gemma3n:e4b

# Check model status
ollama list
```

#### 2. **Port Conflicts**

**Problem:** Port already in use

**Solutions:**
```bash
# Check what's using the port
lsof -i :8000

# Kill the process
kill -9 <PID>

# Or use a different port
export PORT=8001
```

#### 3. **Memory Issues**

**Problem:** Out of memory errors

**Solutions:**
```bash
# Increase Docker memory limit
docker run -m 8g -p 8000:8000 gemma3n-auto-labeler

# Or reduce batch size
export BATCH_SIZE=5
```

#### 4. **Permission Issues**

**Problem:** File permission errors

**Solutions:**
```bash
# Fix directory permissions
chmod -R 755 uploads temp output logs

# Or run as root (not recommended for production)
docker run --user root -p 8000:8000 gemma3n-auto-labeler
```

#### 5. **Network Issues**

**Problem:** Cannot connect to Ollama

**Solutions:**
```bash
# Check if Ollama is accessible
curl http://localhost:11434/health

# Use host networking
docker run --network host gemma3n-auto-labeler

# Or use host.docker.internal (Docker Desktop)
export OLLAMA_URL=http://host.docker.internal:11434
```

### Debug Mode

Enable debug mode for detailed logging:

```bash
export DEBUG=true
export LOG_LEVEL=DEBUG
```

### Health Checks

Test the application health:

```bash
# Check API health
curl http://localhost:8000/health

# Check model info
curl http://localhost:8000/api/model-info

# Test text analysis
curl -X POST http://localhost:8000/api/analyze/text \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello world", "analysis_type": "sentiment"}'
```

### Logs

View application logs:

```bash
# Docker logs
docker logs <container_id>

# Or follow logs
docker logs -f <container_id>

# Application logs
tail -f logs/app.log
```

## 📊 Performance Optimization

### Production Recommendations

1. **Resource Allocation:**
   - **CPU**: 4+ cores
   - **RAM**: 8GB+ (16GB recommended)
   - **Storage**: 20GB+ SSD

2. **Caching:**
   ```bash
   # Enable Redis caching
   export CACHE_ENABLED=true
   export REDIS_URL=redis://localhost:6379
   ```

3. **Load Balancing:**
   - Use multiple instances behind a load balancer
   - Configure health checks
   - Set up auto-scaling

4. **Monitoring:**
   - Enable metrics collection
   - Set up alerting
   - Monitor resource usage

## 🔒 Security Considerations

1. **API Security:**
   ```bash
   # Enable API key authentication
   export API_KEY_REQUIRED=true
   export API_KEY=your-secret-key
   ```

2. **Rate Limiting:**
   ```bash
   # Configure rate limits
   export RATE_LIMIT_ENABLED=true
   export MAX_REQUESTS_PER_MINUTE=60
   ```

3. **CORS Configuration:**
   ```bash
   # Restrict CORS origins
   export CORS_ORIGINS=https://yourdomain.com,https://app.yourdomain.com
   ```

4. **File Upload Security:**
   ```bash
   # Limit file types and sizes
   export MAX_FILE_SIZE=52428800  # 50MB
   export ALLOWED_FILE_TYPES=image/jpeg,image/png,text/plain
   ```

## 📞 Support

For deployment issues:

1. **Check the logs** for error messages
2. **Verify environment variables** are set correctly
3. **Test locally** before deploying
4. **Check platform-specific documentation**

---

**Happy Deploying! 🚀** 