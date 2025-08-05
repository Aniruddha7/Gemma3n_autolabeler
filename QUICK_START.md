# 🚀 Quick Start Guide - Gemma 3n Auto Labeler

## ✅ **Working Demo Options**

### **1. 🖥️ Command Line Demo** (Easiest - Always Works)
```bash
python run_demo.py
```
**What you'll see:** Text sentiment analysis, classification, and model info

### **2. 🌐 Gradio Web Interface** (Recommended - Most Reliable)
```bash
python src/demos/gradio_interface.py
```
**What you'll see:** Interactive web interface with tabs for:
- 📝 Sentiment Analysis
- 📄 Text Classification  
- 🖼️ Object Detection
- ℹ️ Model Information

### **3. 🌐 Streamlit Web Interface** (Alternative)
```bash
streamlit run src/demos/auto_labeler_interface.py
```
**What you'll see:** Full-featured web dashboard

### **4. 🧪 Test Script**
```bash
python simple_test.py
```
**What you'll see:** Basic functionality verification

## 🛠️ **Setup (One-time)**

### **Install Dependencies**
```bash
pip install -r requirements.txt
```

### **Verify Installation**
```bash
python simple_test.py
```
Should show: `🎉 All tests passed!`

## 🎯 **For Your Kaggle Challenge Video**

### **Recommended Demo Flow:**

1. **Start with Command Line:**
   ```bash
   python run_demo.py
   ```
   - Shows immediate results
   - Demonstrates core functionality
   - Professional output format

2. **Show Web Interface:**
   ```bash
   python src/demos/gradio_interface.py
   ```
   - Interactive demonstration
   - Upload images for object detection
   - Real-time sentiment analysis
   - Professional UI

3. **Use Sample Data:**
   - Text files in `data/sample_texts/`
   - Upload images for object detection
   - Show batch processing capabilities

## 📊 **Demo Features to Highlight**

### **Text Analysis:**
- ✅ Sentiment analysis with confidence scores
- ✅ Emotion detection (joy, sadness, anger, etc.)
- ✅ Text classification with custom categories
- ✅ Alternative classifications with probabilities

### **Image Analysis:**
- ✅ Object detection with bounding boxes
- ✅ Confidence threshold adjustment
- ✅ Multiple object detection
- ✅ Location coordinates

### **System Features:**
- ✅ Privacy-first (offline processing)
- ✅ Fast inference
- ✅ Multimodal capabilities
- ✅ Professional output formatting

## 🔧 **Troubleshooting**

### **If Streamlit doesn't work:**
```bash
pip install streamlit --upgrade
```

### **If Gradio doesn't work:**
```bash
pip install gradio --upgrade
```

### **If imports fail:**
```bash
# Make sure you're in the project root
cd E:\Gemma_3n
python run_demo.py
```

## 🎬 **Video Demo Script Ideas**

### **Opening (30 seconds):**
- "Today I'm demonstrating the Gemma 3n Auto Labeler - an AI-powered system for automatic data labeling"
- Run `python run_demo.py` to show immediate results

### **Main Demo (2 minutes):**
- Show web interface: `python src/demos/gradio_interface.py`
- Demonstrate sentiment analysis with customer reviews
- Show text classification with news articles
- Upload images for object detection
- Highlight privacy and offline capabilities

### **Impact (30 seconds):**
- "This system can save hours of manual labeling work"
- "Perfect for training machine learning models"
- "Works offline for privacy-sensitive applications"

## 📁 **Project Structure**
```
Gemma_3n/
├── run_demo.py              # 🎯 Start here!
├── simple_test.py           # Quick test
├── src/
│   ├── demos/
│   │   ├── simple_demo.py   # Command line demo
│   │   ├── gradio_interface.py  # 🌐 Web interface
│   │   └── auto_labeler_interface.py  # Streamlit interface
│   └── models/
│       └── auto_labeler_simple.py  # Core functionality
└── data/
    └── sample_texts/        # Sample data for demos
```

## 🚀 **Ready to Go!**

**Start with:** `python run_demo.py`

**Then try:** `python src/demos/gradio_interface.py`

**For your video:** Use both to show command-line and web interface capabilities!

---

**🎯 Perfect for your Kaggle challenge submission!** 