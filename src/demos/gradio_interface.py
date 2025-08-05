"""
Gradio Web Interface for Gemma 3n Auto Labeler

A simple, reliable web interface using Gradio for demonstrating the auto labeling capabilities.
"""

import sys
from pathlib import Path
import gradio as gr
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.gemma3n_auto_labeler import Gemma3nAutoLabeler, LabelingTask

# Initialize the labeler
labeler = Gemma3nAutoLabeler(enable_mock=True)

def analyze_sentiment(text, include_emotion=True):
    """Analyze sentiment of input text."""
    if not text.strip():
        return "Please enter some text to analyze."
    
    try:
        result = labeler.label_text_for_sentiment(text, include_emotion=include_emotion)
        
        output = f"""
## Sentiment Analysis Results

**Text:** {text}

**Sentiment:** {result.get('sentiment', 'unknown').title()}
**Confidence:** {result.get('confidence', 0):.3f}
"""
        
        if include_emotion and 'primary_emotion' in result:
            output += f"**Primary Emotion:** {result['primary_emotion'].title()}\n"
        
        return output
    except Exception as e:
        return f"Error analyzing sentiment: {str(e)}"

def classify_text(text, categories_str, task_type="topic"):
    """Classify text into categories."""
    if not text.strip():
        return "Please enter some text to classify."
    
    if not categories_str.strip():
        return "Please enter categories (comma-separated)."
    
    try:
        categories = [cat.strip() for cat in categories_str.split(',') if cat.strip()]
        result = labeler.label_text_for_classification(text, categories, task_type)
        
        output = f"""
## Text Classification Results

**Text:** {text}
**Categories:** {', '.join(categories)}
**Task Type:** {task_type.title()}

**Classification:** {result.label.title()}
**Confidence:** {result.confidence:.3f}
"""
        
        if result.alternatives:
            alt_text = ', '.join([f"{alt[0]} ({alt[1]:.3f})" for alt in result.alternatives[:3]])
            output += f"**Alternative Classifications:** {alt_text}\n"
        
        return output
    except Exception as e:
        return f"Error classifying text: {str(e)}"

def detect_objects(image, confidence_threshold=0.5):
    """Detect objects in uploaded image."""
    if image is None:
        return "Please upload an image for object detection."
    
    try:
        # Save the uploaded image temporarily
        temp_path = "temp_image.jpg"
        image.save(temp_path)
        
        bboxes = labeler.label_image_for_detection(temp_path, confidence_threshold)
        
        if not bboxes:
            return "No objects detected in the image."
        
        output = f"""
## Object Detection Results

**Confidence Threshold:** {confidence_threshold}
**Objects Detected:** {len(bboxes)}

"""
        
        for i, bbox in enumerate(bboxes, 1):
            output += f"""
**Object {i}:**
- **Label:** {bbox.label}
- **Confidence:** {bbox.confidence:.3f}
- **Location:** ({bbox.x_min:.2f}, {bbox.y_min:.2f}) to ({bbox.x_max:.2f}, {bbox.y_max:.2f})
"""
        
        return output
    except Exception as e:
        return f"Error detecting objects: {str(e)}"

def get_model_info():
    """Get model information."""
    try:
        info = labeler.get_model_info()
        return f"""
## Model Information

**Model Name:** {info['model_name']}
**Device:** {info['device']}
**Parameters:** {info['parameters']:,}
**Status:** Ready for inference
"""
    except Exception as e:
        return f"Error getting model info: {str(e)}"

# Create the Gradio interface
with gr.Blocks(title="Gemma 3n Auto Labeler", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚀 Gemma 3n Auto Labeler")
    gr.Markdown("### Multimodal AI-powered automatic data labeling system")
    
    with gr.Tabs():
        # Tab 1: Sentiment Analysis
        with gr.TabItem("📝 Sentiment Analysis"):
            gr.Markdown("### Analyze the sentiment and emotion of text")
            
            with gr.Row():
                with gr.Column():
                    sentiment_input = gr.Textbox(
                        label="Enter text to analyze",
                        placeholder="I absolutely love this product! It's amazing...",
                        lines=3
                    )
                    emotion_checkbox = gr.Checkbox(
                        label="Include emotion analysis",
                        value=True
                    )
                    sentiment_button = gr.Button("Analyze Sentiment", variant="primary")
                
                with gr.Column():
                    sentiment_output = gr.Markdown(label="Results")
            
            sentiment_button.click(
                analyze_sentiment,
                inputs=[sentiment_input, emotion_checkbox],
                outputs=sentiment_output
            )
        
        # Tab 2: Text Classification
        with gr.TabItem("📄 Text Classification"):
            gr.Markdown("### Classify text into custom categories")
            
            with gr.Row():
                with gr.Column():
                    classify_input = gr.Textbox(
                        label="Enter text to classify",
                        placeholder="The latest developments in artificial intelligence...",
                        lines=3
                    )
                    categories_input = gr.Textbox(
                        label="Categories (comma-separated)",
                        placeholder="technology, politics, sports, entertainment",
                        value="technology, politics, sports, entertainment, science, business"
                    )
                    task_type = gr.Dropdown(
                        label="Task Type",
                        choices=["topic", "intent", "category"],
                        value="topic"
                    )
                    classify_button = gr.Button("Classify Text", variant="primary")
                
                with gr.Column():
                    classify_output = gr.Markdown(label="Results")
            
            classify_button.click(
                classify_text,
                inputs=[classify_input, categories_input, task_type],
                outputs=classify_output
            )
        
        # Tab 3: Object Detection
        with gr.TabItem("🖼️ Object Detection"):
            gr.Markdown("### Detect objects in images")
            
            with gr.Row():
                with gr.Column():
                    image_input = gr.Image(
                        label="Upload an image",
                        type="pil"
                    )
                    confidence_slider = gr.Slider(
                        label="Confidence Threshold",
                        minimum=0.1,
                        maximum=0.9,
                        value=0.5,
                        step=0.1
                    )
                    detect_button = gr.Button("Detect Objects", variant="primary")
                
                with gr.Column():
                    detect_output = gr.Markdown(label="Results")
            
            detect_button.click(
                detect_objects,
                inputs=[image_input, confidence_slider],
                outputs=detect_output
            )
        
        # Tab 4: Model Info
        with gr.TabItem("ℹ️ Model Information"):
            gr.Markdown("### System and model information")
            
            info_button = gr.Button("Get Model Info", variant="secondary")
            info_output = gr.Markdown(label="Model Information")
            
            info_button.click(
                get_model_info,
                inputs=[],
                outputs=info_output
            )
    
    # Footer
    gr.Markdown("---")
    gr.Markdown("""
    ### About this system
    
    This is a demonstration of the **Gemma 3n Auto Labeler** - an AI-powered system for automatic data labeling.
    
    **Features:**
    - 📝 **Text Sentiment Analysis** with emotion detection
    - 📄 **Text Classification** with custom categories
    - 🖼️ **Object Detection** in images
    - 🔒 **Privacy-first** - all processing happens locally
    - ⚡ **Fast and efficient** - optimized for on-device use
    
    **Built for the Google Gemma 3n Impact Challenge**
    """)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=8501,
        share=False,
        show_error=True
    ) 