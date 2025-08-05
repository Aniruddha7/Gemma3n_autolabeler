"""
Automatic Data Labeling Web Interface

A Streamlit-based web application for automatically labeling text and image data
using Gemma 3n's multimodal VLM capabilities.
"""

import streamlit as st
import pandas as pd
import json
import tempfile
import os
from pathlib import Path
from typing import List, Dict, Any
import plotly.express as px
import plotly.graph_objects as go

# Add the src directory to the path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.gemma3n_auto_labeler import Gemma3nAutoLabeler, LabelingTask, BoundingBox, ClassificationResult

# Page configuration
st.set_page_config(
    page_title="Gemma 3n Auto Labeler",
    page_icon="🏷️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .result-box {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_auto_labeler():
    """Load the auto labeler with caching."""
    try:
        with st.spinner("Loading Gemma 3n model..."):
            labeler = Gemma3nAutoLabeler(enable_mock=True)
        return labeler
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None

def main():
    """Main application function."""
    
    # Header
    st.markdown('<h1 class="main-header">🏷️ Gemma 3n Auto Labeler</h1>', unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align: center; margin-bottom: 2rem;'>
        <p style='font-size: 1.2rem; color: #666;'>
            Automatic data labeling using Google's Gemma 3n multimodal VLM capabilities
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load the auto labeler
    labeler = load_auto_labeler()
    if labeler is None:
        st.error("Failed to initialize the labeling system. Please check your model setup.")
        return
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a labeling task:",
        [
            "📊 Dashboard",
            "🖼️ Image Object Detection", 
            "🏷️ Image Classification",
            "📝 Text Sentiment Analysis",
            "📄 Text Classification",
            "📁 Batch Processing",
            "📈 Results Analysis"
        ]
    )
    
    # Model info in sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("Model Information")
    model_info = labeler.get_model_info()
    st.sidebar.metric("Model", model_info["model_name"].split("/")[-1])
    st.sidebar.metric("Device", model_info["device"])
    st.sidebar.metric("Parameters", f"{model_info['parameters']:,}")
    
    # Page routing
    if page == "Dashboard":
        show_dashboard(labeler)
    elif page == "Image Object Detection":
        show_object_detection(labeler)
    elif page == "Image Classification":
        show_image_classification(labeler)
    elif page == "Text Sentiment Analysis":
        show_sentiment_analysis(labeler)
    elif page == "Text Classification":
        show_text_classification(labeler)
    elif page == "Batch Processing":
        show_batch_processing(labeler)
    elif page == "Results Analysis":
        show_results_analysis()

def show_dashboard(labeler):
    """Show the main dashboard."""
    st.markdown('<h2 class="sub-header">📊 Auto Labeling Dashboard</h2>', unsafe_allow_html=True)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>🖼️ Image Tasks</h3>
            <p>Object Detection, Classification, Segmentation</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3> Text Tasks</h3>
            <p>Sentiment Analysis, Classification, Topic Modeling</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3> Performance</h3>
            <p>On-device, Privacy-first, Offline-ready</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
            <h3> Multilingual</h3>
            <p>Support for multiple languages</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Features overview
    st.markdown("---")
    st.subheader(" Key Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ** Computer Vision Tasks:**
        - Object detection with bounding boxes
        - Image classification (single/multi-label)
        - Image segmentation
        - Visual question answering
        
        **Natural Language Processing:**
        - Sentiment analysis
        - Text classification
        - Topic modeling
        - Intent recognition
        """)
    
    with col2:
        st.markdown("""
        ** Technical Advantages:**
        - On-device processing (privacy-first)
        - Offline capability
        - Multimodal understanding
        - Real-time performance
        
        ** User Experience:**
        - Interactive web interface
        - Batch processing support
        - Visualization tools
        - Export capabilities
        """)
    
    # Quick start guide
    st.markdown("---")
    st.subheader(" Quick Start")
    
    st.markdown("""
    1. **Choose a task** from the sidebar navigation
    2. **Upload your data** (images or text files)
    3. **Configure parameters** (categories, confidence thresholds)
    4. **Run the labeling** process
    5. **Review and export** results
    """)
    
    # Use cases
    st.markdown("---")
    st.subheader("💡 Use Cases")
    
    use_cases = {
        "Machine Learning": "Prepare training datasets for computer vision and NLP models",
        "Healthcare": "Medical image analysis and patient text classification",
        "Education": "Educational content categorization and analysis",
        "Environmental": "Wildlife monitoring and environmental data labeling",
        "Research": "Academic research data preparation and analysis"
    }
    
    for use_case, description in use_cases.items():
        st.markdown(f"**{use_case}**: {description}")

def show_object_detection(labeler):
    """Show object detection interface."""
    st.markdown('<h2 class="sub-header">🖼️ Image Object Detection</h2>', unsafe_allow_html=True)
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload an image for object detection",
        type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
        help="Upload an image to detect objects and generate bounding boxes"
    )
    
    if uploaded_file is not None:
        # Display the uploaded image
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Original Image")
            image = st.image(uploaded_file, use_column_width=True)
        
        # Configuration
        st.subheader("Configuration")
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1,
            help="Minimum confidence level for object detections"
        )
        
        # Process button
        if st.button("🔍 Detect Objects", type="primary"):
            with st.spinner("Analyzing image for objects..."):
                try:
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name
                    
                    # Perform object detection
                    bboxes = labeler.label_image_for_detection(tmp_path, confidence_threshold)
                    
                    # Clean up temporary file
                    os.unlink(tmp_path)
                    
                    # Display results
                    with col2:
                        st.subheader("Detection Results")
                        
                        if bboxes:
                            # Create visualization
                            vis_image = labeler.visualize_detections(tmp_path, bboxes)
                            st.image(vis_image, use_column_width=True, caption="Detected Objects")
                            
                            # Results table
                            st.subheader("Detected Objects")
                            results_data = []
                            for bbox in bboxes:
                                results_data.append({
                                    "Object": bbox.label,
                                    "Confidence": f"{bbox.confidence:.3f}",
                                    "X_min": f"{bbox.x_min:.3f}",
                                    "Y_min": f"{bbox.y_min:.3f}",
                                    "X_max": f"{bbox.x_max:.3f}",
                                    "Y_max": f"{bbox.y_max:.3f}"
                                })
                            
                            df = pd.DataFrame(results_data)
                            st.dataframe(df, use_container_width=True)
                            
                            # Export results
                            st.subheader("Export Results")
                            results_json = {
                                "image_file": uploaded_file.name,
                                "confidence_threshold": confidence_threshold,
                                "detections": [bbox.to_dict() for bbox in bboxes]
                            }
                            
                            st.download_button(
                                label="📥 Download JSON Results",
                                data=json.dumps(results_json, indent=2),
                                file_name=f"detection_results_{uploaded_file.name}.json",
                                mime="application/json"
                            )
                            
                        else:
                            st.warning("No objects detected above the confidence threshold.")
                            
                except Exception as e:
                    st.error(f"Error during object detection: {e}")

def show_image_classification(labeler):
    """Show image classification interface."""
    st.markdown('<h2 class="sub-header">🏷️ Image Classification</h2>', unsafe_allow_html=True)
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload an image for classification",
        type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
        help="Upload an image to classify it into predefined categories"
    )
    
    if uploaded_file is not None:
        # Display the uploaded image
        st.subheader("Original Image")
        st.image(uploaded_file, use_column_width=True)
        
        # Configuration
        st.subheader("Classification Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Predefined categories
            predefined_categories = {
                "Animals": ["dog", "cat", "bird", "fish", "horse", "cow", "sheep", "pig", "chicken", "duck"],
                "Vehicles": ["car", "truck", "bus", "motorcycle", "bicycle", "airplane", "boat", "train"],
                "Food": ["pizza", "burger", "salad", "soup", "bread", "cake", "fruit", "vegetables"],
                "Objects": ["chair", "table", "lamp", "book", "phone", "computer", "clock", "mirror"]
            }
            
            category_type = st.selectbox(
                "Choose category type:",
                ["Custom", "Animals", "Vehicles", "Food", "Objects"]
            )
            
            if category_type == "Custom":
                categories_input = st.text_area(
                    "Enter categories (one per line):",
                    value="dog\ncat\nbird\ncar\ntree",
                    help="Enter each category on a separate line"
                )
                categories = [cat.strip() for cat in categories_input.split('\n') if cat.strip()]
            else:
                categories = predefined_categories[category_type]
                st.write("Selected categories:", ", ".join(categories))
        
        with col2:
            multi_label = st.checkbox(
                "Multi-label classification",
                help="Allow multiple categories per image"
            )
            
            confidence_threshold = st.slider(
                "Confidence Threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.1
            )
        
        # Process button
        if st.button("🏷️ Classify Image", type="primary"):
            with st.spinner("Classifying image..."):
                try:
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name
                    
                    # Perform classification
                    result = labeler.label_image_for_classification(
                        tmp_path, categories, multi_label
                    )
                    
                    # Clean up temporary file
                    os.unlink(tmp_path)
                    
                    # Display results
                    st.subheader("Classification Results")
                    
                    if multi_label and isinstance(result, list):
                        # Multi-label results
                        results_data = []
                        for classification in result:
                            if classification.confidence >= confidence_threshold:
                                results_data.append({
                                    "Category": classification.label,
                                    "Confidence": f"{classification.confidence:.3f}"
                                })
                        
                        if results_data:
                            df = pd.DataFrame(results_data)
                            st.dataframe(df, use_container_width=True)
                            
                            # Confidence chart
                            fig = px.bar(
                                df, 
                                x="Category", 
                                y="Confidence",
                                title="Classification Confidence Scores"
                            )
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.warning("No classifications above the confidence threshold.")
                    
                    else:
                        # Single-label result
                        if result.confidence >= confidence_threshold:
                            st.markdown(f"""
                            <div class="result-box">
                                <h3>Primary Classification</h3>
                                <p><strong>Category:</strong> {result.label}</p>
                                <p><strong>Confidence:</strong> {result.confidence:.3f}</p>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            if result.alternatives:
                                st.subheader("Alternative Classifications")
                                alt_data = [{"Category": alt[0], "Confidence": alt[1]} for alt in result.alternatives]
                                df = pd.DataFrame(alt_data)
                                st.dataframe(df, use_container_width=True)
                        else:
                            st.warning("Classification confidence below threshold.")
                    
                    # Export results
                    st.subheader("Export Results")
                    results_json = {
                        "image_file": uploaded_file.name,
                        "categories": categories,
                        "multi_label": multi_label,
                        "confidence_threshold": confidence_threshold,
                        "classification": result.to_dict() if not multi_label else [r.to_dict() for r in result]
                    }
                    
                    st.download_button(
                        label="📥 Download JSON Results",
                        data=json.dumps(results_json, indent=2),
                        file_name=f"classification_results_{uploaded_file.name}.json",
                        mime="application/json"
                    )
                    
                except Exception as e:
                    st.error(f"Error during classification: {e}")

def show_sentiment_analysis(labeler):
    """Show sentiment analysis interface."""
    st.markdown('<h2 class="sub-header">📝 Text Sentiment Analysis</h2>', unsafe_allow_html=True)
    
    # Text input
    text_input = st.text_area(
        "Enter text for sentiment analysis:",
        height=150,
        placeholder="Enter your text here...",
        help="Enter the text you want to analyze for sentiment"
    )
    
    # Configuration
    col1, col2 = st.columns(2)
    
    with col1:
        include_emotion = st.checkbox(
            "Include emotion analysis",
            help="Also analyze the emotional content of the text"
        )
    
    with col2:
        # File upload option
        uploaded_file = st.file_uploader(
            "Or upload a text file:",
            type=['txt', 'json', 'csv'],
            help="Upload a text file for sentiment analysis"
        )
    
    # Process button
    if st.button("📊 Analyze Sentiment", type="primary"):
        if text_input or uploaded_file:
            with st.spinner("Analyzing sentiment..."):
                try:
                    if uploaded_file:
                        text_content = uploaded_file.read().decode('utf-8')
                    else:
                        text_content = text_input
                    
                    # Perform sentiment analysis
                    result = labeler.label_text_for_sentiment(text_content, include_emotion)
                    
                    # Display results
                    st.subheader("Sentiment Analysis Results")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown(f"""
                        <div class="result-box">
                            <h3>Sentiment</h3>
                            <p><strong>Sentiment:</strong> {result.get('sentiment', 'unknown').title()}</p>
                            <p><strong>Confidence:</strong> {result.get('confidence', 0):.3f}</p>
                            <p><strong>Intensity:</strong> {result.get('intensity', 'unknown').title()}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        if include_emotion and 'primary_emotion' in result:
                            st.markdown(f"""
                            <div class="result-box">
                                <h3>Emotion</h3>
                                <p><strong>Primary Emotion:</strong> {result['primary_emotion'].title()}</p>
                                <p><strong>Confidence:</strong> {result.get('confidence', 0):.3f}</p>
                                {f"<p><strong>Secondary Emotions:</strong> {', '.join(result.get('secondary_emotions', []))}</p>" if 'secondary_emotions' in result else ""}
                            </div>
                            """, unsafe_allow_html=True)
                    
                    # Sentiment visualization
                    st.subheader("Sentiment Visualization")
                    
                    sentiment_scores = {
                        'positive': 0.0,
                        'negative': 0.0,
                        'neutral': 0.0
                    }
                    
                    sentiment = result.get('sentiment', 'neutral').lower()
                    confidence = result.get('confidence', 0.5)
                    
                    if sentiment in sentiment_scores:
                        sentiment_scores[sentiment] = confidence
                        # Distribute remaining confidence to other sentiments
                        remaining = (1 - confidence) / 2
                        for key in sentiment_scores:
                            if key != sentiment:
                                sentiment_scores[key] = remaining
                    
                    fig = go.Figure(data=[
                        go.Bar(
                            x=list(sentiment_scores.keys()),
                            y=list(sentiment_scores.values()),
                            marker_color=['green', 'red', 'gray']
                        )
                    ])
                    fig.update_layout(
                        title="Sentiment Distribution",
                        yaxis_title="Confidence Score",
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Export results
                    st.subheader("Export Results")
                    st.download_button(
                        label="📥 Download JSON Results",
                        data=json.dumps(result, indent=2),
                        file_name="sentiment_analysis_results.json",
                        mime="application/json"
                    )
                    
                except Exception as e:
                    st.error(f"Error during sentiment analysis: {e}")
        else:
            st.warning("Please enter text or upload a file for analysis.")

def show_text_classification(labeler):
    """Show text classification interface."""
    st.markdown('<h2 class="sub-header">📄 Text Classification</h2>', unsafe_allow_html=True)
    
    # Text input
    text_input = st.text_area(
        "Enter text for classification:",
        height=150,
        placeholder="Enter your text here...",
        help="Enter the text you want to classify"
    )
    
    # Configuration
    col1, col2 = st.columns(2)
    
    with col1:
        task_type = st.selectbox(
            "Classification type:",
            ["topic", "intent"],
            help="Choose between topic classification or intent recognition"
        )
        
        if task_type == "topic":
            predefined_topics = {
                "News": ["politics", "sports", "technology", "entertainment", "business", "health", "science"],
                "Academic": ["computer_science", "biology", "physics", "chemistry", "mathematics", "history", "literature"],
                "Business": ["marketing", "finance", "hr", "operations", "sales", "customer_service"]
            }
            
            topic_category = st.selectbox("Choose topic category:", ["Custom"] + list(predefined_topics.keys()))
            
            if topic_category == "Custom":
                categories_input = st.text_area(
                    "Enter topics (one per line):",
                    value="technology\npolitics\nsports\nentertainment\nbusiness",
                    help="Enter each topic on a separate line"
                )
                categories = [cat.strip() for cat in categories_input.split('\n') if cat.strip()]
            else:
                categories = predefined_topics[topic_category]
                st.write("Selected topics:", ", ".join(categories))
        else:
            categories = ["question", "statement", "command", "request", "complaint", "praise"]
            st.write("Intent categories:", ", ".join(categories))
    
    with col2:
        # File upload option
        uploaded_file = st.file_uploader(
            "Or upload a text file:",
            type=['txt', 'json', 'csv'],
            help="Upload a text file for classification"
        )
    
    # Process button
    if st.button("📄 Classify Text", type="primary"):
        if text_input or uploaded_file:
            with st.spinner("Classifying text..."):
                try:
                    if uploaded_file:
                        text_content = uploaded_file.read().decode('utf-8')
                    else:
                        text_content = text_input
                    
                    # Perform classification
                    result = labeler.label_text_for_classification(
                        text_content, categories, task_type
                    )
                    
                    # Display results
                    st.subheader("Classification Results")
                    
                    st.markdown(f"""
                    <div class="result-box">
                        <h3>Primary Classification</h3>
                        <p><strong>{task_type.title()}:</strong> {result.label.title()}</p>
                        <p><strong>Confidence:</strong> {result.confidence:.3f}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if result.alternatives:
                        st.subheader("Alternative Classifications")
                        alt_data = [{"Category": alt[0], "Confidence": alt[1]} for alt in result.alternatives]
                        df = pd.DataFrame(alt_data)
                        st.dataframe(df, use_container_width=True)
                        
                        # Visualization
                        fig = px.bar(
                            df, 
                            x="Category", 
                            y="Confidence",
                            title=f"{task_type.title()} Classification Confidence"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Export results
                    st.subheader("Export Results")
                    results_json = {
                        "text": text_content,
                        "task_type": task_type,
                        "categories": categories,
                        "classification": result.to_dict()
                    }
                    
                    st.download_button(
                        label="📥 Download JSON Results",
                        data=json.dumps(results_json, indent=2),
                        file_name="text_classification_results.json",
                        mime="application/json"
                    )
                    
                except Exception as e:
                    st.error(f"Error during text classification: {e}")
        else:
            st.warning("Please enter text or upload a file for classification.")

def show_batch_processing(labeler):
    """Show batch processing interface."""
    st.markdown('<h2 class="sub-header">📁 Batch Processing</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    Upload a folder of images or text files for batch processing. 
    The system will automatically label all files and provide a comprehensive report.
    """)
    
    # Task selection
    task = st.selectbox(
        "Select labeling task:",
        [
            LabelingTask.OBJECT_DETECTION,
            LabelingTask.IMAGE_CLASSIFICATION,
            LabelingTask.SENTIMENT_ANALYSIS,
            LabelingTask.TEXT_CLASSIFICATION
        ],
        format_func=lambda x: x.value.replace('_', ' ').title()
    )
    
    # File uploader for multiple files
    uploaded_files = st.file_uploader(
        "Upload files for batch processing:",
        type=['png', 'jpg', 'jpeg', 'bmp', 'tiff', 'txt', 'json', 'csv'],
        accept_multiple_files=True,
        help="Select multiple files for batch processing"
    )
    
    if uploaded_files:
        st.write(f"Uploaded {len(uploaded_files)} files")
        
        # Configuration based on task
        if task == LabelingTask.IMAGE_CLASSIFICATION:
            categories = st.text_area(
                "Enter categories (one per line):",
                value="dog\ncat\nbird\ncar\ntree",
                help="Enter each category on a separate line"
            )
            categories = [cat.strip() for cat in categories.split('\n') if cat.strip()]
            multi_label = st.checkbox("Multi-label classification")
        
        elif task == LabelingTask.TEXT_CLASSIFICATION:
            categories = st.text_area(
                "Enter categories (one per line):",
                value="technology\npolitics\nsports\nentertainment",
                help="Enter each category on a separate line"
            )
            categories = [cat.strip() for cat in categories.split('\n') if cat.strip()]
            task_type = st.selectbox("Classification type:", ["topic", "intent"])
        
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1
        )
        
        # Process button
        if st.button("Start Batch Processing", type="primary"):
            with st.spinner("Processing files..."):
                try:
                    # Create temporary directory for uploaded files
                    with tempfile.TemporaryDirectory() as temp_dir:
                        temp_path = Path(temp_dir)
                        
                        # Save uploaded files
                        for uploaded_file in uploaded_files:
                            file_path = temp_path / uploaded_file.name
                            with open(file_path, 'wb') as f:
                                f.write(uploaded_file.getvalue())
                        
                        # Configure task parameters
                        kwargs = {"confidence_threshold": confidence_threshold}
                        
                        if task == LabelingTask.IMAGE_CLASSIFICATION:
                            kwargs["categories"] = categories
                            kwargs["multi_label"] = multi_label
                        elif task == LabelingTask.TEXT_CLASSIFICATION:
                            kwargs["categories"] = categories
                            kwargs["task_type"] = task_type
                        
                        # Process batch
                        results = labeler.create_labeled_dataset(
                            temp_path, task, temp_path, **kwargs
                        )
                        
                        # Display results
                        st.subheader("Batch Processing Results")
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Total Files", results["total_files"])
                        with col2:
                            st.metric("Labeled Files", results["labeled_files"])
                        with col3:
                            st.metric("Success Rate", f"{results['labeled_files']/results['total_files']*100:.1f}%")
                        with col4:
                            st.metric("Errors", results["errors"])
                        
                        # Progress bar
                        progress = results["labeled_files"] / results["total_files"]
                        st.progress(progress)
                        
                        # Export results
                        st.subheader("Export Results")
                        results_json = json.dumps(results, indent=2)
                        
                        st.download_button(
                            label="Download Complete Results",
                            data=results_json,
                            file_name=f"batch_results_{task.value}.json",
                            mime="application/json"
                        )
                        
                        # Show sample results
                        if results["results"]:
                            st.subheader("Sample Results")
                            sample_results = results["results"][:5]  # Show first 5 results
                            
                            for i, result in enumerate(sample_results):
                                with st.expander(f"Result {i+1}: {result['file']}"):
                                    st.json(result)
                        
                except Exception as e:
                    st.error(f"Error during batch processing: {e}")

def show_results_analysis():
    """Show results analysis interface."""
    st.markdown('<h2 class="sub-header"> Results Analysis</h2>', unsafe_allow_html=True)
    
    st.info("""
    This section will provide analytics and insights from your labeling results.
    Upload a results JSON file to analyze the performance and quality of your labeling.
    """)
    
    # File upload for results analysis
    uploaded_file = st.file_uploader(
        "Upload results JSON file:",
        type=['json'],
        help="Upload a results JSON file from previous labeling tasks"
    )
    
    if uploaded_file:
        try:
            results = json.load(uploaded_file)
            
            st.subheader("Results Overview")
            
            # Basic metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Task Type", results.get("task", "Unknown"))
            with col2:
                st.metric("Total Files", results.get("total_files", 0))
            with col3:
                st.metric("Success Rate", f"{results.get('labeled_files', 0)/results.get('total_files', 1)*100:.1f}%")
            
            # Detailed analysis based on task type
            task = results.get("task", "")
            
            if "object_detection" in task:
                analyze_object_detection_results(results)
            elif "classification" in task:
                analyze_classification_results(results)
            elif "sentiment" in task:
                analyze_sentiment_results(results)
            
        except Exception as e:
            st.error(f"Error analyzing results: {e}")

def analyze_object_detection_results(results):
    """Analyze object detection results."""
    st.subheader("Object Detection Analysis")
    
    # Extract all detections
    all_detections = []
    for result in results.get("results", []):
        for bbox in result.get("bounding_boxes", []):
            all_detections.append(bbox)
    
    if all_detections:
        # Object frequency analysis
        object_counts = {}
        confidence_scores = []
        
        for detection in all_detections:
            label = detection.get("label", "unknown")
            confidence = detection.get("confidence", 0)
            
            object_counts[label] = object_counts.get(label, 0) + 1
            confidence_scores.append(confidence)
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # Object frequency chart
            if object_counts:
                fig = px.bar(
                    x=list(object_counts.keys()),
                    y=list(object_counts.values()),
                    title="Object Detection Frequency"
                )
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Confidence distribution
            if confidence_scores:
                fig = px.histogram(
                    x=confidence_scores,
                    title="Confidence Score Distribution",
                    nbins=20
                )
                st.plotly_chart(fig, use_container_width=True)

def analyze_classification_results(results):
    """Analyze classification results."""
    st.subheader("Classification Analysis")
    
    # Extract all classifications
    all_classifications = []
    for result in results.get("results", []):
        classification = result.get("classification", {})
        if isinstance(classification, list):
            all_classifications.extend(classification)
        else:
            all_classifications.append(classification)
    
    if all_classifications:
        # Category frequency analysis
        category_counts = {}
        confidence_scores = []
        
        for classification in all_classifications:
            label = classification.get("label", "unknown")
            confidence = classification.get("confidence", 0)
            
            category_counts[label] = category_counts.get(label, 0) + 1
            confidence_scores.append(confidence)
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # Category frequency chart
            if category_counts:
                fig = px.pie(
                    values=list(category_counts.values()),
                    names=list(category_counts.keys()),
                    title="Classification Distribution"
                )
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Confidence distribution
            if confidence_scores:
                fig = px.histogram(
                    x=confidence_scores,
                    title="Confidence Score Distribution",
                    nbins=20
                )
                st.plotly_chart(fig, use_container_width=True)

def analyze_sentiment_results(results):
    """Analyze sentiment analysis results."""
    st.subheader("Sentiment Analysis")
    
    # Extract all sentiments
    sentiment_counts = {"positive": 0, "negative": 0, "neutral": 0}
    confidence_scores = []
    
    for result in results.get("results", []):
        sentiment_data = result.get("sentiment", {})
        sentiment = sentiment_data.get("sentiment", "neutral").lower()
        confidence = sentiment_data.get("confidence", 0)
        
        if sentiment in sentiment_counts:
            sentiment_counts[sentiment] += 1
        confidence_scores.append(confidence)
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        # Sentiment distribution
        fig = px.pie(
            values=list(sentiment_counts.values()),
            names=list(sentiment_counts.keys()),
            title="Sentiment Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Confidence distribution
        if confidence_scores:
            fig = px.histogram(
                x=confidence_scores,
                title="Confidence Score Distribution",
                nbins=20
            )
            st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main() 