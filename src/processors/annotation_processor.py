"""
Advanced Annotation Processor for Gemma 3n Auto Labeler

Handles advanced annotation capabilities:
- Semantic Segmentation
- Keypoint Detection
- Polygon Annotation
- Multimodal Text-Image Linking
- Paired Annotations
"""

import logging
from typing import List, Dict, Any, Optional, Union, Tuple
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
import cv2
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)

@dataclass
class SegmentationMask:
    """Represents a semantic segmentation mask."""
    mask: np.ndarray  # Binary mask
    label: str
    confidence: float
    color: Tuple[int, int, int] = (255, 0, 0)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "mask_shape": self.mask.shape,
            "color": self.color
        }

@dataclass
class Keypoint:
    """Represents a keypoint annotation."""
    x: float  # Normalized coordinates (0-1)
    y: float
    label: str
    confidence: float
    keypoint_type: str = "general"  # facial, body, object, etc.
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "label": self.label,
            "confidence": self.confidence,
            "keypoint_type": self.keypoint_type
        }

@dataclass
class Polygon:
    """Represents a polygon annotation."""
    points: List[Tuple[float, float]]  # List of (x, y) coordinates (normalized)
    label: str
    confidence: float
    fill_color: Tuple[int, int, int] = (255, 0, 0)
    outline_color: Tuple[int, int, int] = (0, 0, 255)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "points": self.points,
            "label": self.label,
            "confidence": self.confidence,
            "fill_color": self.fill_color,
            "outline_color": self.outline_color
        }

@dataclass
class MultimodalLink:
    """Represents a link between text and image regions."""
    text_segment: str
    image_region: Union[Dict[str, Any], List[float]]  # BBox or polygon
    link_type: str  # "describes", "mentions", "corresponds_to"
    confidence: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text_segment": self.text_segment,
            "image_region": self.image_region,
            "link_type": self.link_type,
            "confidence": self.confidence
        }

class AnnotationProcessor:
    """
    Advanced annotation processor for multimodal data labeling.
    """
    
    def __init__(self):
        """Initialize the annotation processor."""
        self.supported_annotation_types = [
            "bbox", "segmentation", "keypoints", "polygon", "multimodal"
        ]
        
        # Color palette for annotations
        self.color_palette = [
            (255, 0, 0),    # Red
            (0, 255, 0),    # Green
            (0, 0, 255),    # Blue
            (255, 255, 0),  # Yellow
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Cyan
            (128, 0, 0),    # Dark Red
            (0, 128, 0),    # Dark Green
            (0, 0, 128),    # Dark Blue
            (128, 128, 0),  # Olive
        ]
        
        logger.info("✅ Annotation processor initialized successfully")
    
    def perform_segmentation(self, image_path: Union[str, Path], 
                           auto_labeler: Any) -> List[SegmentationMask]:
        """
        Perform semantic segmentation on an image.
        
        Args:
            image_path: Path to the image
            auto_labeler: Auto labeler instance
            
        Returns:
            List of segmentation masks
        """
        try:
            # Create segmentation prompt
            segmentation_prompt = self._create_segmentation_prompt(image_path)
            
            # Get response from model
            response = auto_labeler.gemma_model.generate_response(
                segmentation_prompt, image_path
            )
            
            # Parse segmentation results
            masks = self._parse_segmentation_response(response, image_path)
            
            logger.info(f"✅ Generated {len(masks)} segmentation masks")
            return masks
            
        except Exception as e:
            logger.error(f"❌ Error performing segmentation: {e}")
            return []
    
    def detect_keypoints(self, image_path: Union[str, Path], 
                        keypoint_type: str = "facial",
                        auto_labeler: Any = None) -> List[Keypoint]:
        """
        Detect keypoints in an image.
        
        Args:
            image_path: Path to the image
            keypoint_type: Type of keypoints to detect
            auto_labeler: Auto labeler instance
            
        Returns:
            List of detected keypoints
        """
        try:
            # Create keypoint detection prompt
            keypoint_prompt = self._create_keypoint_prompt(image_path, keypoint_type)
            
            # Get response from model
            response = auto_labeler.gemma_model.generate_response(
                keypoint_prompt, image_path
            )
            
            # Parse keypoint results
            keypoints = self._parse_keypoint_response(response, keypoint_type)
            
            logger.info(f"✅ Detected {len(keypoints)} keypoints")
            return keypoints
            
        except Exception as e:
            logger.error(f"❌ Error detecting keypoints: {e}")
            return []
    
    def create_polygon_annotation(self, image_path: Union[str, Path],
                                auto_labeler: Any) -> List[Polygon]:
        """
        Create polygon annotations for precise object boundaries.
        
        Args:
            image_path: Path to the image
            auto_labeler: Auto labeler instance
            
        Returns:
            List of polygon annotations
        """
        try:
            # Create polygon annotation prompt
            polygon_prompt = self._create_polygon_prompt(image_path)
            
            # Get response from model
            response = auto_labeler.gemma_model.generate_response(
                polygon_prompt, image_path
            )
            
            # Parse polygon results
            polygons = self._parse_polygon_response(response)
            
            logger.info(f"✅ Created {len(polygons)} polygon annotations")
            return polygons
            
        except Exception as e:
            logger.error(f"❌ Error creating polygon annotations: {e}")
            return []
    
    def link_text_and_image(self, text: str, image_path: Union[str, Path],
                           auto_labeler: Any) -> List[MultimodalLink]:
        """
        Create multimodal links between text and image regions.
        
        Args:
            text: Text to link with image
            image_path: Path to the image
            auto_labeler: Auto labeler instance
            
        Returns:
            List of multimodal links
        """
        try:
            # Create multimodal linking prompt
            linking_prompt = self._create_multimodal_prompt(text, image_path)
            
            # Get response from model
            response = auto_labeler.gemma_model.generate_response(
                linking_prompt, image_path
            )
            
            # Parse multimodal links
            links = self._parse_multimodal_response(response, text)
            
            logger.info(f"✅ Created {len(links)} multimodal links")
            return links
            
        except Exception as e:
            logger.error(f"❌ Error creating multimodal links: {e}")
            return []
    
    def apply_advanced_annotation(self, image_path: Union[str, Path],
                                base_annotations: List[Any],
                                annotation_type: str) -> List[Any]:
        """
        Apply advanced annotation to existing base annotations.
        
        Args:
            image_path: Path to the image
            base_annotations: Base annotations (e.g., bounding boxes)
            annotation_type: Type of advanced annotation to apply
            
        Returns:
            Enhanced annotations
        """
        try:
            if annotation_type == "segmentation":
                # Convert bounding boxes to segmentation masks
                return self._bbox_to_segmentation(image_path, base_annotations)
            
            elif annotation_type == "keypoints":
                # Add keypoints to bounding boxes
                return self._add_keypoints_to_bboxes(image_path, base_annotations)
            
            elif annotation_type == "polygon":
                # Convert bounding boxes to polygons
                return self._bbox_to_polygons(image_path, base_annotations)
            
            else:
                logger.warning(f"Unsupported annotation type: {annotation_type}")
                return base_annotations
                
        except Exception as e:
            logger.error(f"❌ Error applying advanced annotation: {e}")
            return base_annotations
    
    def visualize_annotations(self, image_path: Union[str, Path],
                            annotations: List[Any],
                            annotation_type: str,
                            output_path: Optional[Union[str, Path]] = None) -> str:
        """
        Visualize annotations on the image.
        
        Args:
            image_path: Path to the image
            annotations: List of annotations
            annotation_type: Type of annotations
            output_path: Output path for visualization
            
        Returns:
            Path to the visualization image
        """
        try:
            # Load image
            image = Image.open(image_path)
            draw = ImageDraw.Draw(image)
            
            if annotation_type == "segmentation":
                self._draw_segmentation_masks(draw, annotations, image.size)
            
            elif annotation_type == "keypoints":
                self._draw_keypoints(draw, annotations, image.size)
            
            elif annotation_type == "polygon":
                self._draw_polygons(draw, annotations, image.size)
            
            elif annotation_type == "bbox":
                self._draw_bounding_boxes(draw, annotations, image.size)
            
            # Save visualization
            if output_path is None:
                output_path = str(image_path).replace('.', '_annotated.')
            
            image.save(output_path)
            logger.info(f"✅ Visualization saved to: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"❌ Error creating visualization: {e}")
            return str(image_path)
    
    def _create_segmentation_prompt(self, image_path: Union[str, Path]) -> str:
        """Create prompt for semantic segmentation."""
        return f"""Analyze this image and perform semantic segmentation. 
Identify all distinct objects and regions, and provide precise pixel-level segmentation masks.

For each object/region, provide:
1. Object/region name
2. Segmentation mask coordinates (pixel-level boundaries)
3. Confidence level (0-1)

Please respond in this exact JSON format:
{{
    "segments": [
        {{
            "label": "object_name",
            "mask_coordinates": [[x1, y1], [x2, y2], ...],
            "confidence": 0.95
        }}
    ]
}}

Focus on clearly defined objects and regions with distinct boundaries."""

    def _create_keypoint_prompt(self, image_path: Union[str, Path], keypoint_type: str) -> str:
        """Create prompt for keypoint detection."""
        keypoint_descriptions = {
            "facial": "facial landmarks (eyes, nose, mouth, ears)",
            "body": "body keypoints (head, shoulders, elbows, wrists, hips, knees, ankles)",
            "object": "object keypoints (corners, centers, handles, etc.)",
            "general": "important points of interest"
        }
        
        description = keypoint_descriptions.get(keypoint_type, "keypoints")
        
        return f"""Analyze this image and detect {description}.

For each keypoint, provide:
1. Keypoint label/name
2. Normalized coordinates (x, y) as percentages of image dimensions
3. Confidence level (0-1)
4. Keypoint type

Please respond in this exact JSON format:
{{
    "keypoints": [
        {{
            "label": "keypoint_name",
            "x": 0.5,
            "y": 0.3,
            "confidence": 0.95,
            "type": "{keypoint_type}"
        }}
    ]
}}

Focus on the most important and clearly visible {description}."""

    def _create_polygon_prompt(self, image_path: Union[str, Path]) -> str:
        """Create prompt for polygon annotation."""
        return f"""Analyze this image and create precise polygon annotations for object boundaries.

For each object, provide:
1. Object name
2. Polygon vertices as normalized coordinates (x, y) percentages
3. Confidence level (0-1)

Please respond in this exact JSON format:
{{
    "polygons": [
        {{
            "label": "object_name",
            "vertices": [[x1, y1], [x2, y2], [x3, y3], ...],
            "confidence": 0.95
        }}
    ]
}}

Create precise polygons that follow the exact boundaries of objects, not just bounding rectangles."""

    def _create_multimodal_prompt(self, text: str, image_path: Union[str, Path]) -> str:
        """Create prompt for multimodal text-image linking."""
        return f"""Analyze this image and text together to create multimodal links.

Text: "{text}"

For each text segment that corresponds to an image region, provide:
1. Text segment (exact words from the text)
2. Image region (bounding box or polygon coordinates)
3. Link type (describes, mentions, corresponds_to)
4. Confidence level (0-1)

Please respond in this exact JSON format:
{{
    "links": [
        {{
            "text_segment": "exact text words",
            "image_region": {{"type": "bbox", "coordinates": [x, y, width, height]}},
            "link_type": "describes",
            "confidence": 0.95
        }}
    ]
}}

Identify which parts of the text describe, mention, or correspond to which parts of the image."""

    def _parse_segmentation_response(self, response: str, image_path: Union[str, Path]) -> List[SegmentationMask]:
        """Parse segmentation response from model."""
        try:
            # Extract JSON from response
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if not json_match:
                return []
            
            data = json.loads(json_match.group())
            masks = []
            
            for i, segment in enumerate(data.get("segments", [])):
                try:
                    # Convert coordinates to mask
                    mask = self._coordinates_to_mask(
                        segment.get("mask_coordinates", []),
                        Image.open(image_path).size
                    )
                    
                    mask_obj = SegmentationMask(
                        mask=mask,
                        label=segment.get("label", f"object_{i}"),
                        confidence=segment.get("confidence", 0.5),
                        color=self.color_palette[i % len(self.color_palette)]
                    )
                    masks.append(mask_obj)
                    
                except Exception as e:
                    logger.warning(f"Error parsing segment {i}: {e}")
                    continue
            
            return masks
            
        except Exception as e:
            logger.error(f"Error parsing segmentation response: {e}")
            return []

    def _parse_keypoint_response(self, response: str, keypoint_type: str) -> List[Keypoint]:
        """Parse keypoint response from model."""
        try:
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if not json_match:
                return []
            
            data = json.loads(json_match.group())
            keypoints = []
            
            for keypoint_data in data.get("keypoints", []):
                try:
                    keypoint = Keypoint(
                        x=keypoint_data.get("x", 0.0),
                        y=keypoint_data.get("y", 0.0),
                        label=keypoint_data.get("label", "unknown"),
                        confidence=keypoint_data.get("confidence", 0.5),
                        keypoint_type=keypoint_data.get("type", keypoint_type)
                    )
                    keypoints.append(keypoint)
                    
                except Exception as e:
                    logger.warning(f"Error parsing keypoint: {e}")
                    continue
            
            return keypoints
            
        except Exception as e:
            logger.error(f"Error parsing keypoint response: {e}")
            return []

    def _parse_polygon_response(self, response: str) -> List[Polygon]:
        """Parse polygon response from model."""
        try:
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if not json_match:
                return []
            
            data = json.loads(json_match.group())
            polygons = []
            
            for i, polygon_data in enumerate(data.get("polygons", [])):
                try:
                    polygon = Polygon(
                        points=polygon_data.get("vertices", []),
                        label=polygon_data.get("label", f"object_{i}"),
                        confidence=polygon_data.get("confidence", 0.5),
                        fill_color=self.color_palette[i % len(self.color_palette)],
                        outline_color=(0, 0, 255)
                    )
                    polygons.append(polygon)
                    
                except Exception as e:
                    logger.warning(f"Error parsing polygon {i}: {e}")
                    continue
            
            return polygons
            
        except Exception as e:
            logger.error(f"Error parsing polygon response: {e}")
            return []

    def _parse_multimodal_response(self, response: str, text: str) -> List[MultimodalLink]:
        """Parse multimodal response from model."""
        try:
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if not json_match:
                return []
            
            data = json.loads(json_match.group())
            links = []
            
            for link_data in data.get("links", []):
                try:
                    link = MultimodalLink(
                        text_segment=link_data.get("text_segment", ""),
                        image_region=link_data.get("image_region", {}),
                        link_type=link_data.get("link_type", "corresponds_to"),
                        confidence=link_data.get("confidence", 0.5)
                    )
                    links.append(link)
                    
                except Exception as e:
                    logger.warning(f"Error parsing multimodal link: {e}")
                    continue
            
            return links
            
        except Exception as e:
            logger.error(f"Error parsing multimodal response: {e}")
            return []

    def _coordinates_to_mask(self, coordinates: List[List[float]], image_size: Tuple[int, int]) -> np.ndarray:
        """Convert polygon coordinates to binary mask."""
        try:
            width, height = image_size
            mask = np.zeros((height, width), dtype=np.uint8)
            
            if len(coordinates) < 3:
                return mask
            
            # Convert normalized coordinates to pixel coordinates
            pixel_coords = []
            for coord in coordinates:
                x = int(coord[0] * width)
                y = int(coord[1] * height)
                pixel_coords.append([x, y])
            
            # Create polygon mask
            pixel_coords = np.array(pixel_coords, dtype=np.int32)
            cv2.fillPoly(mask, [pixel_coords], 255)
            
            return mask
            
        except Exception as e:
            logger.error(f"Error creating mask from coordinates: {e}")
            return np.zeros(image_size[::-1], dtype=np.uint8)

    def _bbox_to_segmentation(self, image_path: Union[str, Path], bboxes: List[Any]) -> List[SegmentationMask]:
        """Convert bounding boxes to segmentation masks."""
        try:
            image = Image.open(image_path)
            width, height = image.size
            masks = []
            
            for i, bbox in enumerate(bboxes):
                # Create simple rectangular mask from bbox
                mask = np.zeros((height, width), dtype=np.uint8)
                
                x1 = int(bbox.x * width)
                y1 = int(bbox.y * height)
                x2 = int((bbox.x + bbox.width) * width)
                y2 = int((bbox.y + bbox.height) * height)
                
                mask[y1:y2, x1:x2] = 255
                
                seg_mask = SegmentationMask(
                    mask=mask,
                    label=bbox.class_name,
                    confidence=bbox.confidence,
                    color=self.color_palette[i % len(self.color_palette)]
                )
                masks.append(seg_mask)
            
            return masks
            
        except Exception as e:
            logger.error(f"Error converting bbox to segmentation: {e}")
            return []

    def _add_keypoints_to_bboxes(self, image_path: Union[str, Path], bboxes: List[Any]) -> List[Dict[str, Any]]:
        """Add keypoints to bounding box annotations."""
        try:
            enhanced_annotations = []
            
            for bbox in bboxes:
                # Add center point as keypoint
                center_x = bbox.x + bbox.width / 2
                center_y = bbox.y + bbox.height / 2
                
                keypoint = Keypoint(
                    x=center_x,
                    y=center_y,
                    label=f"{bbox.class_name}_center",
                    confidence=bbox.confidence,
                    keypoint_type="object_center"
                )
                
                enhanced_annotations.append({
                    "bbox": bbox,
                    "keypoints": [keypoint]
                })
            
            return enhanced_annotations
            
        except Exception as e:
            logger.error(f"Error adding keypoints to bboxes: {e}")
            return []

    def _bbox_to_polygons(self, image_path: Union[str, Path], bboxes: List[Any]) -> List[Polygon]:
        """Convert bounding boxes to polygons."""
        try:
            polygons = []
            
            for i, bbox in enumerate(bboxes):
                # Create rectangle polygon from bbox
                points = [
                    (bbox.x, bbox.y),
                    (bbox.x + bbox.width, bbox.y),
                    (bbox.x + bbox.width, bbox.y + bbox.height),
                    (bbox.x, bbox.y + bbox.height)
                ]
                
                polygon = Polygon(
                    points=points,
                    label=bbox.class_name,
                    confidence=bbox.confidence,
                    fill_color=self.color_palette[i % len(self.color_palette)],
                    outline_color=(0, 0, 255)
                )
                polygons.append(polygon)
            
            return polygons
            
        except Exception as e:
            logger.error(f"Error converting bbox to polygons: {e}")
            return []

    def _draw_segmentation_masks(self, draw: ImageDraw.Draw, masks: List[SegmentationMask], image_size: Tuple[int, int]):
        """Draw segmentation masks on image."""
        for mask in masks:
            # Convert mask to PIL Image for overlay
            mask_image = Image.fromarray(mask.mask)
            mask_image = mask_image.convert('RGBA')
            
            # Create colored overlay
            colored_mask = Image.new('RGBA', image_size, mask.color + (128,))
            colored_mask.putalpha(mask_image)
            
            # Composite with original image
            # Note: This is a simplified version - in practice, you'd want to composite properly

    def _draw_keypoints(self, draw: ImageDraw.Draw, keypoints: List[Keypoint], image_size: Tuple[int, int]):
        """Draw keypoints on image."""
        width, height = image_size
        
        for keypoint in keypoints:
            x = int(keypoint.x * width)
            y = int(keypoint.y * height)
            
            # Draw keypoint as circle
            radius = 5
            draw.ellipse([x-radius, y-radius, x+radius, y+radius], fill='red', outline='white')
            
            # Draw label
            draw.text((x+10, y-10), keypoint.label, fill='white')

    def _draw_polygons(self, draw: ImageDraw.Draw, polygons: List[Polygon], image_size: Tuple[int, int]):
        """Draw polygons on image."""
        width, height = image_size
        
        for polygon in polygons:
            # Convert normalized coordinates to pixel coordinates
            pixel_points = []
            for point in polygon.points:
                x = int(point[0] * width)
                y = int(point[1] * height)
                pixel_points.append((x, y))
            
            # Draw polygon
            draw.polygon(pixel_points, fill=polygon.fill_color, outline=polygon.outline_color)
            
            # Draw label at center
            if pixel_points:
                center_x = sum(p[0] for p in pixel_points) // len(pixel_points)
                center_y = sum(p[1] for p in pixel_points) // len(pixel_points)
                draw.text((center_x, center_y), polygon.label, fill='white')

    def _draw_bounding_boxes(self, draw: ImageDraw.Draw, bboxes: List[Any], image_size: Tuple[int, int]):
        """Draw bounding boxes on image."""
        width, height = image_size
        
        for i, bbox in enumerate(bboxes):
            x1 = int(bbox.x * width)
            y1 = int(bbox.y * height)
            x2 = int((bbox.x + bbox.width) * width)
            y2 = int((bbox.y + bbox.height) * height)
            
            color = self.color_palette[i % len(self.color_palette)]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            draw.text((x1, y1-20), bbox.class_name, fill=color) 