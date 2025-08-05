"""
File Handler Utility for Gemma 3n Auto Labeler

Handles file operations, uploads, and directory management for the application.
"""

import os
import shutil
import tempfile
import logging
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import json
import mimetypes
from fastapi import UploadFile

logger = logging.getLogger(__name__)

class FileHandler:
    """
    Utility class for handling file operations and uploads.
    """
    
    def __init__(self, upload_dir: str = "uploads", temp_dir: str = "temp"):
        """
        Initialize the file handler.
        
        Args:
            upload_dir: Directory for uploaded files
            temp_dir: Directory for temporary files
        """
        self.upload_dir = Path(upload_dir)
        self.temp_dir = Path(temp_dir)
        
        # Create directories if they don't exist
        self.upload_dir.mkdir(exist_ok=True)
        self.temp_dir.mkdir(exist_ok=True)
        
        # Supported file types
        self.supported_text_types = {'.txt', '.json', '.csv', '.md', '.html', '.xml'}
        self.supported_image_types = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif', '.webp'}
        self.supported_audio_types = {'.mp3', '.wav', '.flac', '.aac', '.ogg'}
        self.supported_video_types = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
        
        logger.info("✅ File handler initialized successfully")
    
    def save_uploaded_file(self, file: UploadFile) -> str:
        """
        Save an uploaded file to the upload directory.
        
        Args:
            file: Uploaded file from FastAPI
            
        Returns:
            Path to the saved file
        """
        try:
            # Create unique filename
            import time
            timestamp = int(time.time() * 1000)
            filename = f"{timestamp}_{file.filename}"
            file_path = self.upload_dir / filename
            
            # Save file
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            logger.info(f"✅ Saved uploaded file: {file_path}")
            return str(file_path)
            
        except Exception as e:
            logger.error(f"❌ Error saving uploaded file: {e}")
            raise
    
    def get_files_from_directory(self, directory_path: Union[str, Path]) -> List[str]:
        """
        Get all files from a directory.
        
        Args:
            directory_path: Path to the directory
            
        Returns:
            List of file paths
        """
        try:
            directory = Path(directory_path)
            if not directory.exists():
                logger.warning(f"Directory does not exist: {directory_path}")
                return []
            
            files = []
            for file_path in directory.rglob("*"):
                if file_path.is_file():
                    files.append(str(file_path))
            
            logger.info(f"✅ Found {len(files)} files in {directory_path}")
            return files
            
        except Exception as e:
            logger.error(f"❌ Error getting files from directory: {e}")
            return []
    
    def get_files_by_type(self, directory_path: Union[str, Path], file_type: str) -> List[str]:
        """
        Get files of a specific type from a directory.
        
        Args:
            directory_path: Path to the directory
            file_type: Type of files to get ('text', 'image', 'audio', 'video')
            
        Returns:
            List of file paths
        """
        try:
            all_files = self.get_files_from_directory(directory_path)
            
            if file_type == "text":
                return [f for f in all_files if Path(f).suffix.lower() in self.supported_text_types]
            elif file_type == "image":
                return [f for f in all_files if Path(f).suffix.lower() in self.supported_image_types]
            elif file_type == "audio":
                return [f for f in all_files if Path(f).suffix.lower() in self.supported_audio_types]
            elif file_type == "video":
                return [f for f in all_files if Path(f).suffix.lower() in self.supported_video_types]
            else:
                logger.warning(f"Unsupported file type: {file_type}")
                return []
                
        except Exception as e:
            logger.error(f"❌ Error getting files by type: {e}")
            return []
    
    def validate_file(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Validate a file for processing.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Validation results
        """
        try:
            file_path = Path(file_path)
            
            if not file_path.exists():
                return {"valid": False, "error": "File does not exist"}
            
            # Check file size
            file_size = file_path.stat().st_size
            max_size = 100 * 1024 * 1024  # 100MB
            
            if file_size > max_size:
                return {"valid": False, "error": f"File too large: {file_size} bytes"}
            
            # Check file type
            file_type = self.get_file_type(file_path)
            
            return {
                "valid": True,
                "file_size": file_size,
                "file_type": file_type,
                "extension": file_path.suffix.lower()
            }
            
        except Exception as e:
            return {"valid": False, "error": str(e)}
    
    def get_file_type(self, file_path: Union[str, Path]) -> str:
        """
        Get the type of a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            File type ('text', 'image', 'audio', 'video', 'unknown')
        """
        try:
            extension = Path(file_path).suffix.lower()
            
            if extension in self.supported_text_types:
                return "text"
            elif extension in self.supported_image_types:
                return "image"
            elif extension in self.supported_audio_types:
                return "audio"
            elif extension in self.supported_video_types:
                return "video"
            else:
                return "unknown"
                
        except Exception as e:
            logger.error(f"Error getting file type: {e}")
            return "unknown"
    
    def save_json(self, data: Dict[str, Any], file_path: Union[str, Path]) -> bool:
        """
        Save data as JSON file.
        
        Args:
            data: Data to save
            file_path: Path to save the file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            file_path = Path(file_path)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"✅ Saved JSON file: {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error saving JSON file: {e}")
            return False
    
    def load_json(self, file_path: Union[str, Path]) -> Optional[Dict[str, Any]]:
        """
        Load data from JSON file.
        
        Args:
            file_path: Path to the JSON file
            
        Returns:
            Loaded data or None if error
        """
        try:
            file_path = Path(file_path)
            
            if not file_path.exists():
                logger.warning(f"JSON file does not exist: {file_path}")
                return None
            
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            logger.info(f"✅ Loaded JSON file: {file_path}")
            return data
            
        except Exception as e:
            logger.error(f"❌ Error loading JSON file: {e}")
            return None
    
    def create_temp_file(self, suffix: str = "", prefix: str = "temp_") -> str:
        """
        Create a temporary file.
        
        Args:
            suffix: File suffix
            prefix: File prefix
            
        Returns:
            Path to the temporary file
        """
        try:
            temp_file = tempfile.NamedTemporaryFile(
                suffix=suffix,
                prefix=prefix,
                dir=self.temp_dir,
                delete=False
            )
            temp_file.close()
            
            logger.info(f"✅ Created temporary file: {temp_file.name}")
            return temp_file.name
            
        except Exception as e:
            logger.error(f"❌ Error creating temporary file: {e}")
            raise
    
    def cleanup_temp_files(self, max_age_hours: int = 24) -> int:
        """
        Clean up old temporary files.
        
        Args:
            max_age_hours: Maximum age of files to keep
            
        Returns:
            Number of files cleaned up
        """
        try:
            import time
            current_time = time.time()
            max_age_seconds = max_age_hours * 3600
            cleaned_count = 0
            
            for file_path in self.temp_dir.rglob("*"):
                if file_path.is_file():
                    file_age = current_time - file_path.stat().st_mtime
                    
                    if file_age > max_age_seconds:
                        try:
                            file_path.unlink()
                            cleaned_count += 1
                        except Exception as e:
                            logger.warning(f"Error deleting temp file {file_path}: {e}")
            
            logger.info(f"✅ Cleaned up {cleaned_count} temporary files")
            return cleaned_count
            
        except Exception as e:
            logger.error(f"❌ Error cleaning up temp files: {e}")
            return 0
    
    def copy_file(self, source: Union[str, Path], destination: Union[str, Path]) -> bool:
        """
        Copy a file from source to destination.
        
        Args:
            source: Source file path
            destination: Destination file path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            source = Path(source)
            destination = Path(destination)
            
            if not source.exists():
                logger.error(f"Source file does not exist: {source}")
                return False
            
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            
            logger.info(f"✅ Copied file: {source} -> {destination}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error copying file: {e}")
            return False
    
    def move_file(self, source: Union[str, Path], destination: Union[str, Path]) -> bool:
        """
        Move a file from source to destination.
        
        Args:
            source: Source file path
            destination: Destination file path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            source = Path(source)
            destination = Path(destination)
            
            if not source.exists():
                logger.error(f"Source file does not exist: {source}")
                return False
            
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
            
            logger.info(f"✅ Moved file: {source} -> {destination}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error moving file: {e}")
            return False
    
    def delete_file(self, file_path: Union[str, Path]) -> bool:
        """
        Delete a file.
        
        Args:
            file_path: Path to the file to delete
            
        Returns:
            True if successful, False otherwise
        """
        try:
            file_path = Path(file_path)
            
            if not file_path.exists():
                logger.warning(f"File does not exist: {file_path}")
                return True
            
            file_path.unlink()
            logger.info(f"✅ Deleted file: {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error deleting file: {e}")
            return False
    
    def get_directory_size(self, directory_path: Union[str, Path]) -> int:
        """
        Get the total size of a directory in bytes.
        
        Args:
            directory_path: Path to the directory
            
        Returns:
            Total size in bytes
        """
        try:
            directory = Path(directory_path)
            total_size = 0
            
            for file_path in directory.rglob("*"):
                if file_path.is_file():
                    total_size += file_path.stat().st_size
            
            return total_size
            
        except Exception as e:
            logger.error(f"❌ Error getting directory size: {e}")
            return 0
    
    def create_directory_structure(self, base_path: Union[str, Path], structure: Dict[str, Any]) -> bool:
        """
        Create a directory structure.
        
        Args:
            base_path: Base path for the structure
            structure: Dictionary defining the structure
            
        Returns:
            True if successful, False otherwise
        """
        try:
            base_path = Path(base_path)
            base_path.mkdir(parents=True, exist_ok=True)
            
            for name, content in structure.items():
                path = base_path / name
                
                if isinstance(content, dict):
                    # Create subdirectory
                    path.mkdir(exist_ok=True)
                    self.create_directory_structure(path, content)
                else:
                    # Create file
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with open(path, 'w') as f:
                        f.write(str(content))
            
            logger.info(f"✅ Created directory structure: {base_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error creating directory structure: {e}")
            return False
    
    def get_file_info(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Get detailed information about a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            File information dictionary
        """
        try:
            file_path = Path(file_path)
            
            if not file_path.exists():
                return {"error": "File does not exist"}
            
            stat = file_path.stat()
            
            info = {
                "name": file_path.name,
                "path": str(file_path),
                "size": stat.st_size,
                "created": stat.st_ctime,
                "modified": stat.st_mtime,
                "accessed": stat.st_atime,
                "extension": file_path.suffix.lower(),
                "type": self.get_file_type(file_path),
                "is_file": file_path.is_file(),
                "is_dir": file_path.is_dir(),
                "readable": os.access(file_path, os.R_OK),
                "writable": os.access(file_path, os.W_OK),
                "executable": os.access(file_path, os.X_OK)
            }
            
            return info
            
        except Exception as e:
            logger.error(f"❌ Error getting file info: {e}")
            return {"error": str(e)} 