"""
Configuration Management for Gemma 3n Auto Labeler

Manages application settings, environment variables, and configuration.
"""

import os
import logging
from typing import Dict, Any, Optional
from pathlib import Path
import json

logger = logging.getLogger(__name__)

class Config:
    """
    Configuration management class for the application.
    """
    
    def __init__(self, config_file: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            config_file: Optional path to configuration file
        """
        self.config_file = config_file
        self._config = {}
        self._load_config()
    
    def _load_config(self):
        """Load configuration from file and environment variables."""
        # Default configuration
        self._config = {
            # Application settings
            "app_name": "Gemma 3n Auto Labeler",
            "version": "2.0.0",
            "debug": False,
            "log_level": "INFO",
            
            # Model settings
            "model_name": "gemma3n:e4b",
            "enable_mock": False,
            "ollama_url": "http://localhost:11434",
            "timeout": 120,
            
            # File handling
            "upload_dir": "uploads",
            "temp_dir": "temp",
            "output_dir": "output",
            "max_file_size": 100 * 1024 * 1024,  # 100MB
            
            # Web scraping
            "scraping_enabled": True,
            "max_scraping_results": 10,
            "scraping_delay": 1.0,
            
            # Processing
            "batch_size": 10,
            "max_workers": 4,
            "preprocessing_enabled": True,
            
            # API settings
            "host": "0.0.0.0",
            "port": 8000,
            "cors_origins": ["*"],
            
            # Security
            "api_key_required": False,
            "rate_limit_enabled": True,
            "max_requests_per_minute": 60,
            
            # Storage
            "database_url": None,
            "cache_enabled": True,
            "cache_ttl": 3600,  # 1 hour
            
            # External APIs
            "unsplash_access_key": "",
            "news_api_key": "",
            "google_api_key": "",
            
            # Advanced features
            "segmentation_enabled": True,
            "keypoint_detection_enabled": True,
            "polygon_annotation_enabled": True,
            "multimodal_linking_enabled": True,
            
            # Performance
            "enable_caching": True,
            "enable_compression": True,
            "enable_async": True,
            
            # Monitoring
            "enable_metrics": True,
            "enable_health_checks": True,
            "log_requests": True
        }
        
        # Load from configuration file if provided
        if self.config_file and os.path.exists(self.config_file):
            self._load_from_file(self.config_file)
        
        # Override with environment variables
        self._load_from_environment()
        
        # Validate configuration
        self._validate_config()
        
        logger.info("✅ Configuration loaded successfully")
    
    def _load_from_file(self, config_file: str):
        """Load configuration from JSON file."""
        try:
            with open(config_file, 'r') as f:
                file_config = json.load(f)
                self._config.update(file_config)
            logger.info(f"✅ Loaded configuration from file: {config_file}")
        except Exception as e:
            logger.warning(f"⚠️ Error loading config file {config_file}: {e}")
    
    def _load_from_environment(self):
        """Load configuration from environment variables."""
        env_mappings = {
            # Application
            "APP_DEBUG": "debug",
            "LOG_LEVEL": "log_level",
            
            # Model
            "MODEL_NAME": "model_name",
            "ENABLE_MOCK": "enable_mock",
            "OLLAMA_URL": "ollama_url",
            "TIMEOUT": "timeout",
            
            # Files
            "UPLOAD_DIR": "upload_dir",
            "TEMP_DIR": "temp_dir",
            "OUTPUT_DIR": "output_dir",
            "MAX_FILE_SIZE": "max_file_size",
            
            # Scraping
            "SCRAPING_ENABLED": "scraping_enabled",
            "MAX_SCRAPING_RESULTS": "max_scraping_results",
            "SCRAPING_DELAY": "scraping_delay",
            
            # Processing
            "BATCH_SIZE": "batch_size",
            "MAX_WORKERS": "max_workers",
            "PREPROCESSING_ENABLED": "preprocessing_enabled",
            
            # API
            "HOST": "host",
            "PORT": "port",
            "CORS_ORIGINS": "cors_origins",
            
            # Security
            "API_KEY_REQUIRED": "api_key_required",
            "RATE_LIMIT_ENABLED": "rate_limit_enabled",
            "MAX_REQUESTS_PER_MINUTE": "max_requests_per_minute",
            
            # Storage
            "DATABASE_URL": "database_url",
            "CACHE_ENABLED": "cache_enabled",
            "CACHE_TTL": "cache_ttl",
            
            # External APIs
            "UNSPLASH_ACCESS_KEY": "unsplash_access_key",
            "NEWS_API_KEY": "news_api_key",
            "GOOGLE_API_KEY": "google_api_key",
            
            # Features
            "SEGMENTATION_ENABLED": "segmentation_enabled",
            "KEYPOINT_DETECTION_ENABLED": "keypoint_detection_enabled",
            "POLYGON_ANNOTATION_ENABLED": "polygon_annotation_enabled",
            "MULTIMODAL_LINKING_ENABLED": "multimodal_linking_enabled",
            
            # Performance
            "ENABLE_CACHING": "enable_caching",
            "ENABLE_COMPRESSION": "enable_compression",
            "ENABLE_ASYNC": "enable_async",
            
            # Monitoring
            "ENABLE_METRICS": "enable_metrics",
            "ENABLE_HEALTH_CHECKS": "enable_health_checks",
            "LOG_REQUESTS": "log_requests"
        }
        
        for env_var, config_key in env_mappings.items():
            env_value = os.getenv(env_var)
            if env_value is not None:
                # Convert value to appropriate type
                original_value = self._config.get(config_key)
                if isinstance(original_value, bool):
                    self._config[config_key] = env_value.lower() in ('true', '1', 'yes', 'on')
                elif isinstance(original_value, int):
                    try:
                        self._config[config_key] = int(env_value)
                    except ValueError:
                        logger.warning(f"Invalid integer value for {env_var}: {env_value}")
                elif isinstance(original_value, float):
                    try:
                        self._config[config_key] = float(env_value)
                    except ValueError:
                        logger.warning(f"Invalid float value for {env_var}: {env_value}")
                elif isinstance(original_value, list):
                    # Handle comma-separated values
                    self._config[config_key] = [item.strip() for item in env_value.split(',')]
                else:
                    self._config[config_key] = env_value
        
        logger.info("✅ Loaded configuration from environment variables")
    
    def _validate_config(self):
        """Validate configuration values."""
        # Validate required settings
        required_settings = [
            "model_name",
            "ollama_url",
            "upload_dir",
            "temp_dir"
        ]
        
        for setting in required_settings:
            if not self._config.get(setting):
                logger.warning(f"⚠️ Missing required configuration: {setting}")
        
        # Validate numeric values
        numeric_settings = {
            "timeout": (1, 300),
            "max_file_size": (1024, 1024 * 1024 * 1024),  # 1KB to 1GB
            "max_scraping_results": (1, 100),
            "batch_size": (1, 100),
            "max_workers": (1, 16),
            "port": (1024, 65535)
        }
        
        for setting, (min_val, max_val) in numeric_settings.items():
            value = self._config.get(setting)
            if value is not None and (value < min_val or value > max_val):
                logger.warning(f"⚠️ Invalid value for {setting}: {value} (should be between {min_val} and {max_val})")
                # Reset to default or reasonable value
                if setting == "timeout":
                    self._config[setting] = 120
                elif setting == "max_file_size":
                    self._config[setting] = 100 * 1024 * 1024
                elif setting == "port":
                    self._config[setting] = 8000
        
        # Create directories if they don't exist
        directories = ["upload_dir", "temp_dir", "output_dir"]
        for dir_key in directories:
            dir_path = self._config.get(dir_key)
            if dir_path:
                Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value.
        
        Args:
            key: Configuration key
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        return self._config.get(key, default)
    
    def set(self, key: str, value: Any):
        """
        Set configuration value.
        
        Args:
            key: Configuration key
            value: Configuration value
        """
        self._config[key] = value
        logger.info(f"✅ Set configuration {key} = {value}")
    
    def update(self, config_dict: Dict[str, Any]):
        """
        Update configuration with dictionary.
        
        Args:
            config_dict: Dictionary of configuration values
        """
        self._config.update(config_dict)
        logger.info(f"✅ Updated configuration with {len(config_dict)} values")
    
    def save_to_file(self, file_path: str):
        """
        Save configuration to file.
        
        Args:
            file_path: Path to save configuration
        """
        try:
            with open(file_path, 'w') as f:
                json.dump(self._config, f, indent=2)
            logger.info(f"✅ Saved configuration to {file_path}")
        except Exception as e:
            logger.error(f"❌ Error saving configuration: {e}")
    
    def get_model_config(self) -> Dict[str, Any]:
        """Get model-specific configuration."""
        return {
            "model_name": self.get("model_name"),
            "enable_mock": self.get("enable_mock"),
            "ollama_url": self.get("ollama_url"),
            "timeout": self.get("timeout")
        }
    
    def get_api_config(self) -> Dict[str, Any]:
        """Get API-specific configuration."""
        return {
            "host": self.get("host"),
            "port": self.get("port"),
            "cors_origins": self.get("cors_origins"),
            "api_key_required": self.get("api_key_required"),
            "rate_limit_enabled": self.get("rate_limit_enabled"),
            "max_requests_per_minute": self.get("max_requests_per_minute")
        }
    
    def get_processing_config(self) -> Dict[str, Any]:
        """Get processing-specific configuration."""
        return {
            "batch_size": self.get("batch_size"),
            "max_workers": self.get("max_workers"),
            "preprocessing_enabled": self.get("preprocessing_enabled"),
            "max_file_size": self.get("max_file_size")
        }
    
    def get_scraping_config(self) -> Dict[str, Any]:
        """Get web scraping configuration."""
        return {
            "scraping_enabled": self.get("scraping_enabled"),
            "max_scraping_results": self.get("max_scraping_results"),
            "scraping_delay": self.get("scraping_delay"),
            "unsplash_access_key": self.get("unsplash_access_key"),
            "news_api_key": self.get("news_api_key"),
            "google_api_key": self.get("google_api_key")
        }
    
    def get_feature_config(self) -> Dict[str, Any]:
        """Get feature-specific configuration."""
        return {
            "segmentation_enabled": self.get("segmentation_enabled"),
            "keypoint_detection_enabled": self.get("keypoint_detection_enabled"),
            "polygon_annotation_enabled": self.get("polygon_annotation_enabled"),
            "multimodal_linking_enabled": self.get("multimodal_linking_enabled")
        }
    
    def is_feature_enabled(self, feature: str) -> bool:
        """
        Check if a feature is enabled.
        
        Args:
            feature: Feature name
            
        Returns:
            True if feature is enabled
        """
        return self.get(f"{feature}_enabled", False)
    
    def get_all(self) -> Dict[str, Any]:
        """Get all configuration values."""
        return self._config.copy()
    
    def reload(self):
        """Reload configuration from file and environment."""
        self._load_config()
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration."""
        return {
            "level": self.get("log_level", "INFO"),
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            "file": "logs/app.log",
            "max_size": 10 * 1024 * 1024,  # 10MB
            "backup_count": 5
        }
    
    def get_database_config(self) -> Dict[str, Any]:
        """Get database configuration."""
        return {
            "url": self.get("database_url"),
            "pool_size": 10,
            "max_overflow": 20,
            "pool_timeout": 30,
            "pool_recycle": 3600
        }
    
    def get_cache_config(self) -> Dict[str, Any]:
        """Get cache configuration."""
        return {
            "enabled": self.get("cache_enabled", True),
            "ttl": self.get("cache_ttl", 3600),
            "max_size": 1000,
            "backend": "memory"  # or "redis", "memcached"
        }
    
    def validate_api_keys(self) -> Dict[str, bool]:
        """Validate API keys configuration."""
        api_keys = {
            "unsplash": bool(self.get("unsplash_access_key")),
            "news_api": bool(self.get("news_api_key")),
            "google": bool(self.get("google_api_key"))
        }
        
        missing_keys = [key for key, has_key in api_keys.items() if not has_key]
        if missing_keys:
            logger.warning(f"⚠️ Missing API keys: {', '.join(missing_keys)}")
        
        return api_keys
    
    def get_environment_info(self) -> Dict[str, Any]:
        """Get environment information."""
        return {
            "app_name": self.get("app_name"),
            "version": self.get("version"),
            "debug": self.get("debug"),
            "environment": os.getenv("ENVIRONMENT", "development"),
            "python_version": os.sys.version,
            "platform": os.sys.platform
        } 