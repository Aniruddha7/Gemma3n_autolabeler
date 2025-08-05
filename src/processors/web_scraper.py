"""
Web Scraper for Gemma 3n Auto Labeler

Automatically downloads text and image data from various sources:
- Google search results
- Bing search results
- Unsplash for images
- News APIs
- Social media platforms
"""

import asyncio
import aiohttp
import logging
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import json
import re
import time
import random
from urllib.parse import urljoin, urlparse, quote
import tempfile
import os

# Web scraping libraries
import requests
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

# Image processing
from PIL import Image
import io

logger = logging.getLogger(__name__)

class WebScraper:
    """
    Web scraper for automatically collecting text and image data.
    """
    
    def __init__(self):
        """Initialize the web scraper."""
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
        
        # API keys (should be configured via environment variables)
        self.unsplash_access_key = os.getenv('UNSPLASH_ACCESS_KEY', '')
        self.news_api_key = os.getenv('NEWS_API_KEY', '')
        
        # Rate limiting
        self.request_delay = 1.0  # seconds between requests
        self.last_request_time = 0
        
        # Temporary files for cleanup
        self.temp_files = []
        
        logger.info("✅ Web scraper initialized successfully")
    
    async def scrape_data(self, query: str, data_type: str = "text", 
                         source: str = "google", max_results: int = 10) -> Dict[str, Any]:
        """
        Scrape data from the web based on query.
        
        Args:
            query: Search query
            data_type: Type of data to scrape (text, image, both)
            source: Source to scrape from
            max_results: Maximum number of results
            
        Returns:
            Dictionary with scraped data
        """
        try:
            results = {
                "query": query,
                "data_type": data_type,
                "source": source,
                "total_results": 0,
                "text_data": [],
                "image_data": [],
                "errors": []
            }
            
            # Create temporary directory for downloads
            temp_dir = tempfile.mkdtemp(prefix="scraper_")
            self.temp_files.append(temp_dir)
            
            if data_type in ["text", "both"]:
                text_results = await self._scrape_text(query, source, max_results, temp_dir)
                results["text_data"] = text_results["data"]
                results["errors"].extend(text_results["errors"])
                results["total_results"] += len(text_results["data"])
            
            if data_type in ["image", "both"]:
                image_results = await self._scrape_images(query, source, max_results, temp_dir)
                results["image_data"] = image_results["data"]
                results["errors"].extend(image_results["errors"])
                results["total_results"] += len(image_results["data"])
            
            # Add metadata
            results["scraped_at"] = time.time()
            results["temp_directory"] = temp_dir
            
            logger.info(f"✅ Scraped {results['total_results']} items for query: {query}")
            return results
            
        except Exception as e:
            logger.error(f"❌ Error scraping data: {e}")
            return {
                "query": query,
                "data_type": data_type,
                "source": source,
                "error": str(e),
                "total_results": 0,
                "text_data": [],
                "image_data": []
            }
    
    async def _scrape_text(self, query: str, source: str, max_results: int, temp_dir: str) -> Dict[str, Any]:
        """Scrape text data from specified source."""
        try:
            if source == "google":
                return await self._scrape_google_text(query, max_results, temp_dir)
            elif source == "bing":
                return await self._scrape_bing_text(query, max_results, temp_dir)
            elif source == "news":
                return await self._scrape_news_text(query, max_results, temp_dir)
            else:
                return {"data": [], "errors": [f"Unsupported text source: {source}"]}
                
        except Exception as e:
            logger.error(f"Error scraping text from {source}: {e}")
            return {"data": [], "errors": [str(e)]}
    
    async def _scrape_images(self, query: str, source: str, max_results: int, temp_dir: str) -> Dict[str, Any]:
        """Scrape image data from specified source."""
        try:
            if source == "unsplash":
                return await self._scrape_unsplash_images(query, max_results, temp_dir)
            elif source == "google":
                return await self._scrape_google_images(query, max_results, temp_dir)
            elif source == "bing":
                return await self._scrape_bing_images(query, max_results, temp_dir)
            else:
                return {"data": [], "errors": [f"Unsupported image source: {source}"]}
                
        except Exception as e:
            logger.error(f"Error scraping images from {source}: {e}")
            return {"data": [], "errors": [str(e)]}
    
    async def _scrape_google_text(self, query: str, max_results: int, temp_dir: str) -> Dict[str, Any]:
        """Scrape text from Google search results."""
        try:
            # Use Google Custom Search API or web scraping
            search_url = f"https://www.google.com/search?q={quote(query)}&num={max_results}"
            
            await self._rate_limit()
            response = self.session.get(search_url)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Extract search results
            results = []
            search_results = soup.find_all('div', class_='g')
            
            for i, result in enumerate(search_results[:max_results]):
                try:
                    title_elem = result.find('h3')
                    snippet_elem = result.find('div', class_='VwiC3b')
                    link_elem = result.find('a')
                    
                    if title_elem and snippet_elem:
                        title = title_elem.get_text().strip()
                        snippet = snippet_elem.get_text().strip()
                        link = link_elem.get('href') if link_elem else ""
                        
                        # Save to file
                        filename = f"google_text_{i+1}.txt"
                        filepath = os.path.join(temp_dir, filename)
                        
                        with open(filepath, 'w', encoding='utf-8') as f:
                            f.write(f"Title: {title}\n\n")
                            f.write(f"Content: {snippet}\n\n")
                            f.write(f"Source: {link}\n")
                        
                        results.append({
                            "title": title,
                            "content": snippet,
                            "source": link,
                            "file_path": filepath,
                            "source_type": "google_search"
                        })
                        
                except Exception as e:
                    logger.warning(f"Error processing Google result {i}: {e}")
                    continue
            
            return {"data": results, "errors": []}
            
        except Exception as e:
            logger.error(f"Error scraping Google text: {e}")
            return {"data": [], "errors": [str(e)]}
    
    async def _scrape_google_images(self, query: str, max_results: int, temp_dir: str) -> Dict[str, Any]:
        """Scrape images from Google search results."""
        try:
            # Use Google Images search
            search_url = f"https://www.google.com/search?q={quote(query)}&tbm=isch&num={max_results}"
            
            await self._rate_limit()
            response = self.session.get(search_url)
            response.raise_for_status()
            
            # Extract image URLs from the page
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Find image containers
            image_results = []
            img_pattern = re.compile(r'\["(https://[^"]+\.(?:jpg|jpeg|png|gif))"')
            matches = img_pattern.findall(response.text)
            
            for i, img_url in enumerate(matches[:max_results]):
                try:
                    # Download image
                    await self._rate_limit()
                    img_response = self.session.get(img_url, timeout=10)
                    img_response.raise_for_status()
                    
                    # Save image
                    filename = f"google_image_{i+1}.jpg"
                    filepath = os.path.join(temp_dir, filename)
                    
                    with open(filepath, 'wb') as f:
                        f.write(img_response.content)
                    
                    # Verify image
                    try:
                        with Image.open(filepath) as img:
                            img.verify()
                        
                        image_results.append({
                            "url": img_url,
                            "file_path": filepath,
                            "source_type": "google_images",
                            "query": query
                        })
                        
                    except Exception:
                        # Invalid image, remove file
                        os.remove(filepath)
                        continue
                        
                except Exception as e:
                    logger.warning(f"Error downloading image {i}: {e}")
                    continue
            
            return {"data": image_results, "errors": []}
            
        except Exception as e:
            logger.error(f"Error scraping Google images: {e}")
            return {"data": [], "errors": [str(e)]}
    
    async def _scrape_unsplash_images(self, query: str, max_results: int, temp_dir: str) -> Dict[str, Any]:
        """Scrape images from Unsplash."""
        try:
            if not self.unsplash_access_key:
                return {"data": [], "errors": ["Unsplash API key not configured"]}
            
            # Use Unsplash API
            api_url = f"https://api.unsplash.com/search/photos"
            params = {
                "query": query,
                "per_page": max_results,
                "client_id": self.unsplash_access_key
            }
            
            await self._rate_limit()
            response = self.session.get(api_url, params=params)
            response.raise_for_status()
            
            data = response.json()
            results = []
            
            for i, photo in enumerate(data.get("results", [])[:max_results]):
                try:
                    # Get download URL
                    download_url = photo["urls"]["regular"]
                    
                    # Download image
                    await self._rate_limit()
                    img_response = self.session.get(download_url, timeout=10)
                    img_response.raise_for_status()
                    
                    # Save image
                    filename = f"unsplash_image_{i+1}.jpg"
                    filepath = os.path.join(temp_dir, filename)
                    
                    with open(filepath, 'wb') as f:
                        f.write(img_response.content)
                    
                    results.append({
                        "url": download_url,
                        "file_path": filepath,
                        "source_type": "unsplash",
                        "query": query,
                        "photographer": photo.get("user", {}).get("name", "Unknown"),
                        "description": photo.get("description", "")
                    })
                    
                except Exception as e:
                    logger.warning(f"Error downloading Unsplash image {i}: {e}")
                    continue
            
            return {"data": results, "errors": []}
            
        except Exception as e:
            logger.error(f"Error scraping Unsplash images: {e}")
            return {"data": [], "errors": [str(e)]}
    
    async def _scrape_news_text(self, query: str, max_results: int, temp_dir: str) -> Dict[str, Any]:
        """Scrape news articles."""
        try:
            if not self.news_api_key:
                return {"data": [], "errors": ["News API key not configured"]}
            
            # Use News API
            api_url = "https://newsapi.org/v2/everything"
            params = {
                "q": query,
                "apiKey": self.news_api_key,
                "pageSize": max_results,
                "language": "en",
                "sortBy": "relevancy"
            }
            
            await self._rate_limit()
            response = self.session.get(api_url, params=params)
            response.raise_for_status()
            
            data = response.json()
            results = []
            
            for i, article in enumerate(data.get("articles", [])[:max_results]):
                try:
                    title = article.get("title", "")
                    content = article.get("content", "")
                    url = article.get("url", "")
                    source = article.get("source", {}).get("name", "")
                    
                    # Save to file
                    filename = f"news_article_{i+1}.txt"
                    filepath = os.path.join(temp_dir, filename)
                    
                    with open(filepath, 'w', encoding='utf-8') as f:
                        f.write(f"Title: {title}\n\n")
                        f.write(f"Content: {content}\n\n")
                        f.write(f"Source: {source}\n")
                        f.write(f"URL: {url}\n")
                    
                    results.append({
                        "title": title,
                        "content": content,
                        "source": source,
                        "url": url,
                        "file_path": filepath,
                        "source_type": "news_api"
                    })
                    
                except Exception as e:
                    logger.warning(f"Error processing news article {i}: {e}")
                    continue
            
            return {"data": results, "errors": []}
            
        except Exception as e:
            logger.error(f"Error scraping news: {e}")
            return {"data": [], "errors": [str(e)]}
    
    async def _scrape_bing_text(self, query: str, max_results: int, temp_dir: str) -> Dict[str, Any]:
        """Scrape text from Bing search results."""
        try:
            search_url = f"https://www.bing.com/search?q={quote(query)}&count={max_results}"
            
            await self._rate_limit()
            response = self.session.get(search_url)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            results = []
            search_results = soup.find_all('li', class_='b_algo')
            
            for i, result in enumerate(search_results[:max_results]):
                try:
                    title_elem = result.find('h2')
                    snippet_elem = result.find('p')
                    link_elem = result.find('a')
                    
                    if title_elem and snippet_elem:
                        title = title_elem.get_text().strip()
                        snippet = snippet_elem.get_text().strip()
                        link = link_elem.get('href') if link_elem else ""
                        
                        # Save to file
                        filename = f"bing_text_{i+1}.txt"
                        filepath = os.path.join(temp_dir, filename)
                        
                        with open(filepath, 'w', encoding='utf-8') as f:
                            f.write(f"Title: {title}\n\n")
                            f.write(f"Content: {snippet}\n\n")
                            f.write(f"Source: {link}\n")
                        
                        results.append({
                            "title": title,
                            "content": snippet,
                            "source": link,
                            "file_path": filepath,
                            "source_type": "bing_search"
                        })
                        
                except Exception as e:
                    logger.warning(f"Error processing Bing result {i}: {e}")
                    continue
            
            return {"data": results, "errors": []}
            
        except Exception as e:
            logger.error(f"Error scraping Bing text: {e}")
            return {"data": [], "errors": [str(e)]}
    
    async def _scrape_bing_images(self, query: str, max_results: int, temp_dir: str) -> Dict[str, Any]:
        """Scrape images from Bing search results."""
        try:
            search_url = f"https://www.bing.com/images/search?q={quote(query)}&count={max_results}"
            
            await self._rate_limit()
            response = self.session.get(search_url)
            response.raise_for_status()
            
            # Extract image URLs
            soup = BeautifulSoup(response.text, 'html.parser')
            
            image_results = []
            img_elements = soup.find_all('img', class_='mimg')
            
            for i, img_elem in enumerate(img_elements[:max_results]):
                try:
                    img_url = img_elem.get('src')
                    if not img_url or not img_url.startswith('http'):
                        continue
                    
                    # Download image
                    await self._rate_limit()
                    img_response = self.session.get(img_url, timeout=10)
                    img_response.raise_for_status()
                    
                    # Save image
                    filename = f"bing_image_{i+1}.jpg"
                    filepath = os.path.join(temp_dir, filename)
                    
                    with open(filepath, 'wb') as f:
                        f.write(img_response.content)
                    
                    # Verify image
                    try:
                        with Image.open(filepath) as img:
                            img.verify()
                        
                        image_results.append({
                            "url": img_url,
                            "file_path": filepath,
                            "source_type": "bing_images",
                            "query": query
                        })
                        
                    except Exception:
                        # Invalid image, remove file
                        os.remove(filepath)
                        continue
                        
                except Exception as e:
                    logger.warning(f"Error downloading Bing image {i}: {e}")
                    continue
            
            return {"data": image_results, "errors": []}
            
        except Exception as e:
            logger.error(f"Error scraping Bing images: {e}")
            return {"data": [], "errors": [str(e)]}
    
    async def _rate_limit(self):
        """Implement rate limiting between requests."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.request_delay:
            await asyncio.sleep(self.request_delay - time_since_last)
        
        self.last_request_time = time.time()
    
    def cleanup_temp_files(self):
        """Clean up temporary files created during scraping."""
        for temp_dir in self.temp_files:
            try:
                if os.path.exists(temp_dir):
                    import shutil
                    shutil.rmtree(temp_dir)
                    logger.info(f"Cleaned up temporary directory: {temp_dir}")
            except Exception as e:
                logger.warning(f"Error cleaning up {temp_dir}: {e}")
        
        self.temp_files.clear()
    
    def get_supported_sources(self) -> Dict[str, List[str]]:
        """Get list of supported sources for different data types."""
        return {
            "text": ["google", "bing", "news"],
            "image": ["unsplash", "google", "bing"],
            "both": ["google", "bing"]
        }
    
    def get_source_info(self, source: str) -> Dict[str, Any]:
        """Get information about a specific source."""
        source_info = {
            "google": {
                "name": "Google Search",
                "description": "Web search results from Google",
                "requires_api_key": False,
                "rate_limit": "Moderate",
                "data_types": ["text", "image"]
            },
            "bing": {
                "name": "Bing Search",
                "description": "Web search results from Bing",
                "requires_api_key": False,
                "rate_limit": "Moderate",
                "data_types": ["text", "image"]
            },
            "unsplash": {
                "name": "Unsplash",
                "description": "High-quality stock photos",
                "requires_api_key": True,
                "rate_limit": "High",
                "data_types": ["image"]
            },
            "news": {
                "name": "News API",
                "description": "News articles from various sources",
                "requires_api_key": True,
                "rate_limit": "High",
                "data_types": ["text"]
            }
        }
        
        return source_info.get(source, {
            "name": "Unknown",
            "description": "Unknown source",
            "requires_api_key": False,
            "rate_limit": "Unknown",
            "data_types": []
        }) 