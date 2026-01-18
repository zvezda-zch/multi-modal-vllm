from PIL import Image
from io import BytesIO
import requests
from loguru import logger
from typing import Optional, Tuple
from urllib.parse import urlparse
import base64
import re

from utils.s3_handler import S3Handler


class MediaLoader:
    """统一的媒体资源加载器，支持多种来源"""
    
    def __init__(self, s3_handler: Optional[S3Handler] = None):
        """初始化媒体加载器"""
        self.s3_handler = s3_handler
        self.s3_credentials = None  # 存储 S3 凭证用于动态创建 handler
    
    def set_s3_handler(self, s3_handler: S3Handler):
        """设置 S3 处理器"""
        self.s3_handler = s3_handler
    
    def set_s3_credentials(self, access_key_id: str, access_key_secret: str, use_internal: bool = False):
        """
        设置 S3 凭证（用于动态创建 handler）
        
        入参:
            access_key_id: str - AccessKeyID
            access_key_secret: str - AccessKeySecret
            use_internal: bool - 是否使用内网
        """
        self.s3_credentials = {
            "access_key_id": access_key_id,
            "access_key_secret": access_key_secret,
            "use_internal": use_internal
        }
        logger.info("S3 credentials set, will auto-detect endpoint and bucket from URLs")
    
    def load_image(self, url: str) -> Image.Image:
        """
        从URL加载图片
        
        入参:
            url: str - 图片URL
            支持格式:
            - https://obs-sh22.cucloud.cn/multimodel/dog.jpg (S3 HTTP URL - 自动解析)
            - s3://multimodel/dog.jpg (S3 协议)
            - https://example.com/image.jpg (普通HTTP)
            - file:///path/to/image.jpg (本地文件)
            - data:image/png;base64,... (Base64)
            
        出参:
            PIL.Image - 加载的图片对象
        """
        # S3 协议
        if url.startswith("s3://"):
            return self._load_from_s3_protocol(url)
        
        # HTTP/HTTPS URL
        elif url.startswith("http://") or url.startswith("https://"):
            return self._load_from_http(url)
        
        # 本地文件
        elif url.startswith("file://"):
            return self._load_from_file(url)
        
        # Base64
        elif url.startswith("data:image"):
            return self._load_from_base64(url)
        
        # 默认当作本地路径
        else:
            return self._load_from_file(url)
    
    def load_audio(self, url: str) -> tuple:
        """从URL加载音频"""
        local_path = self._download_to_temp(url)
        
        try:
            import librosa
            audio, sr = librosa.load(local_path, sr=16000)
            return (audio, sr)
        except ImportError:
            logger.error("librosa not installed. Install with: pip install librosa")
            raise
    
    def load_video(self, url: str) -> str:
        """从URL加载视频（返回本地路径）"""
        return self._download_to_temp(url)
    
    def _parse_s3_url_info(self, url: str) -> Tuple[str, str, str]:
        """
        从 S3 HTTP URL 中解析出 endpoint、bucket 和 object_key
        
        入参:
            url: str - S3 HTTP URL
            例如: https://obs-sh22.cucloud.cn/multimodel/dog_and_girl.jpeg
            
        出参:
            tuple - (endpoint, bucket_name, object_key)
            例如: ("obs-sh22.cucloud.cn", "multimodel", "dog_and_girl.jpeg")
            
        支持格式:
            1. https://endpoint/bucket/key
               例如: https://obs-sh22.cucloud.cn/multimodel/dog.jpg
               -> ("obs-sh22.cucloud.cn", "multimodel", "dog.jpg")
            
            2. https://bucket.endpoint/key
               例如: https://multimodel.obs-sh22.cucloud.cn/dog.jpg
               -> ("obs-sh22.cucloud.cn", "multimodel", "dog.jpg")
        """
        parsed = urlparse(url)
        hostname = parsed.hostname
        path = parsed.path.lstrip('/')
        
        # 格式1: https://endpoint/bucket/key
        # 判断依据: path 中有多个部分
        if '/' in path:
            parts = path.split('/', 1)
            potential_bucket = parts[0]
            potential_key = parts[1]
            
            # 检查第一部分是否看起来像 bucket 名称
            # bucket 名称通常是小写字母、数字、短横线
            if re.match(r'^[a-z0-9][a-z0-9\-]*[a-z0-9]$', potential_bucket):
                endpoint = hostname
                bucket_name = potential_bucket
                object_key = potential_key
                logger.info(f"Parsed S3 URL (format 1): endpoint={endpoint}, bucket={bucket_name}, key={object_key}")
                return (endpoint, bucket_name, object_key)
        
        # 格式2: https://bucket.endpoint/key
        # 判断依据: hostname 包含多个点，第一部分是 bucket
        if hostname and hostname.count('.') >= 2:
            parts = hostname.split('.', 1)
            potential_bucket = parts[0]
            potential_endpoint = parts[1]
            
            # bucket 名称通常是小写字母、数字、短横线
            if re.match(r'^[a-z0-9][a-z0-9\-]*[a-z0-9]$', potential_bucket):
                endpoint = potential_endpoint
                bucket_name = potential_bucket
                object_key = path
                logger.info(f"Parsed S3 URL (format 2): endpoint={endpoint}, bucket={bucket_name}, key={object_key}")
                return (endpoint, bucket_name, object_key)
        
        # 如果都不匹配，抛出异常
        raise ValueError(f"Cannot parse S3 URL format: {url}")
    
    def _is_potential_s3_url(self, url: str) -> bool:
        """
        判断 URL 是否可能是 S3 URL
        
        判断依据:
            1. 域名包含常见的对象存储关键词 (obs, oss, s3, cos 等)
            2. 或者路径格式符合 /bucket/key 的模式
        """
        url_lower = url.lower()
        
        # 常见对象存储服务的关键词
        s3_keywords = ['obs', 'oss', 's3', 'cos', 'storage', 'amazonaws']
        
        for keyword in s3_keywords:
            if keyword in url_lower:
                return True
        
        # 检查路径格式: /bucket/key/...
        parsed = urlparse(url)
        path = parsed.path.lstrip('/')
        if '/' in path:
            parts = path.split('/', 1)
            # 第一部分看起来像 bucket 名称
            if re.match(r'^[a-z0-9][a-z0-9\-]*[a-z0-9]$', parts[0]):
                return True
        
        return False
    
    def _get_or_create_s3_handler(self, url: str) -> S3Handler:
        """
        获取或创建 S3Handler
        
        入参:
            url: str - S3 URL (用于解析 endpoint 和 bucket)
            
        出参:
            S3Handler - S3 处理器实例
        """
        # 如果已经有 s3_handler，直接返回
        if self.s3_handler:
            return self.s3_handler
        
        # 如果没有凭证，无法创建
        if not self.s3_credentials:
            raise ValueError("S3 credentials not set. Cannot create S3Handler.")
        
        # 从 URL 解析 endpoint 和 bucket
        endpoint, bucket_name, _ = self._parse_s3_url_info(url)
        
        # 动态创建 S3Handler
        from utils.s3_handler import S3Handler
        
        logger.info(f"Creating S3Handler: endpoint={endpoint}, bucket={bucket_name}")
        s3_handler = S3Handler(
            access_key_id=self.s3_credentials["access_key_id"],
            access_key_secret=self.s3_credentials["access_key_secret"],
            endpoint=endpoint,
            bucket_name=bucket_name,
            use_internal=self.s3_credentials.get("use_internal", False)
        )
        
        # 缓存这个 handler（同一个 endpoint+bucket 可以复用）
        self.s3_handler = s3_handler
        
        return s3_handler
    
    def _load_from_s3_protocol(self, url: str) -> Image.Image:
        """从 S3 协议 URL 加载图片"""
        if self.s3_handler is None:
            raise ValueError("S3 handler not initialized. Please provide s3_config in request.")
        
        try:
            url_path = url.replace("s3://", "")
            
            if "/" in url_path:
                parts = url_path.split("/", 1)
                bucket = parts[0]
                object_key = parts[1]
                
                if bucket != self.s3_handler.bucket_name:
                    logger.warning(
                        f"S3 URL bucket '{bucket}' differs from configured bucket '{self.s3_handler.bucket_name}'. "
                        f"Using configured bucket."
                    )
                    object_key = url_path
                else:
                    object_key = parts[1]
            else:
                object_key = url_path
            
            logger.info(f"Loading image from S3 protocol: bucket={self.s3_handler.bucket_name}, key={object_key}")
            image = self.s3_handler.download_as_image(object_key)
            return image
            
        except Exception as e:
            logger.error(f"Failed to load image from S3 protocol {url}: {e}")
            raise ValueError(f"Failed to load image from S3: {e}")
    
    def _load_from_http(self, url: str) -> Image.Image:
        """从 HTTP/HTTPS URL 加载图片"""
        # 检查是否可能是 S3 URL
        if self._is_potential_s3_url(url):
            # 尝试作为 S3 URL 处理
            try:
                # 获取或创建 S3Handler
                s3_handler = self._get_or_create_s3_handler(url)
                
                # 解析 object_key
                _, _, object_key = self._parse_s3_url_info(url)
                
                logger.info(f"Loading image from S3 HTTP URL: bucket={s3_handler.bucket_name}, key={object_key}")
                image = s3_handler.download_as_image(object_key)
                return image
                
            except Exception as e:
                logger.warning(f"Failed to load as S3 URL, falling back to HTTP download: {e}")
                # 降级为普通 HTTP 下载
        
        # 普通 HTTP 下载
        logger.info(f"Loading image from HTTP: {url}")
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    
    def _load_from_file(self, url: str) -> Image.Image:
        """从本地文件加载图片"""
        local_path = url.replace("file://", "") if url.startswith("file://") else url
        logger.info(f"Loading image from file: {local_path}")
        return Image.open(local_path).convert("RGB")
    
    def _load_from_base64(self, url: str) -> Image.Image:
        """从 Base64 编码加载图片"""
        logger.info("Loading image from base64")
        header, data = url.split(",", 1)
        image_data = base64.b64decode(data)
        return Image.open(BytesIO(image_data)).convert("RGB")
    
    def _download_to_temp(self, url: str) -> str:
        """下载资源到临时目录"""
        import os
        from utils.file_handler import FileHandler
        
        file_handler = FileHandler()
        
        # S3 协议
        if url.startswith("s3://"):
            if self.s3_handler is None:
                raise ValueError("S3 handler not initialized")
            
            url_path = url.replace("s3://", "")
            if "/" in url_path:
                parts = url_path.split("/", 1)
                object_key = parts[1] if parts[0] == self.s3_handler.bucket_name else url_path
            else:
                object_key = url_path
            
            local_path = file_handler.prepare_input_file(url, "temp")
            return self.s3_handler.download_file(object_key, local_path)
        
        # HTTP/HTTPS - 检查是否是 S3 URL
        elif url.startswith("http://") or url.startswith("https://"):
            if self._is_potential_s3_url(url):
                try:
                    s3_handler = self._get_or_create_s3_handler(url)
                    _, _, object_key = self._parse_s3_url_info(url)
                    local_path = file_handler.prepare_input_file(url, "temp")
                    return s3_handler.download_file(object_key, local_path)
                except Exception as e:
                    logger.warning(f"Failed to download via S3, falling back to HTTP: {e}")
            
            # 普通 HTTP 下载
            return file_handler.prepare_input_file(url, "temp")
        
        # 本地文件
        elif url.startswith("file://"):
            return url.replace("file://", "")
        
        # 默认本地路径
        else:
            return url