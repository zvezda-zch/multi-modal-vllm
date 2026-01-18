import boto3
from botocore.client import Config
from botocore.exceptions import ClientError
from loguru import logger
from typing import Optional, Dict, Any
import os
from io import BytesIO
from PIL import Image


class S3Handler:
    """S3 对象存储处理器"""
    
    def __init__(
        self,
        access_key_id: str,
        access_key_secret: str,
        endpoint: str,
        bucket_name: str,
        use_internal: bool = False
    ):
        """
        初始化 S3 客户端
        
        入参:
            access_key_id: str - AccessKeyID
            access_key_secret: str - AccessKeySecret
            endpoint: str - 端点地址 (如: obs-sh22.cucloud.cn)
            bucket_name: str - Bucket 名称
            use_internal: bool - 是否使用内网地址
        """
        self.access_key_id = access_key_id
        self.access_key_secret = access_key_secret
        self.bucket_name = bucket_name
        
        # 根据是否使用内网选择端点
        if use_internal and "-internal" not in endpoint:
            self.endpoint = endpoint.replace(".cucloud.cn", "-internal.cucloud.cn")
        else:
            self.endpoint = endpoint
        
        # 创建 S3 客户端
        self.s3_client = boto3.client(
            's3',
            aws_access_key_id=self.access_key_id,
            aws_secret_access_key=self.access_key_secret,
            endpoint_url=f"https://{self.endpoint}",
            config=Config(signature_version='s3v4')
        )
        
        logger.info(f"S3Handler initialized: endpoint={self.endpoint}, bucket={self.bucket_name}")
    
    def download_file(self, object_key: str, local_path: Optional[str] = None) -> str:
        """
        从 S3 下载文件到本地
        
        入参:
            object_key: str - S3 对象键 (如: images/test.jpg)
            local_path: str - 本地保存路径 (可选,默认保存到临时目录)
            
        出参:
            str - 本地文件路径
        """
        try:
            if local_path is None:
                # 默认保存到 /mnt/hcufs/input
                local_path = f"/mnt/hcufs/input/{os.path.basename(object_key)}"
            
            # 确保目录存在
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            
            # 下载文件
            self.s3_client.download_file(self.bucket_name, object_key, local_path)
            logger.info(f"Downloaded {object_key} to {local_path}")
            
            return local_path
            
        except ClientError as e:
            logger.error(f"Failed to download {object_key}: {e}")
            raise
    
    def download_as_bytes(self, object_key: str) -> bytes:
        """
        从 S3 下载文件为字节流
        
        入参:
            object_key: str - S3 对象键
            
        出参:
            bytes - 文件内容字节流
        """
        try:
            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=object_key)
            file_bytes = response['Body'].read()
            logger.info(f"Downloaded {object_key} as bytes, size: {len(file_bytes)}")
            return file_bytes
            
        except ClientError as e:
            logger.error(f"Failed to download {object_key} as bytes: {e}")
            raise
    
    def download_as_image(self, object_key: str) -> Image.Image:
        """
        从 S3 下载图片并转换为 PIL.Image 对象
        
        入参:
            object_key: str - S3 对象键
            
        出参:
            PIL.Image - 图片对象
        """
        try:
            file_bytes = self.download_as_bytes(object_key)
            image = Image.open(BytesIO(file_bytes)).convert("RGB")
            logger.info(f"Loaded image {object_key}, size: {image.size}")
            return image
            
        except Exception as e:
            logger.error(f"Failed to load image {object_key}: {e}")
            raise
    
    def upload_file(self, local_path: str, object_key: Optional[str] = None) -> str:
        """
        上传本地文件到 S3
        
        入参:
            local_path: str - 本地文件路径
            object_key: str - S3 对象键 (可选,默认使用文件名)
            
        出参:
            str - 上传后的 S3 URL
        """
        try:
            if object_key is None:
                object_key = os.path.basename(local_path)
            
            self.s3_client.upload_file(local_path, self.bucket_name, object_key)
            
            # 生成访问 URL
            url = f"https://{self.bucket_name}.{self.endpoint}/{object_key}"
            logger.info(f"Uploaded {local_path} to {url}")
            
            return url
            
        except ClientError as e:
            logger.error(f"Failed to upload {local_path}: {e}")
            raise
    
    def upload_bytes(self, file_bytes: bytes, object_key: str, content_type: str = None) -> str:
        """
        上传字节流到 S3
        
        入参:
            file_bytes: bytes - 文件内容
            object_key: str - S3 对象键
            content_type: str - 内容类型 (如: image/png, video/mp4)
            
        出参:
            str - 上传后的 S3 URL
        """
        try:
            extra_args = {}
            if content_type:
                extra_args['ContentType'] = content_type
            
            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=object_key,
                Body=file_bytes,
                **extra_args
            )
            
            url = f"https://{self.bucket_name}.{self.endpoint}/{object_key}"
            logger.info(f"Uploaded bytes to {url}, size: {len(file_bytes)}")
            
            return url
            
        except ClientError as e:
            logger.error(f"Failed to upload bytes to {object_key}: {e}")
            raise
    
    def upload_image(self, image: Image.Image, object_key: str, format: str = "PNG") -> str:
        """
        上传 PIL.Image 对象到 S3
        
        入参:
            image: PIL.Image - 图片对象
            object_key: str - S3 对象键
            format: str - 图片格式 (PNG, JPEG 等)
            
        出参:
            str - 上传后的 S3 URL
        """
        try:
            # 将图片转换为字节流
            buffer = BytesIO()
            image.save(buffer, format=format)
            buffer.seek(0)
            
            content_type = f"image/{format.lower()}"
            return self.upload_bytes(buffer.getvalue(), object_key, content_type)
            
        except Exception as e:
            logger.error(f"Failed to upload image to {object_key}: {e}")
            raise
    
    def delete_file(self, object_key: str) -> bool:
        """
        删除 S3 中的文件
        
        入参:
            object_key: str - S3 对象键
            
        出参:
            bool - 是否删除成功
        """
        try:
            self.s3_client.delete_object(Bucket=self.bucket_name, Key=object_key)
            logger.info(f"Deleted {object_key}")
            return True
            
        except ClientError as e:
            logger.error(f"Failed to delete {object_key}: {e}")
            return False
    
    def file_exists(self, object_key: str) -> bool:
        """
        检查 S3 中的文件是否存在
        
        入参:
            object_key: str - S3 对象键
            
        出参:
            bool - 文件是否存在
        """
        try:
            self.s3_client.head_object(Bucket=self.bucket_name, Key=object_key)
            return True
        except ClientError:
            return False
    
    def list_files(self, prefix: str = "") -> list:
        """
        列出 S3 中的文件
        
        入参:
            prefix: str - 前缀过滤 (如: images/)
            
        出参:
            list - 文件键列表
        """
        try:
            response = self.s3_client.list_objects_v2(
                Bucket=self.bucket_name,
                Prefix=prefix
            )
            
            if 'Contents' in response:
                files = [obj['Key'] for obj in response['Contents']]
                logger.info(f"Listed {len(files)} files with prefix '{prefix}'")
                return files
            else:
                return []
                
        except ClientError as e:
            logger.error(f"Failed to list files: {e}")
            return []


# 全局 S3 处理器实例
_s3_handler: Optional[S3Handler] = None

def create_s3_handler(s3_config: Dict[str, Any]) -> S3Handler:
    """
    根据配置创建 S3 处理器实例
    
    入参:
        s3_config: dict - S3 配置字典
            {
                "access_key_id": str,
                "access_key_secret": str,
                "endpoint": str,
                "bucket_name": str,
                "use_internal": bool (可选)
            }
    
    出参:
        S3Handler - S3 处理器实例
    """
    return S3Handler(
        access_key_id=s3_config["access_key_id"],
        access_key_secret=s3_config["access_key_secret"],
        endpoint=s3_config["endpoint"],
        bucket_name=s3_config["bucket_name"],
        use_internal=s3_config.get("use_internal", False)
    )