import os
import base64
import requests
from typing import Any, Tuple, Optional
from config import INPUT_PATH, OUTPUT_PATH

class FileHandler:
    """文件处理工具类"""
    
    @staticmethod
    def prepare_input_file(url: str, file_type: str) -> str:
        """
        处理输入文件,统一转换为本地路径
        
        入参:
            url: str - 文件URL/本地路径/base64字符串
            file_type: str - 文件类型 "image"/"audio"/"video"
            
        出参:
            str - 本地文件路径
            
        功能:
            1. 如果是file://开头,直接返回路径
            2. 如果是http://开头,下载到INPUT_PATH
            3. 如果是base64,解码保存到INPUT_PATH
        """
        os.makedirs(INPUT_PATH, exist_ok=True)
        
        # 本地文件
        if url.startswith("file://"):
            return url.replace("file://", "")
        
        # 网络文件
        if url.startswith("http://") or url.startswith("https://"):
            # 提取扩展名
            ext = url.split('.')[-1].split('?')[0]
            local_path = os.path.join(INPUT_PATH, f"temp_{file_type}.{ext}")
            # 把文件从http下载到本地，Qwen2.5VL与其余三种保持一致
            response = requests.get(url)
            with open(local_path, 'wb') as f:
                f.write(response.content)
            return local_path
        
        # Base64编码
        if url.startswith("data:"):
            header, data = url.split(",", 1)
            ext = header.split(';')[0].split('/')[-1]
            local_path = os.path.join(INPUT_PATH, f"temp_{file_type}.{ext}")
            with open(local_path, 'wb') as f:
                f.write(base64.b64decode(data))
            return local_path
        
        raise ValueError(f"Unsupported file format: {url}")
    
    @staticmethod
    def save_output_file(content: Any, filename: str) -> str:
        """
        保存输出文件
        
        入参:
            content: Any - 文件内容(图片/视频对象)
            filename: str - 文件名
            
        出参:
            str - 保存后的文件路径
        """
        os.makedirs(OUTPUT_PATH, exist_ok=True)
        output_path = os.path.join(OUTPUT_PATH, filename)
        
        # 根据content类型保存(PIL Image, Tensor等)
        if hasattr(content, 'save'):
            content.save(output_path)
        
        return output_path