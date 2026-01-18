from abc import ABC, abstractmethod
from schemas.request_response import ChatCompletionRequest, ChatCompletionResponse, Message, MessageContent
from typing import List, Any, Optional
from utils.media_loader import MediaLoader
from utils.s3_handler import S3Handler


class MultimodalBaseModel(ABC):
    """模型基类"""
    
    def __init__(self, model_config: dict):
        """初始化模型"""
        self.config = model_config
        self.model = None
        self.media_loader = MediaLoader()
    
    def set_s3_handler(self, s3_handler: S3Handler):
        """设置 S3 处理器（完整配置）"""
        self.media_loader.set_s3_handler(s3_handler)
    
    def set_s3_credentials(self, access_key_id: str, access_key_secret: str, use_internal: bool = False):
        """
        设置 S3 凭证（仅凭证，endpoint 和 bucket 从 URL 自动解析）
        
        入参:
            access_key_id: str
            access_key_secret: str
            use_internal: bool
        """
        self.media_loader.set_s3_credentials(access_key_id, access_key_secret, use_internal)
    
    @abstractmethod
    def load_model(self):
        """加载模型到内存"""
        pass
    
    @abstractmethod
    def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """生成响应"""
        pass
    
    def preprocess(self, request: ChatCompletionRequest) -> dict:
        """预处理请求"""
        return {}
    
    def postprocess(self, model_output: Any) -> ChatCompletionResponse:
        """后处理输出"""
        pass
    
    def normalize_input(self, request: ChatCompletionRequest) -> List[Message]:
        """统一输入格式: 将 input 转换为 messages 格式"""
        # 优先使用 input 字段
        if request.input is not None:
            if isinstance(request.input, str):
                # 纯文本prompt
                return [Message(
                    role="user",
                    content=[MessageContent(type="text", text=request.input)]
                )]
            elif isinstance(request.input, dict):
                # 结构化input
                content_items = []
                
                # 处理prompt
                if "prompt" in request.input:
                    content_items.append(
                        MessageContent(type="text", text=request.input["prompt"])
                    )
                
                # 处理image
                if "image" in request.input or "image_url" in request.input:
                    image_url = request.input.get("image") or request.input.get("image_url")
                    content_items.append(
                        MessageContent(type="image_url", image_url={"url": image_url})
                    )
                
                # 处理audio
                if "audio" in request.input or "audio_url" in request.input:
                    audio_url = request.input.get("audio") or request.input.get("audio_url")
                    content_items.append(
                        MessageContent(type="audio_url", audio_url={"url": audio_url})
                    )
                
                # 处理video
                if "video" in request.input or "video_url" in request.input:
                    video_url = request.input.get("video") or request.input.get("video_url")
                    content_items.append(
                        MessageContent(type="video", video={"url": video_url})
                    )
                
                return [Message(role="user", content=content_items)]
        
        # 降级到 messages 字段
        if request.messages:
            return request.messages
        
        raise ValueError("Neither 'input' nor 'messages' provided")