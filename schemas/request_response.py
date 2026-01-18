from pydantic import BaseModel, model_validator, Field
from typing import List, Optional, Dict, Any, Union


# === 请求相关 ===
class MessageContent(BaseModel):
    """消息内容项"""
    type: str
    text: Optional[str] = None
    image_url: Optional[Union[str, Dict[str, str]]] = None
    audio_url: Optional[Union[str, Dict[str, str]]] = None
    video: Optional[Dict[str, str]] = None


class Message(BaseModel):
    """单条消息"""
    role: str
    content: Union[str, List[MessageContent]]


class Parameters(BaseModel):
    """模型特定参数"""
    resolution: Optional[str] = None
    prompt_extend: Optional[bool] = False
    duration: Optional[int] = None
    audio: Optional[bool] = None
    aspect_ratio: Optional[str] = "16:9"
    num_inference_steps: Optional[int] = 50
    cfg_scale: Optional[float] = 4.0
    seed: Optional[int] = 42
    frame_num: Optional[int] = None


class ChatCompletionRequest(BaseModel):
    """统一请求格式"""
    model: str
    input: Optional[Union[str, Dict[str, Any]]] = None
    messages: Optional[List[Message]] = None
    max_tokens: Optional[int] = 100
    temperature: Optional[float] = 0.7
    parameters: Optional[Parameters] = Parameters()
    stream: Optional[bool] = False  # 默认不用
    
    @model_validator(mode='after')
    def check_input_or_messages(self):
        if self.input is None and self.messages is None:
            raise ValueError("Either 'input' or 'messages' must be provided")
        return self


# === 响应相关保持不变 ===
class Usage(BaseModel):
    """Token使用统计"""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ResponseMessage(BaseModel):
    """响应消息"""
    role: str = "assistant"
    content: str
    reasoning_content: Optional[str] = None
    tool_calls: List = []


class Choice(BaseModel):
    """响应选项"""
    index: int = 0
    message: ResponseMessage
    finish_reason: str = "stop"
    logprobs: Optional[Any] = None
    stop_reason: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    """统一响应格式"""
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Choice]
    usage: Usage


class ErrorResponse(BaseModel):
    """错误响应"""
    object: str = "error"
    message: str
    type: str
    param: Optional[str] = None
    code: int