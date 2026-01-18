from vllm.sampling_params import SamplingParams
from models.base_model import MultimodalBaseModel
from schemas.request_response import *
import time
import uuid
from loguru import logger
from typing import AsyncGenerator


class Qwen25VLModel(MultimodalBaseModel):
    """Qwen2.5-VL 模型封装 (基于vLLM)"""
    
    def __init__(self, model_config: dict, engine_client):
        """初始化模型"""
        super().__init__(model_config)
        self.engine = engine_client
    
    def load_model(self):
        """加载模型到内存"""
        if self.engine is None:
            raise ValueError("vLLM engine not provided")
        logger.info("Qwen2.5-VL model ready (using vLLM engine)")
    
    def preprocess(self, request: ChatCompletionRequest) -> dict:
        """预处理 Qwen2.5-VL 请求"""
        # 统一输入格式
        messages = self.normalize_input(request)
        
        prompt_parts = []
        image_objects = []
        video_urls = []
        
        # 遍历消息提取内容
        for message in messages:
            role = message.role
            
            if isinstance(message.content, str):
                # 纯文本消息
                if role == "system":
                    prompt_parts.append(f"<|im_start|>system\n{message.content}<|im_end|>")
                elif role == "user":
                    prompt_parts.append(f"<|im_start|>user\n{message.content}<|im_end|>")
                elif role == "assistant":
                    prompt_parts.append(f"<|im_start|>assistant\n{message.content}<|im_end|>")
                    
            elif isinstance(message.content, list):
                # 多模态消息
                content_parts = []
                
                for item in message.content:
                    if item.type == "text":
                        content_parts.append(item.text)
                    elif item.type == "image_url":
                        url = item.image_url if isinstance(item.image_url, str) else item.image_url.get("url")
                        # 使用 MediaLoader 加载图片
                        try:
                            img = self.media_loader.load_image(url)
                            image_objects.append(img)
                            # 添加图片占位符
                            content_parts.append("<|vision_start|><|image_pad|><|vision_end|>")
                            logger.debug(f"Loaded image from {url}, size: {img.size}")
                        except Exception as e:
                            logger.error(f"Failed to load image from {url}: {e}")
                            raise ValueError(f"Failed to load image from {url}: {e}")
                    elif item.type == "video":
                        url = item.video.get("url")
                        video_path = self.media_loader.load_video(url)
                        video_urls.append(video_path)
                        content_parts.append("<|vision_start|><|video_pad|><|vision_end|>")
                
                # 组装消息
                content_text = "".join(content_parts)
                if role == "system":
                    prompt_parts.append(f"<|im_start|>system\n{content_text}<|im_end|>")
                elif role == "user":
                    prompt_parts.append(f"<|im_start|>user\n{content_text}<|im_end|>")
                elif role == "assistant":
                    prompt_parts.append(f"<|im_start|>assistant\n{content_text}<|im_end|>")
        
        # 添加 assistant 开始标记
        prompt_parts.append("<|im_start|>assistant\n")
        
        # 构造最终 prompt
        prompt = "\n".join(prompt_parts)
        
        # 构造多模态数据
        multi_modal_data = {}
        if image_objects:
            multi_modal_data["image"] = image_objects
        if video_urls:
            multi_modal_data["video"] = video_urls
        
        # 构造采样参数
        sampling_params = SamplingParams(
            temperature=request.temperature or 0.7,
            max_tokens=request.max_tokens or 100,
            top_p=0.9,
            stop=["<|im_end|>", "<|endoftext|>"]
        )
        
        logger.debug(f"Final prompt length: {len(prompt)}, Image count: {len(image_objects)}")
        
        return {
            "prompt": prompt,
            "multi_modal_data": multi_modal_data if multi_modal_data else None,
            "sampling_params": sampling_params
        }
    
    async def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """生成响应（非流式）"""
        # 预处理
        inputs = self.preprocess(request)
        
        # 生成request_id
        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        
        try:
            # 构造vLLM输入
            if inputs["multi_modal_data"]:
                vllm_request = {
                    "prompt": inputs["prompt"],
                    "multi_modal_data": inputs["multi_modal_data"]
                }
            else:
                vllm_request = inputs["prompt"]
            
            logger.debug(f"Calling vLLM engine...")
            
            # 调用vLLM生成
            result_generator = self.engine.generate(
                vllm_request,
                sampling_params=inputs["sampling_params"],
                request_id=request_id
            )
            
            # 遍历异步生成器获取最终结果
            final_output = None
            async for request_output in result_generator:
                final_output = request_output
            
            logger.debug(f"vLLM generation completed")
            
            # 解析输出
            if final_output and final_output.outputs:
                output = final_output.outputs[0]
                generated_text = output.text
                
                prompt_tokens = len(final_output.prompt_token_ids) if hasattr(final_output, 'prompt_token_ids') else 0
                completion_tokens = len(output.token_ids) if hasattr(output, 'token_ids') else 0
                finish_reason = output.finish_reason if hasattr(output, 'finish_reason') else "stop"
            else:
                generated_text = ""
                prompt_tokens = 0
                completion_tokens = 0
                finish_reason = "stop"
            
        except Exception as e:
            logger.error(f"vLLM generation error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise
        
        # 构造响应
        response = ChatCompletionResponse(
            id=request_id,
            created=int(time.time()),
            model=request.model,
            choices=[
                Choice(
                    index=0,
                    message=ResponseMessage(
                        role="assistant",
                        content=generated_text
                    ),
                    finish_reason=finish_reason
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens
            )
        )
        
        return response
    
    async def generate_stream(self, request: ChatCompletionRequest) -> AsyncGenerator[str, None]:
        """
        流式生成响应
        
        入参:
            request: ChatCompletionRequest
            
        出参:
            AsyncGenerator[str, None] - SSE 格式的流式数据
        """
        # 预处理
        inputs = self.preprocess(request)
        
        # 生成request_id
        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        created_time = int(time.time())
        
        try:
            # 构造vLLM输入
            if inputs["multi_modal_data"]:
                vllm_request = {
                    "prompt": inputs["prompt"],
                    "multi_modal_data": inputs["multi_modal_data"]
                }
            else:
                vllm_request = inputs["prompt"]
            
            logger.debug(f"Calling vLLM engine for streaming...")
            
            # 调用vLLM生成（流式）
            result_generator = self.engine.generate(
                vllm_request,
                sampling_params=inputs["sampling_params"],
                request_id=request_id
            )
            
            # 流式返回结果
            previous_text = ""
            async for request_output in result_generator:
                if request_output.outputs:
                    output = request_output.outputs[0]
                    current_text = output.text
                    
                    # 计算增量文本
                    delta_text = current_text[len(previous_text):]
                    previous_text = current_text
                    
                    if delta_text:
                        # 构造流式响应（OpenAI 格式）
                        chunk = {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created_time,
                            "model": request.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "role": "assistant",
                                        "content": delta_text
                                    },
                                    "finish_reason": None
                                }
                            ]
                        }
                        
                        # SSE 格式: data: {json}\n\n
                        import json
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            
            # 发送结束标记
            final_chunk = {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created_time,
                "model": request.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop"
                    }
                ]
            }
            import json
            yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
            
            logger.debug(f"vLLM streaming completed")
            
        except Exception as e:
            logger.error(f"vLLM streaming error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            
            # 发送错误信息
            error_chunk = {
                "error": {
                    "message": str(e),
                    "type": "internal_error",
                    "code": 500
                }
            }
            import json
            yield f"data: {json.dumps(error_chunk, ensure_ascii=False)}\n\n"