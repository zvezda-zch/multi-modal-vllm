from vllm import LLM, SamplingParams
from models.base_model import MultimodalBaseModel
from schemas.request_response import *
import time
import uuid
from loguru import logger
from typing import AsyncGenerator
import json


class QwenAudioModel(MultimodalBaseModel):
    """Qwen-Audio 模型封装 (独立 vLLM 实例)"""
    
    def __init__(self, model_config: dict, engine_client=None):
        """
        初始化模型
        
        入参:
            model_config: dict - 模型配置
            engine_client: 忽略此参数，Qwen-Audio 使用独立实例
        """
        super().__init__(model_config)
        self.engine = None  # 独立实例
    
    def load_model(self):
        """
        独立加载 Qwen-Audio 模型
        """
        if self.engine is None:
            model_path = self.config["model_path"]
            logger.info(f"Loading Qwen-Audio model independently from {model_path}")
            
            # 检查路径是否存在
            import os
            if not os.path.exists(model_path):
                raise ValueError(f"Model path does not exist: {model_path}")
            
            try:
                # 使用同步 LLM 类
                self.engine = LLM(
                    model=model_path,
                    max_model_len=self.config.get("max_model_len", 4096),
                    max_num_seqs=5,
                    limit_mm_per_prompt={"audio": 2},
                    tensor_parallel_size=self.config.get("tensor_parallel_size", 1),
                    trust_remote_code=True  # Qwen 模型需要
                )
                logger.info("Qwen-Audio model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load Qwen-Audio model: {e}")
                raise
    
    def preprocess(self, request: ChatCompletionRequest) -> dict:
        """预处理 Qwen-Audio 请求"""
        # 统一输入格式
        messages = self.normalize_input(request)
        
        audio_files = []
        text_parts = []
        
        # 遍历消息提取内容
        for message in messages:
            if message.role == "system":
                if isinstance(message.content, str):
                    text_parts.append(f"<|im_start|>system\n{message.content}<|im_end|>")
                continue
            
            if isinstance(message.content, str):
                text_parts.append(message.content)
            elif isinstance(message.content, list):
                for item in message.content:
                    if item.type == "text":
                        text_parts.append(item.text)
                    elif item.type == "audio_url":
                        url = item.audio_url if isinstance(item.audio_url, str) else item.audio_url.get("url")
                        # 使用 MediaLoader 加载音频
                        try:
                            audio_data = self.media_loader.load_audio(url)
                            audio_files.append(audio_data)
                            logger.debug(f"Loaded audio from {url}")
                        except Exception as e:
                            logger.error(f"Failed to load audio from {url}: {e}")
                            raise ValueError(f"Failed to load audio from {url}: {e}")
        
        # 构造 Qwen-Audio 的 prompt 格式
        audio_prompts = "".join([
            f"Audio {idx+1}: <|audio_bos|><|AUDIO|><|audio_eos|>\n"
            for idx in range(len(audio_files))
        ])
        
        text_prompt = " ".join(text_parts)
        
        prompt = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n"
            f"{audio_prompts}{text_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        
        # 构造采样参数
        sampling_params = SamplingParams(
            temperature=request.temperature or 0.2,
            max_tokens=request.max_tokens or 100,
            stop=["<|im_end|>", "<|endoftext|>"]
        )
        
        logger.debug(f"Audio count: {len(audio_files)}, Prompt length: {len(prompt)}")
        
        return {
            "prompt": prompt,
            "multi_modal_data": {"audio": audio_files} if audio_files else None,
            "sampling_params": sampling_params
        }
    
    async def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """
        生成响应（非流式）
        
        注意: 使用同步 LLM.generate，但在 async 函数中调用
        """
        # 预处理
        inputs = self.preprocess(request)
        
        # 生成request_id
        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        
        try:
            # 构造vLLM输入
            vllm_inputs = {
                "prompt": inputs["prompt"],
                "multi_modal_data": inputs["multi_modal_data"]
            }
            
            logger.debug(f"Calling vLLM for audio generation...")
            
            outputs = self.engine.generate(
                vllm_inputs,
                sampling_params=inputs["sampling_params"]
            )
            
            # 解析输出
            if outputs and len(outputs) > 0:
                output = outputs[0]
                generated_text = output.outputs[0].text if output.outputs else ""
                
                prompt_tokens = len(output.prompt_token_ids) if hasattr(output, 'prompt_token_ids') else 0
                completion_tokens = len(output.outputs[0].token_ids) if output.outputs else 0
                finish_reason = output.outputs[0].finish_reason if output.outputs else "stop"
            else:
                generated_text = ""
                prompt_tokens = 0
                completion_tokens = 0
                finish_reason = "stop"
            
            logger.debug(f"Audio generation completed: {generated_text[:100]}...")
            
        except Exception as e:
            logger.error(f"vLLM audio generation error: {e}")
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
        
        注意: 同步 LLM 不支持真正的流式，这里模拟逐字返回
        """
        # 先完整生成
        response = await self.generate(request)
        
        # 模拟流式返回
        generated_text = response.choices[0].message.content
        request_id = response.id
        created_time = response.created
        
        # 逐字返回
        for i, char in enumerate(generated_text):
            chunk = {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created_time,
                "model": request.model,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "role": "assistant" if i == 0 else None,
                        "content": char
                    },
                    "finish_reason": None
                }]
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        
        # 结束标记
        final_chunk = {
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": created_time,
            "model": request.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
        }
        yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"