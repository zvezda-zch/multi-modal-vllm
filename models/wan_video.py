import sys
import torch
import torch_npu
from models.base_model import MultimodalBaseModel
from schemas.request_response import *
from utils.file_handler import FileHandler
from PIL import Image
import time
import uuid

# 导入wan模块
import wan
from wan.configs import SIZE_CONFIGS, WAN_CONFIGS

class WanVideoModel(MultimodalBaseModel):
    """Wan2.2视频生成模型封装"""
    
    def load_model(self):
        """
        加载Wan2.2模型
        
        功能: 根据task类型加载对应的pipeline
        """
        torch_npu.npu.set_compile_mode(jit_compile=False)
        torch.npu.config.allow_internal_format = False
        
        self.task = self.config.get("task", "t2v-A14B")
        cfg = WAN_CONFIGS[self.task]
        
        device_id = self.config.get("device_id", 0)
        
        if "t2v" in self.task:
            self.pipeline = wan.WanT2V(
                config=cfg,
                checkpoint_dir=self.config["ckpt_dir"],
                device_id=device_id,
                rank=0
            )
        elif "i2v" in self.task:
            self.pipeline = wan.WanI2V(
                config=cfg,
                checkpoint_dir=self.config["ckpt_dir"],
                device_id=device_id,
                rank=0
            )
        else:
            self.pipeline = wan.WanTI2V(
                config=cfg,
                checkpoint_dir=self.config["ckpt_dir"],
                device_id=device_id,
                rank=0
            )
    
    def preprocess(self, request: ChatCompletionRequest) -> dict:
        """
        预处理视频生成请求
        
        入参:
            request: ChatCompletionRequest
            
        出参:
            dict - {
                "prompt": str,
                "image": PIL.Image (可选),
                "params": {...}
            }
            
        功能:
            1. 提取prompt和可能的输入图像
            2. 解析parameters中的视频生成参数
        """
        messages = self.normalize_input(request)
        file_handler = FileHandler()
        prompt = ""
        input_image = None
        
        for message in messages:
            if isinstance(message.content, list):
                for item in message.content:
                    if item.type == "text":
                        prompt = item.text
                    elif item.type == "image_url":
                        url = item.image_url if isinstance(item.image_url, str) else item.image_url.get("url")
                        local_path = file_handler.prepare_input_file(url, "image")
                        input_image = Image.open(local_path).convert("RGB")
        
        params = request.parameters or Parameters()
        
        return {
            "prompt": prompt,
            "image": input_image,
            "params": {
                "size": SIZE_CONFIGS.get(params.resolution or "1280*720", (1280, 720)),
                "frame_num": params.frame_num or 81,
                "sample_steps": params.num_inference_steps or 50,
                "guide_scale": params.cfg_scale or 7.0,
                "seed": params.seed or 42
            }
        }
    
    def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """
        生成视频
        
        入参:
            request: ChatCompletionRequest
            
        出参:
            ChatCompletionResponse (content包含视频路径)
            
        流程:
            1. 预处理请求
            2. 调用对应的pipeline生成
            3. 保存视频并返回路径
        """
        inputs = self.preprocess(request)
        file_handler = FileHandler()
        
        if "t2v" in self.task:
            video = self.pipeline.generate(
                inputs["prompt"],
                size=inputs["params"]["size"],
                frame_num=inputs["params"]["frame_num"],
                sampling_steps=inputs["params"]["sample_steps"],
                guide_scale=inputs["params"]["guide_scale"],
                seed=inputs["params"]["seed"]
            )
        elif inputs["image"] is not None:
            video = self.pipeline.generate(
                inputs["prompt"],
                inputs["image"],
                frame_num=inputs["params"]["frame_num"],
                sampling_steps=inputs["params"]["sample_steps"],
                guide_scale=inputs["params"]["guide_scale"],
                seed=inputs["params"]["seed"]
            )
        else:
            raise ValueError("Image required for this task but not provided")
        
        # 保存视频
        output_filename = f"generated_video_{uuid.uuid4().hex[:8]}.mp4"
        output_path = file_handler.save_output_file(video, output_filename)
        
        # 构造响应
        response = ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex}",
            created=int(time.time()),
            model=request.model,
            choices=[
                Choice(
                    index=0,
                    message=ResponseMessage(
                        role="assistant",
                        content=f"Video generated successfully. Path: {output_path}"
                    ),
                    finish_reason="stop"
                )
            ],
            usage=Usage(
                prompt_tokens=len(inputs["prompt"].split()),
                completion_tokens=0,
                total_tokens=len(inputs["prompt"].split())
            )
        )
        
        return response