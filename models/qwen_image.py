from diffusers import DiffusionPipeline, QwenImageImg2ImgPipeline
from models.base_model import MultimodalBaseModel
from schemas.request_response import *
from utils.file_handler import FileHandler
from PIL import Image
import torch
import time
import uuid

class QwenImageModel(MultimodalBaseModel):
    """Qwen-Image模型封装"""
    
    def load_model(self):
        """
        加载Qwen-Image模型
        
        功能: 加载文生图和图生图两个pipeline
        """
        device = f"{self.config['device']}:{self.config['device_id']}"
        torch.npu.set_device(self.config['device_id'])
        
        # 文生图pipeline
        self.txt2img_pipe = DiffusionPipeline.from_pretrained(
            self.config["model_path"],
            torch_dtype=torch.bfloat16
        )
        self.txt2img_pipe.enable_vae_tiling()
        self.txt2img_pipe = self.txt2img_pipe.to(device)
        
        # 图生图pipeline
        self.img2img_pipe = QwenImageImg2ImgPipeline.from_pretrained(
            self.config["model_path"],
            torch_dtype=torch.bfloat16
        )
        self.img2img_pipe.enable_vae_tiling()
        self.img2img_pipe = self.img2img_pipe.to(device)
    
    def preprocess(self, request: ChatCompletionRequest) -> dict:
        """
        预处理图像生成请求
        
        入参:
            request: ChatCompletionRequest
            
        出参:
            dict - {
                "mode": "txt2img" | "img2img",
                "prompt": str,
                "init_image": PIL.Image (可选),
                "params": {...}
            }
            
        功能:
            1. 判断是文生图还是图生图
            2. 提取prompt和image_url
            3. 解析parameters中的图像生成参数
        """
        messages = self.normalize_input(request)
        file_handler = FileHandler()
        prompt = ""
        init_image = None
        mode = "txt2img"
        
        for message in messages:
            if isinstance(message.content, list):
                for item in message.content:
                    if item.type == "text":
                        prompt = item.text
                    elif item.type == "image_url":
                        mode = "img2img"
                        url = item.image_url if isinstance(item.image_url, str) else item.image_url.get("url")
                        local_path = file_handler.prepare_input_file(url, "image")
                        init_image = Image.open(local_path).convert("RGB")
        
        params = request.parameters or Parameters()
        
        # 解析分辨率
        aspect_ratio = params.aspect_ratio or "16:9"
        aspect_ratios = {
            "1:1": (1328, 1328),
            "16:9": (1664, 928),
            "9:16": (928, 1664),
            "4:3": (1472, 1104),
            "3:4": (1104, 1472),
        }
        width, height = aspect_ratios.get(aspect_ratio, (1664, 928))
        
        return {
            "mode": mode,
            "prompt": prompt,
            "init_image": init_image,
            "params": {
                "width": width,
                "height": height,
                "num_inference_steps": params.num_inference_steps or 50,
                "true_cfg_scale": params.cfg_scale or 4.0,
                "seed": params.seed or 42
            }
        }
    
    def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """
        生成图像
        
        入参:
            request: ChatCompletionRequest
            
        出参:
            ChatCompletionResponse (content包含图像路径)
            
        流程:
            1. 预处理请求
            2. 根据mode选择pipeline
            3. 生成图像
            4. 保存图像并返回路径
        """
        inputs = self.preprocess(request)
        file_handler = FileHandler()
        
        device = f"{self.config['device']}:{self.config['device_id']}"
        generator = torch.Generator(device=device).manual_seed(inputs["params"]["seed"])
        
        if inputs["mode"] == "txt2img":
            image = self.txt2img_pipe(
                prompt=inputs["prompt"],
                width=inputs["params"]["width"],
                height=inputs["params"]["height"],
                num_inference_steps=inputs["params"]["num_inference_steps"],
                true_cfg_scale=inputs["params"]["true_cfg_scale"],
                generator=generator
            ).images[0]
        else:
            init_image = inputs["init_image"].resize((1024, 1024))
            image = self.img2img_pipe(
                prompt=inputs["prompt"],
                image=init_image,
                strength=0.95,
                generator=generator
            ).images[0]
        
        # 保存图像
        output_filename = f"generated_{uuid.uuid4().hex[:8]}.png"
        output_path = file_handler.save_output_file(image, output_filename)
        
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
                        content=f"Image generated successfully. Path: {output_path}"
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