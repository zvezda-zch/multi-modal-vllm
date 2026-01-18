from typing import Union, Optional
from fastapi.responses import StreamingResponse
import uvicorn
from contextlib import asynccontextmanager
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
import traceback
import time
import sys
import base64

from args import parse_args, Config
from llm_engine import setup_vllm_engine

from schemas.request_response import ChatCompletionRequest, ChatCompletionResponse
from utils.model_manager import ModelManager
from utils.s3_handler import create_s3_handler
import config

# ========== 全局变量 ==========
engine_client = None
app_config: Optional[Config] = None
model_manager = None


def init_logger():
    """初始化日志"""
    logger.add(
        "app.log",
        rotation="10 MB",
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {module}:{function}:{line} - {message}"
    )


def init_app_config():
    """初始化应用配置（只解析一次）"""
    global app_config
    
    if app_config is None:
        app_config = parse_args()
        logger.info(f"Parsed config: host={app_config.fastapi_host}, port={app_config.fastapi_port}, storage={app_config.storage_path}")
    
    return app_config


def decode_base64_header(encoded_value: str) -> str:
    """
    解码 base64 编码的 header 值
    
    入参:
        encoded_value: str - base64 编码的字符串
        
    出参:
        str - 解码后的原始字符串
    """
    try:
        decoded_bytes = base64.b64decode(encoded_value)
        decoded_str = decoded_bytes.decode('utf-8')
        return decoded_str
    except Exception as e:
        logger.error(f"Failed to decode base64 header: {e}")
        raise ValueError(f"Invalid base64 encoding in header: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global engine_client, model_manager
    
    # 初始化日志
    init_logger()
    
    # 获取配置
    cfg = init_app_config()
    
    # 设置存储路径
    logger.info(f"Setting storage path: {cfg.storage_path}")
    config.set_storage_path(cfg.storage_path)
    
    # 初始化vllm引擎
    logger.info("Starting vllm engine...")
    engine_client, vllm_config, _ = setup_vllm_engine(cfg)
    
    # 记录实际加载的模型
    logger.info(f"vLLM loaded model: {cfg.engine_args.model}")
    if hasattr(cfg.engine_args, 'served_model_name') and cfg.engine_args.served_model_name:
        logger.info(f"Served as: {cfg.engine_args.served_model_name}")
    
    # 初始化模型管理器
    logger.info("Initializing model manager...")
    model_manager = ModelManager()
    
    # 传递 engine_args 给模型管理器
    model_manager.set_vllm_engine(engine_client, vllm_config, cfg.engine_args)
    
    logger.info("Application started. Ready to receive requests.")
    yield
    
    # 清理资源
    if engine_client:
        logger.info("Shutting down vllm engine...")
        engine_client = None
    logger.info("Application shutdown done.")

app = FastAPI(
    lifespan=lifespan,
    title="Multimodal Model API",
    description="统一的多模态模型API接口",
    version="1.0.0"
)

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ========== API 路由 ==========
# 图片视频转文字
@app.post("/v1/chat/completions")
async def chat_completions(
    *,
    http_request: Request,
    request: ChatCompletionRequest = Body(...)
):
    """统一的对话完成接口"""
    try:
   
        cfg = app_config
        model_name = request.model.lower()
        
        if (hasattr(cfg.engine_args, 'served_model_name') and cfg.engine_args.served_model_name):
            served_model_name = cfg.engine_args.served_model_name
            if isinstance(served_model_name, list):
                served_name = served_model_name[0].lower() if served_model_name else model_name
            else:
                served_name = served_model_name.lower()
            
            logger.info(f"Received request: model={request.model}, served_name={served_name}, stream={request.stream}")
        else:
            served_name = model_name
            logger.info(f"Received request: model={request.model}, stream={request.stream}")
        
        # 从 Headers 处理 S3 配置
        s3_config_ak_base64 = (
            http_request.headers.get("s3_config_ak_base64") or 
            http_request.headers.get("s3-config-ak-base64")
        )
        s3_config_sk_base64 = (
            http_request.headers.get("s3_config_sk_base64") or 
            http_request.headers.get("s3-config-sk-base64")
        )
        x_use_internal = http_request.headers.get("x-use-internal")
        
        # 处理 S3 凭证
        has_s3_credentials = False
        access_key_id = None
        secret_access_key = None
        
        if s3_config_ak_base64 and s3_config_sk_base64:
            logger.info("S3 credentials found in headers (base64 encoded)")
            try:
                access_key_id = decode_base64_header(s3_config_ak_base64)
                secret_access_key = decode_base64_header(s3_config_sk_base64)
                has_s3_credentials = True
                logger.info(f"S3 credentials decoded successfully")
            except ValueError as e:
                logger.error(f"Failed to decode S3 credentials: {e}")
                raise HTTPException(
                    status_code=400,
                    detail={
                        "object": "error",
                        "message": str(e),
                        "type": "BadRequestError",
                        "param": "s3_config_ak_base64 or s3_config_sk_base64",
                        "code": 400
                    }
                )
            
            use_internal = False
            if x_use_internal:
                use_internal = x_use_internal.lower() in ['true', '1', 'yes']
        
        # 获取模型实例 - 根据 served_name 路由
        model = None
        
        if "qwen2.5-vl" in served_name or "vl" in served_name:
            logger.info(f"Routing to Qwen2.5-VL")
            model = model_manager.get_model("qwen2.5-vl")
            
        elif "audio" in served_name or "qwen2-audio" in served_name:
            logger.info(f"Routing to Qwen-Audio")
            model = model_manager.get_model("qwen-audio")
            
        elif "image" in served_name:
            logger.info(f"Routing to Qwen-Image")
            model = model_manager.get_model("qwen-image")
            
        elif "wan" in served_name or "video" in served_name:
            logger.info(f"Routing to Wan2.2")
            model = model_manager.get_model("wan2.2-video")
            
        else:
            raise ValueError(f"Unknown model: {request.model}")
        
        # 设置 S3 凭证
        if has_s3_credentials:
            if hasattr(model, 'set_s3_credentials'):
                logger.info("Setting S3 credentials to model")
                model.set_s3_credentials(
                    access_key_id=access_key_id,
                    access_key_secret=secret_access_key,
                    use_internal=use_internal
                )
        
        # 根据 stream 参数决定返回类型
        if request.stream:
            logger.info("Using streaming mode")
            if hasattr(model, 'generate_stream'):
                return StreamingResponse(
                    model.generate_stream(request),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Accel-Buffering": "no"
                    }
                )
            else:
                logger.warning(f"Model does not support streaming, falling back to non-streaming")
                response = await model.generate(request)
                return response
        else:
            logger.info("Using non-streaming mode")
            response = await model.generate(request)
            return response
        
    except ValueError as e:
        logger.error(f"ValueError: {e}")
        raise HTTPException(
            status_code=400,
            detail={
                "object": "error",
                "message": str(e),
                "type": "BadRequestError",
                "param": None,
                "code": 400
            }
        )
    except Exception as e:
        logger.error(f"Internal error: {traceback.format_exc()}")
        raise HTTPException(
            status_code=500,
            detail={
                "object": "error",
                "message": f"Internal server error: {str(e)}",
                "type": "InternalServerError",
                "param": None,
                "code": 500
            }
        )


@app.get("/v1/models")
async def list_models():
    """列出所有可用模型"""
    return {
        "object": "list",
        "data": [
            {"id": "qwen2.5-vl", "object": "model", "created": int(time.time())},
            {"id": "qwen-audio", "object": "model", "created": int(time.time())},
            {"id": "qwen-image", "object": "model", "created": int(time.time())},
            {"id": "wan2.2-video", "object": "model", "created": int(time.time())}
        ]
    }


@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "healthy", "storage_path": config.BASE_STORAGE_PATH}


@app.get("/")
async def read_root():
    """根路径"""
    return {
        "message": "Multimodal API Server", 
        "version": "1.0.0",
        "storage_path": config.BASE_STORAGE_PATH
    }


if __name__ == "__main__":
    # 第一次解析配置（主进程）
    cfg = init_app_config()
    
    # 使用配置中的host和port启动
    uvicorn.run(
        app="main:app",
        host=cfg.fastapi_host,
        port=cfg.fastapi_port,
        reload=False
    )