from models.qwen_audio import QwenAudioModel
from models.qwen_image import QwenImageModel
# from models.wan_video import WanVideoModel
from models.qwen2_5_vl import Qwen25VLModel
from config import MODEL_CONFIGS
from loguru import logger


class ModelManager:
    """模型管理器(单例)"""
    
    _instance = None
    _models = {}
    _vllm_engine = None
    _vllm_config = None
    _engine_args = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def set_vllm_engine(self, engine, vllm_config=None, engine_args=None):
        """
        设置 vLLM 引擎实例
        
        入参:
            engine: AsyncLLM - vLLM 引擎实例
            vllm_config: VllmConfig - vLLM 配置对象
            engine_args: AsyncEngineArgs - 启动参数
        """
        self._vllm_engine = engine
        self._vllm_config = vllm_config
        self._engine_args = engine_args  # 保存启动参数
        
        # 记录加载的模型信息
        if engine_args:
            logger.info(f"vLLM engine initialized with:")
            logger.info(f"  - model: {engine_args.model}")
            if hasattr(engine_args, 'served_model_name') and engine_args.served_model_name:
                logger.info(f"  - served_model_name: {engine_args.served_model_name}")
    
    def get_model(self, model_name: str):
        """获取模型实例"""
        if model_name not in self._models:
            model = None
            
            # 根据 model_name 选择对应的模型类
            if "qwen2.5-vl" in model_name.lower() or model_name.lower() == "vl":
                if self._vllm_engine is None:
                    raise ValueError("vLLM engine not initialized. Call set_vllm_engine() first.")
                
                model_class = Qwen25VLModel
                config_key = "qwen2.5-vl"
                model = model_class(MODEL_CONFIGS.get(config_key, {}), self._vllm_engine)
                
            elif "audio" in model_name.lower():
                model_config = MODEL_CONFIGS.get("qwen-audio", {}).copy()
                
                if self._engine_args and self._engine_args.model:
                    model_config["model_path"] = self._engine_args.model
                    logger.info(f"Using model path from engine args: {model_config['model_path']}")
                    
                    # 同时获取其他相关参数
                    if hasattr(self._engine_args, 'max_model_len') and self._engine_args.max_model_len:
                        model_config["max_model_len"] = self._engine_args.max_model_len
                    if hasattr(self._engine_args, 'tensor_parallel_size') and self._engine_args.tensor_parallel_size:
                        model_config["tensor_parallel_size"] = self._engine_args.tensor_parallel_size
                else:
                    raise ValueError("Cannot determine model path for Qwen-Audio. No engine_args provided.")
                
                model_class = QwenAudioModel
                model = model_class(model_config, self._vllm_engine)
                
            elif "image" in model_name.lower():
                model_class = QwenImageModel
                config_key = "qwen-image"
                model = model_class(MODEL_CONFIGS[config_key])
                
            elif "wan" in model_name.lower() or "video" in model_name.lower():
                model_class = WanVideoModel
                config_key = "wan2.2"
                model = model_class(MODEL_CONFIGS[config_key])
                
            else:
                raise ValueError(f"Unknown model: {model_name}")
            
            if model is None:
                raise ValueError(f"Failed to create model: {model_name}")
            
            # 加载模型
            model.load_model()
            self._models[model_name] = model
        
        return self._models[model_name]