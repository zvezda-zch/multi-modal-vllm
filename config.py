import os

# 存储路径配置 - 将在 main.py 中动态设置
BASE_STORAGE_PATH = "/data/model"  # 默认值
INPUT_PATH = f"{BASE_STORAGE_PATH}/input"
OUTPUT_PATH = f"{BASE_STORAGE_PATH}/output"


def set_storage_path(storage_path: str):
    """
    设置存储路径
    
    入参:
        storage_path: str - 基础存储路径
    """
    global BASE_STORAGE_PATH, INPUT_PATH, OUTPUT_PATH
    
    BASE_STORAGE_PATH = storage_path
    INPUT_PATH = f"{BASE_STORAGE_PATH}/input"
    OUTPUT_PATH = f"{BASE_STORAGE_PATH}/output"
    
    # 确保目录存在
    os.makedirs(INPUT_PATH, exist_ok=True)
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    
    from loguru import logger
    logger.info(f"Storage paths configured: INPUT={INPUT_PATH}, OUTPUT={OUTPUT_PATH}")


# 模型配置
MODEL_CONFIGS = {
    "qwen2.5-vl": {
        "engine": "vllm",
        "description": "Qwen2.5-VL multimodal model"
    },
    "qwen-audio": {
        "engin" : "vllm",
        "model_path": "Qwen2-Audio-7B-Instruct",
        "max_model_len": 4096,
        "device": "npu"
    },
    "qwen-image": {
        "model_path": "./Qwen-Image/",
        "device": "npu",
        "device_id": 4
    },
    "wan2.2": {
        "ckpt_dir": "./Wan2.2/",
        "task": "t2v-A14B",
        "device": "npu"
    }
}