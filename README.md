# multi-modal-vllm
该项目主要功能：
1. 启动fastapi处理多模态推理请求
2. 将fastapi和vllm合并为一个进程，fastapi负责做请求输入输出参数的转换，以及转发请求到后端vllm服务做处理
## 使用方法

### 1. 启动部署脚本
```bash
bash deploy/deploy-start.sh
```
### 2. 安装依赖
```bash
pip install -r requirements.txt
```

#### 3.测试服务
```bash
bash deploy/test_qwen2.5_vl.sh
```

### 4.启动服务
```bash
sh deploy/command_Qwen2.5_VL
```