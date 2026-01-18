#!/bin/bash

# 启动vllm服务并在后台运行，将输出重定向到日志文件
python main.py --address 0.0.0.0:18901 \
--model /data/model/Qwen2.5-VL-32B-Instruct/ \
--served-model-name Qwen2.5-VL-32B-Instruct \
--trust-remote-code \
--enforce-eager \
--max-model-len 16384 \
--gpu-memory-utilization 0.95 \
--tensor-parallel-size 2 \
--disable-log-requests \
--disable-log-stats > vllm.log 2>&1 &

# 记录vllm进程ID
VLLM_PID=$!

# 等待服务启动
echo "等待vllm服务启动..."
while ! curl -s "http://localhost:18901/health" > /dev/null; do
    sleep 2m
done
echo "vllm服务已启动"

# 在新终端中执行curl请求
if [ -n "$TERM_PROGRAM" ] && [ "$TERM_PROGRAM" = "vscode" ]; then
    # VS Code终端
    code -r --command "workbench.action.terminal.new" --command "workbench.action.terminal.sendSequence" --args '{"text": "curl http://localhost:18901/v1/chat/completions -H \"s3_config_ak_base64: F0ED6B5D659B4F4CBED8346244A30A789518\" -H \"s3_config_sk_base64: E8CA6E1C19C3442487ACA5DC2387A5CE2996\" -H \"Content-Type: application/json\" -d '\''{\"model\": \"Qwen2.5-VL-32B-Instruct\", \"messages\": [{\"role\": \"user\", \"content\": [{\"type\":\"image_url\", \"image_url\": {\"url\": \"https://obs-sh22.cucloud.cn/multimodel/dog_and_girl.jpeg\"}}, {\"type\":\"text\",\"text\": \"这是什么\"}]}], \"max_tokens\": 100}'\''; exit\n"}'
elif [ -x "$(command -v gnome-terminal)" ]; then
    # GNOME终端
    gnome-terminal -- bash -c 'curl http://localhost:18901/v1/chat/completions -H "s3_config_ak_base64: F0ED6B5D659B4F4CBED8346244A30A789518" -H "s3_config_sk_base64: E8CA6E1C19C3442487ACA5DC2387A5CE2996" -H "Content-Type: application/json" -d '\''{"model": "Qwen2.5-VL-32B-Instruct", "messages": [{"role": "user", "content": [{"type":"image_url", "image_url": {"url": "https://obs-sh22.cucloud.cn/multimodel/dog_and_girl.jpeg"}}, {"type":"text","text": "这是什么"}]}], "max_tokens": 100}'\''; read -p "按回车键退出..."; exit'
elif [ -x "$(command -v xterm)" ]; then
    # Xterm终端
    xterm -e 'curl http://localhost:18901/v1/chat/completions -H "s3_config_ak_base64: F0ED6B5D659B4F4CBED8346244A30A789518" -H "s3_config_sk_base64: E8CA6E1C19C3442487ACA5DC2387A5CE2996" -H "Content-Type: application/json" -d '\''{"model": "Qwen2.5-VL-32B-Instruct", "messages": [{"role": "user", "content": [{"type":"image_url", "image_url": {"url": "https://obs-sh22.cucloud.cn/multimodel/dog_and_girl.jpeg"}}, {"type":"text","text": "这是什么"}]}], "max_tokens": 100}'\''; read -p "按回车键退出..."; exit'
else
    # 不支持新终端时在当前终端执行
    echo "未检测到支持的终端，在当前终端执行curl请求..."
    curl http://localhost:18901/v1/chat/completions -H "s3_config_ak_base64: F0ED6B5D659B4F4CBED8346244A30A789518" -H "s3_config_sk_base64: E8CA6E1C19C3442487ACA5DC2387A5CE2996" -H "Content-Type: application/json" -d '{
        "model": "Qwen2.5-VL-32B-Instruct",
        "messages": [
        {"role": "user", "content": [
        {"type":"image_url",
        "image_url" : {"url": "https://obs-sh22.cucloud.cn/multimodel/dog_and_girl.jpeg"}
            },
            {"type":"text","text": "这是什么"}
        ]}
        ],
        "max_tokens": 100
    }'
fi

# 等待vllm进程结束
wait $VLLM_PID