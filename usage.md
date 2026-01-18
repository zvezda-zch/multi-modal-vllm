# FastApi封装后使用方法

input 使用字典格式
message使用数组[{},{}]

## Qwen2.5-VL-图片理解-从s3云存储中读取数据
```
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
```

## Qwen2.5-VL-图片理解-使用网络图片
```
curl http://localhost:18111/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
    "model": "Qwen2.5-VL-32B-Instruct",
    "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://modelscope.oss-cn-beijing.aliyuncs.com/resource/qwen.png"}},
        {"type": "text", "text": "What is the text in the illustrate?"}
    ]}
    ],
    "max_tokens": 50,
    "temperature": 0.3
    }'
```

## Qwen2.5-VL-视频理解
```
curl http://localhost:18901/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
    "model": "Qwen2.5-VL-32B-Instruct",
    "input": {
        "image": "https://modelscope.oss-cn-beijing.aliyuncs.com/resource/qwen.png",
        "prompt": "Describe this image in detail."
    },
    "max_tokens": 100,
    "temperature": 0.7
}'

curl http://localhost:18901/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
    "model": "Qwen2.5-VL-3B",
    "messages": [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "https://modelscope.oss-cn-beijing.aliyuncs.com/resource/qwen.png"}
                },
                {
                    "type": "text",
                    "text": "What do you see in this image?"
                }
            ]
        }
    ],
    "max_tokens": 100,
    "temperature": 0.7
}'
```

## Qwen-2.5-VL-多图片
```
curl http://localhost:18901/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
    "model": "Qwen2.5-VL-3B",
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/image1.jpg"}
                },
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/image2.jpg"}
                },
                {
                    "type": "text",
                    "text": "Compare these two images."
                }
            ]
        }
    ]
}'
```

## Qwen2.5-VL-纯文本
```
curl http://localhost:18901/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
    "model": "Qwen2.5-VL-3B",
    "input": {
        "prompt": "What is the capital of France?"
    },
    "max_tokens": 50
}'
```

## Qwen-audio模型-音生文

```
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
    "model": "qwen-audio",
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "audio_url", 
                    "audio_url": {"url": "https://example.com/audio.wav"}
                },
                {
                    "type": "text", 
                    "text": "What can you hear in this audio?"
                }
            ]
        }
    ],
    "max_tokens": 100,
    "temperature": 0.7
}'
```
