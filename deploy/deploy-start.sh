bash run_cluster.sh \
quay.io/ascend/vllm-ascend:v0.10.1rc1 \
192.168.0.168  \
/data/model \
multi-modal-vllm \
0,1,2,3,4,5,6,7 \
1036 \
-e PYTORCH_NPU_ALLOC_CONF=max_split_size_mb:256 \
-e VLLM_MODEL_PATH=/workspace/model-repository/Qwen2-Audio-7B-Instruct/ \
-e VLLM_SERVED_NAME=qwen2-audio-yang \
-e VLLM_MAX_MODEL_LEN=4096 \
-v root/multi-model-vllm:/multi-model-vllm \