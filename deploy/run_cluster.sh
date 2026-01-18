#!/bin/bash

# 检查最少参数数量
if [ $# -lt 6 ]; then
    echo "Usage: $0 docker_image local_ip path_to_hf_home served_name visible_devices served_host_port [additional_args...]"
    exit 1
fi

# 解析参数
DOCKER_IMAGE="$1"
LOCAL_NODE_ADDRESS="$2"
PATH_TO_HF_HOME="$3"
SERVED_NAME="$4"
VISIBLE_DEVICES="$5"
SERVED_PORT="$6"
shift 6
ADDITIONAL_ARGS=("$@")

# 容器清理函数
cleanup() {
    docker stop ${SERVED_NAME} >/dev/null 2>&1
    docker rm ${SERVED_NAME} >/dev/null 2>&1
}
cleanup  # 先清理旧容器

# 处理设备参数
IFS=',' read -ra ids <<< "$VISIBLE_DEVICES"
first=true
DEVICES_ID=""
DEVICES_INDEX=""

for (( index=0; index<${#ids[@]}; index++ )); do
    id=${ids[$index]}
    if $first; then
        DEVICES_ID="/dev/davinci$id"
        first=false
    else
        DEVICES_ID="$DEVICES_ID --device /dev/davinci$id"
    fi
    DEVICES_INDEX="${DEVICES_INDEX}${index},"
done
DEVICES_INDEX="${DEVICES_INDEX%,}"  # 移除末尾逗号

# 启动容器并执行命令
sudo docker run -itd \
    --name=${SERVED_NAME} \
    --device ${DEVICES_ID} \
    --device /dev/davinci_manager \
    --device /dev/devmm_svm \
    --device /dev/hisi_hdc \
    --network host \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /etc/hccn.conf:/etc/hccn.conf \
    -v ${PATH_TO_HF_HOME}:/data/model \
    -v /root/multi-model-vllm/deploy-run:/workspace/deploy-run \
    -v /root/multi-model-vllm:/multi-model-vllm \
    -w /multi-model-vllm \
    -e VLLM_USE_V1=1 \
    -e VLLM_HOST_IP=${LOCAL_NODE_ADDRESS} \
    -e HCCL_IF_IP=${LOCAL_NODE_ADDRESS} \
    -e ASCEND_PROCESS_LOG_PATH=/workspace/ascend_process_log/ \
    -e HCCL_CONNECT_TIMEOUT=120 \
    "${ADDITIONAL_ARGS[@]}" \
    ${DOCKER_IMAGE} \
    /bin/bash

echo "容器已启动，容器名称: ${SERVED_NAME}"
echo "进入容器请执行: docker exec -it ${SERVED_NAME} bash"