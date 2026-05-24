#!/bin/bash
# 法律咨询智能助手 - 环境初始化脚本 (macOS / Linux)
set -e

echo "========================================="
echo "  法律咨询智能助手 Agent - 环境初始化"
echo "========================================="

# 颜色
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

# 1. 检查 Docker
echo -e "\n${YELLOW}[1/5] 检查 Docker 环境...${NC}"
if ! command -v docker &> /dev/null; then
    echo -e "${RED}请先安装 Docker: https://docs.docker.com/get-docker/${NC}"
    exit 1
fi
echo -e "${GREEN}  ✓ Docker 已安装${NC}"

# 2. 配置环境变量
echo -e "\n${YELLOW}[2/5] 配置环境变量...${NC}"
if [ ! -f .env ]; then
    cp .env.example .env
    echo -e "${YELLOW}  ! 已创建 .env 文件，请编辑填入 DEEPSEEK_API_KEY${NC}"
    echo -e "${YELLOW}  ! 编辑命令: nano .env 或 vim .env${NC}"
else
    echo -e "${GREEN}  ✓ .env 已存在${NC}"
fi

# 3. 下载模型
echo -e "\n${YELLOW}[3/5] 下载 Embedding / Reranker 模型 (~4.2GB)...${NC}"
MODEL_DIR="backend/models"
mkdir -p "$MODEL_DIR"

if [ ! -d "$MODEL_DIR/BAAI/bge-m3" ]; then
    echo "  下载 BGE-M3 (约 2.1GB)..."
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('BAAI/bge-m3', local_dir='$MODEL_DIR/BAAI/bge-m3')
" || {
        echo "  huggingface_hub 下载失败，尝试使用 modelscope..."
        pip install modelscope -q
        python3 -c "
from modelscope import snapshot_download
snapshot_download('BAAI/bge-m3', cache_dir='$MODEL_DIR/BAAI/bge-m3')
"
    }
else
    echo -e "${GREEN}  ✓ BGE-M3 已存在${NC}"
fi

if [ ! -d "$MODEL_DIR/BAAI/bge-reranker-v2-m3" ]; then
    echo "  下载 BGE-Reranker-v2-m3 (约 2.1GB)..."
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('BAAI/bge-reranker-v2-m3', local_dir='$MODEL_DIR/BAAI/bge-reranker-v2-m3')
" || {
        echo "  huggingface_hub 下载失败，尝试使用 modelscope..."
        python3 -c "
from modelscope import snapshot_download
snapshot_download('BAAI/bge-reranker-v2-m3', cache_dir='$MODEL_DIR/BAAI/bge-reranker-v2-m3')
"
    }
else
    echo -e "${GREEN}  ✓ BGE-Reranker-v2-m3 已存在${NC}"
fi

echo -e "${GREEN}  ✓ 模型下载完成${NC}"

# 4. 启动 Docker 服务
echo -e "\n${YELLOW}[4/5] 启动 Docker 服务...${NC}"
docker-compose up -d mysql redis etcd minio elasticsearch milvus-standalone
echo "  等待服务就绪..."
sleep 15
echo -e "${GREEN}  ✓ 基础设施已启动${NC}"

# 5. 构建知识库
echo -e "\n${YELLOW}[5/5] 构建法律知识库...${NC}"
if [ -d "knowledge_docs" ] && [ "$(ls -A knowledge_docs 2>/dev/null)" ]; then
    docker-compose run --rm backend python -m app.knowledge.build --dir knowledge_docs/
    echo -e "${GREEN}  ✓ 知识库构建完成${NC}"
else
    echo -e "${YELLOW}  ! knowledge_docs/ 目录为空，跳过知识库构建${NC}"
    echo -e "${YELLOW}  ! 请先放入法律文档(.txt/.md/.pdf/.docx)，然后运行:${NC}"
    echo -e "${YELLOW}    docker-compose run --rm backend python -m app.knowledge.build --dir knowledge_docs/${NC}"
fi

echo -e "\n${GREEN}=========================================${NC}"
echo -e "${GREEN}  初始化完成！启动所有服务:${NC}"
echo -e "${GREEN}    docker-compose up -d${NC}"
echo -e "${GREEN}  前端访问: http://localhost:3000${NC}"
echo -e "${GREEN}  API 文档: http://localhost:8000/docs${NC}"
echo -e "${GREEN}=========================================${NC}"
