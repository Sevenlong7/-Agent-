# 法律咨询智能助手 - 环境初始化脚本 (Windows PowerShell)
# 以管理员身份运行 PowerShell，执行: .\setup.ps1

$ErrorActionPreference = "Stop"

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "  法律咨询智能助手 Agent - 环境初始化" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan

# 1. 检查 Docker
Write-Host "`n[1/5] 检查 Docker 环境..." -ForegroundColor Yellow
try {
    docker --version | Out-Null
    Write-Host "  ✓ Docker 已安装" -ForegroundColor Green
} catch {
    Write-Host "请先安装 Docker Desktop: https://docs.docker.com/desktop/setup/install/windows-install/" -ForegroundColor Red
    exit 1
}

# 2. 配置环境变量
Write-Host "`n[2/5] 配置环境变量..." -ForegroundColor Yellow
if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host "  ! 已创建 .env 文件，请编辑填入 DEEPSEEK_API_KEY" -ForegroundColor Yellow
    Write-Host "  ! 编辑命令: notepad .env" -ForegroundColor Yellow
} else {
    Write-Host "  ✓ .env 已存在" -ForegroundColor Green
}

# 3. 下载模型
Write-Host "`n[3/5] 下载 Embedding / Reranker 模型 (~4.2GB)..." -ForegroundColor Yellow
$modelDir = "backend/models"
New-Item -ItemType Directory -Force -Path "$modelDir/BAAI" | Out-Null

if (-not (Test-Path "$modelDir/BAAI/bge-m3")) {
    Write-Host "  下载 BGE-M3 (约 2.1GB)..." -ForegroundColor Gray
    python -c @"
from huggingface_hub import snapshot_download
snapshot_download('BAAI/bge-m3', local_dir=r'$modelDir\BAAI\bge-m3')
"@
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  huggingface_hub 下载失败，尝试使用 modelscope..." -ForegroundColor Yellow
        pip install modelscope -q
        python -c "from modelscope import snapshot_download; snapshot_download('BAAI/bge-m3', cache_dir=r'$modelDir\BAAI\bge-m3')"
    }
} else {
    Write-Host "  ✓ BGE-M3 已存在" -ForegroundColor Green
}

if (-not (Test-Path "$modelDir/BAAI/bge-reranker-v2-m3")) {
    Write-Host "  下载 BGE-Reranker-v2-m3 (约 2.1GB)..." -ForegroundColor Gray
    python -c @"
from huggingface_hub import snapshot_download
snapshot_download('BAAI/bge-reranker-v2-m3', local_dir=r'$modelDir\BAAI\bge-reranker-v2-m3')
"@
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  huggingface_hub 下载失败，尝试使用 modelscope..." -ForegroundColor Yellow
        python -c "from modelscope import snapshot_download; snapshot_download('BAAI/bge-reranker-v2-m3', cache_dir=r'$modelDir\BAAI\bge-reranker-v2-m3')"
    }
} else {
    Write-Host "  ✓ BGE-Reranker-v2-m3 已存在" -ForegroundColor Green
}

Write-Host "  ✓ 模型下载完成" -ForegroundColor Green

# 4. 启动 Docker 基础设施
Write-Host "`n[4/5] 启动 Docker 基础设施..." -ForegroundColor Yellow
docker-compose up -d mysql redis etcd minio elasticsearch milvus-standalone
Write-Host "  等待服务就绪（约15秒）..." -ForegroundColor Gray
Start-Sleep -Seconds 15
Write-Host "  ✓ 基础设施已启动" -ForegroundColor Green

# 5. 构建知识库
Write-Host "`n[5/5] 构建法律知识库..." -ForegroundColor Yellow
if ((Test-Path knowledge_docs) -and (Get-ChildItem knowledge_docs -ErrorAction SilentlyContinue)) {
    docker-compose run --rm backend python -m app.knowledge.build --dir knowledge_docs/
    Write-Host "  ✓ 知识库构建完成" -ForegroundColor Green
} else {
    Write-Host "  ! knowledge_docs/ 目录为空，跳过知识库构建" -ForegroundColor Yellow
    Write-Host "  ! 请先放入法律文档(.txt/.md/.pdf/.docx)，然后运行:" -ForegroundColor Yellow
    Write-Host "    docker-compose run --rm backend python -m app.knowledge.build --dir knowledge_docs/" -ForegroundColor Yellow
}

Write-Host "`n=========================================" -ForegroundColor Cyan
Write-Host "  初始化完成！启动所有服务:" -ForegroundColor Cyan
Write-Host "    docker-compose up -d" -ForegroundColor Cyan
Write-Host "  前端访问: http://localhost:3000" -ForegroundColor Cyan
Write-Host "  API 文档: http://localhost:8000/docs" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan
