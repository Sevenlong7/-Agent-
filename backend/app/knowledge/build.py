"""知识库构建 CLI 入口

用法:
    python -m app.knowledge.build --dir knowledge_docs/          # 索引目录
    python -m app.knowledge.build --file knowledge_docs/民法典.txt  # 索引单文件
    python -m app.knowledge.build --create-collection            # 仅创建 Collection
    python -m app.knowledge.build --create-collection --drop    # 重建 Collection
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

# 确保 backend 在 sys.path 中
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.core.config import settings
from app.knowledge.indexer import KnowledgeIndexer


async def main():
    parser = argparse.ArgumentParser(description="法律知识库构建工具")
    parser.add_argument("--dir", type=str, help="要索引的文档目录路径")
    parser.add_argument("--file", type=str, help="要索引的单个文档路径")
    parser.add_argument("--domain", type=str, default="", help="文档所属领域标签")
    parser.add_argument("--create-collection", action="store_true", help="创建 Milvus Collection")
    parser.add_argument("--drop", action="store_true", help="重建 Collection (删除已有)")
    args = parser.parse_args()

    indexer = KnowledgeIndexer()

    # 创建 Collection 和 ES Index
    print(f"[1/3] 连接 Milvus ({settings.milvus_host}:{settings.milvus_port})...")
    try:
        indexer.connect_milvus()
    except Exception as e:
        print(f"  ⚠ Milvus 连接失败: {e}")
        print("  请先启动 Docker 服务: docker-compose up -d milvus-standalone etcd minio")
        return

    print(f"[2/3] 创建/检查 Collection 和 ES Index...")
    try:
        indexer.create_collection(drop_existing=args.drop)
        print(f"  ✅ Milvus Collection '{settings.milvus_collection}' 就绪")
    except Exception as e:
        print(f"  ⚠ Milvus Collection 创建失败: {e}")

    try:
        indexer.create_es_index()
        print(f"  ✅ ES Index '{settings.es_index}' 就绪")
    except Exception as e:
        print(f"  ⚠ ES Index 创建失败 (可稍后重试): {e}")

    # 索引文档
    if args.dir:
        print(f"[3/3] 索引目录: {args.dir}")
        dir_path = Path(args.dir)
        if not dir_path.exists():
            print(f"  ❌ 目录不存在: {args.dir}")
            return
        try:
            total = indexer.index_directory(str(dir_path.resolve()), domain=args.domain)
            print(f"  ✅ 索引完成，共 {total} 个文本块")
        except Exception as e:
            print(f"  ❌ 索引失败: {e}")
    elif args.file:
        print(f"[3/3] 索引文件: {args.file}")
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"  ❌ 文件不存在: {args.file}")
            return
        try:
            total = indexer.index_document(str(file_path.resolve()), domain=args.domain)
            print(f"  ✅ 索引完成，共 {total} 个文本块")
        except Exception as e:
            print(f"  ❌ 索引失败: {e}")
    elif args.create_collection:
        print("[3/3] 仅创建 Collection，跳过文档索引")
    else:
        parser.print_help()


if __name__ == "__main__":
    asyncio.run(main())
