import hashlib
from typing import List

from .retrieval import RetrievalResult


def simhash(text: str) -> int:
    """简化的 SimHash，用于去重"""
    tokens = text.split()
    v = [0] * 64
    for token in tokens:
        h = int(hashlib.md5(token.encode()).hexdigest()[:16], 16)
        for i in range(64):
            if h & (1 << i):
                v[i] += 1
            else:
                v[i] -= 1
    result = 0
    for i in range(64):
        if v[i] > 0:
            result |= (1 << i)
    return result


def hamming_distance(a: int, b: int) -> int:
    """汉明距离"""
    return (a ^ b).bit_count()


def reciprocal_rank_fusion(
    results_list: List[List[RetrievalResult]], k: int = 60
) -> List[RetrievalResult]:
    """RRF 多路结果融合"""
    scores: dict[str, tuple[float, RetrievalResult]] = {}

    for results in results_list:
        for rank, item in enumerate(results, start=1):
            rrf_score = 1.0 / (k + rank)
            if item.chunk_id in scores:
                old_score, _ = scores[item.chunk_id]
                scores[item.chunk_id] = (old_score + rrf_score, item)
            else:
                scores[item.chunk_id] = (rrf_score, item)

    sorted_items = sorted(scores.values(), key=lambda x: x[0], reverse=True)
    return [item for _, item in sorted_items]


def deduplicate(results: List[RetrievalResult], threshold: int = 3) -> List[RetrievalResult]:
    """SimHash 去重"""
    hashes: dict[int, tuple[RetrievalResult, float]] = {}

    for item in results:
        sh = simhash(item.content)
        is_dup = False
        for existing_sh, (existing_item, existing_score) in hashes.items():
            if hamming_distance(sh, existing_sh) < threshold:
                is_dup = True
                if item.score > existing_score:
                    hashes[sh] = (item, item.score)
                break
        if not is_dup:
            hashes[sh] = (item, item.score)

    deduped = [item for item, _ in hashes.values()]
    deduped.sort(key=lambda x: x.score, reverse=True)
    return deduped


def fuse_and_deduplicate(
    dense_results: List[RetrievalResult],
    sparse_results: List[RetrievalResult],
    exact_results: List[RetrievalResult],
) -> List[RetrievalResult]:
    """融合 + 去重一站式"""
    fused = reciprocal_rank_fusion([dense_results, sparse_results, exact_results])
    return deduplicate(fused)
