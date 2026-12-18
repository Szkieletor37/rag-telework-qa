"""
eval/metrics.py
評価の際に使用する関数をまとめたモジュール

一部実装において、 https://note.com/i38t7/n/n1dba3a373f07 中のコードを参考にした。
"""

from logging import getLogger, DEBUG
from typing import Any

from src.config import setup_environment

setup_environment()

logger = getLogger(__name__)
logger.setLevel(DEBUG)

def overlap_ratio(source_excerpt, retrieved):
    """
    検索結果と正解ソースの重複率を計算
    https://note.com/i38t7/n/n1dba3a373f07 中のコードを参考にした。
    """
    

    # 2つの区間の重なりを求める定石: 開始は大きい方、終了は小さい方
    start = max(retrieved["start_char"], source_excerpt["start_char"])
    end = min(retrieved["end_char"], source_excerpt["end_char"])

    # start >= end なら実際には重なっていない
    if start >= end:
        return 0.0

    # 「正解の何%がチャンクに含まれているか」を返す
    overlap_length = end - start
    gt_length = source_excerpt["end_char"] - source_excerpt["start_char"]
    return overlap_length / gt_length

def calc_recall_at_k(ground_truth_source, retrieved_sources, k, threshold=0.10):
    """
    Recall@kを計算
    https://note.com/i38t7/n/n1dba3a373f07 中のコードを参考にした。
    """
    logger.debug(f"{ground_truth_source=}")
    logger.debug(f"{retrieved_sources=}")
    top_k = retrieved_sources
    if len(retrieved_sources) > k:
        top_k = top_k[:k]  # 上位k件だけを評価対象に
    found = 0
    hit = False
    hit_ranks = []

    # 正解ソースが設定されている場合
    if ground_truth_source.get("source_excerpt", None) is not None:

        # 正解ソースを1つずつ見て、上位k件の中に閾値以上重なるものがあるか探す
        source_excerpt = ground_truth_source["source_excerpt"]
        for ret in top_k:
            if overlap_ratio(source_excerpt, ret) >= threshold:
                found += 1
                hit = True
                hit_ranks.append(ret["rank"])


    return hit, hit_ranks, found / len(ground_truth_source)

def calc_scores(question_entry: Any, retrieved_contexts_per_query: Any):

    logger.debug(f"{question_entry=}")
    logger.debug(f"{retrieved_contexts_per_query=}")

    hit_at_1, hit_ranks_at_1, recall_at_1 = calc_recall_at_k(question_entry, retrieved_contexts_per_query, 1)
    hit_at_5, hit_ranks_at_5, recall_at_5 = calc_recall_at_k(question_entry, retrieved_contexts_per_query, 5)
    hit_at_10, hit_ranks_at_10, recall_at_10 = calc_recall_at_k(question_entry, retrieved_contexts_per_query, 10)
    scores = {
        "recall_at_1": recall_at_1,
        "recall_at_5": recall_at_5,
        "recall_at_10": recall_at_10,
        "hit_at_1": hit_at_1,
        "hit_at_5": hit_at_5,
        "hit_at_10": hit_at_10,
        "hit_ranks_at_1": hit_ranks_at_1,
        "hit_ranks_at_5": hit_ranks_at_5,
        "hit_ranks_at_10": hit_ranks_at_10,
    }

    return scores

