"""
eval/metrics.py
評価の際に使用する関数をまとめたモジュール

一部実装において、 https://note.com/i38t7/n/n1dba3a373f07 中のコードを参考にした。
"""

from typing import Any

def overlap_ratio(retrieved, ground_truth):
    """
    検索結果と正解ソースの重複率を計算
    https://note.com/i38t7/n/n1dba3a373f07 中のコードを参考にした。
    """
    # 別のファイルなら重なりようがない
    if retrieved["file_path"] != ground_truth["file_path"]:
        return 0.0

    # 2つの区間の重なりを求める定石: 開始は大きい方、終了は小さい方
    start = max(retrieved["start_char"], ground_truth["start_char"])
    end = min(retrieved["end_char"], ground_truth["end_char"])

    # start >= end なら実際には重なっていない
    if start >= end:
        return 0.0

    # 「正解の何%がチャンクに含まれているか」を返す
    overlap_length = end - start
    gt_length = ground_truth["end_char"] - ground_truth["start_char"]
    return overlap_length / gt_length

def calc_recall_at_k(retrieved_sources, ground_truth_sources, k, threshold=0.05):
    """
    Recall@kを計算
    https://note.com/i38t7/n/n1dba3a373f07 中のコードを参考にした。
    """
    top_k = retrieved_sources[:k]  # 上位k件だけを評価対象に
    found = 0

    # 正解ソースを1つずつ見て、上位k件の中に閾値以上重なるものがあるか探す
    for gt in ground_truth_sources:
        for ret in top_k:
            if overlap_ratio(ret, gt) >= threshold:
                found += 1
                break  # 1つの正解につき1回だけカウント

    return found / len(ground_truth_sources)

def calc_scores(evaluation_dataset: Any, retrieved_contexts: Any, k: int=5):

    scores = []

    for question_entry, retrieved_contexts_per_entry in zip(evaluation_dataset, retrieved_contexts):


        recall_at_1 = calc_recall_at_k(question_entry, retrieved_contexts_per_entry, 1)
        recall_at_5 = calc_recall_at_k(question_entry, retrieved_contexts_per_entry, 5)
        recall_at_10 = calc_recall_at_k(question_entry, retrieved_contexts_per_entry, 10)
        score = {
            "recall_at_1": recall_at_1,
            "recall_at_5": recall_at_5,
            "recall_at_10": recall_at_10,
        }
        scores.append(score)

    return scores

