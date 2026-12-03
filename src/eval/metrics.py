"""
eval/metrics.py
評価の際に使用する関数をまとめたモジュール
"""

def overlap_ratio(retrieved, ground_truth):
    """
    検索結果と正解ソースの重複率を計算
    https://note.com/i38t7/n/n1dba3a373f07 中のコードを参考にした。
    """
    # 別のファイルなら重なりようがない
    if retrieved["file_path"] != ground_truth["file_path"]:
        return 0.0

    # 2つの区間の重なりを求める定石: 開始は大きい方、終了は小さい方
    start = max(retrieved["start_offset"], ground_truth["start_offset"])
    end = min(retrieved["end_offset"], ground_truth["end_offset"])

    # start >= end なら実際には重なっていない
    if start >= end:
        return 0.0

    # 「正解の何%がチャンクに含まれているか」を返す
    overlap_length = end - start
    gt_length = ground_truth["end_offset"] - ground_truth["start_offset"]
    return overlap_length / gt_length