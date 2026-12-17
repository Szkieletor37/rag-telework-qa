from datetime import datetime
import json
from logging import getLogger, DEBUG
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from tqdm import tqdm

from src.config import RESULTS_DIR, RESULTS_TMP_DIR

logger = getLogger(__name__)
logger.setLevel(DEBUG)

def generate_metadata(execution_source: str, description="") -> dict:
    """実験結果のメタデータを生成する関数"""

    experiment_id = datetime.now(ZoneInfo("Asia/Tokyo")).strftime("exp_%Y%m%d_%H%M%S")
    created_at = datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y-%m-%d_%H:%M:%S+09:00")

    return {
        "experiment_id": experiment_id,
        "created_at": created_at,
        "execution_source": execution_source,
        "description": description
    }

def build_scoring_dataframe(
        evaluation_dataset: Any,
        results: Any,
        metadata: Any,
):
    rows = []
    for question_entry, result in zip(evaluation_dataset, results):
        generated_answer = result.get("generated_answer")
        scores = result.get("scores")

        rows.append(
            {
                "experiment_id": metadata.get("experiment_id", ""),
                "description": metadata.get("description", ""),
                "question_id": question_entry.get("question_id", ""),
                "question": question_entry.get("question", ""),
                "generated_answer": generated_answer,
                "is_correct": "",
                "is_refusal": "",
                "Hit@1": scores.get("hit_at_1"),
                "Hit@5": scores.get("hit_at_5"),
                "Hit@10": scores.get("hit_at_10"),
                "hit ranks@10": str(scores.get("hit_ranks_at_10")),
                "memo": "",
            }
        )

    columns = [
        "experiment_id", 
        "description",
        "question_id",
        "question",
        "generated_answer",
        "is_correct",
        "is_refusal",
        "Hit@1",
        "Hit@5",
        "Hit@10",
        "hit ranks@10",
        "memo",
    ]
    return pd.DataFrame(rows, columns=columns)


def save_scoring_csv(
        evaluation_dataset: Any,
        results: Any,
        metadata: Any,
        output_dir: Path
):
    df = build_scoring_dataframe(
        evaluation_dataset=evaluation_dataset,
        results=results,
        metadata=metadata
    )

    csv_path = output_dir / "scoring.csv"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    logger.debug(f"採点用CSVを出力しました: {csv_path}")

def save_experiment_result(evaluation_dataset: Any, results: Any, metadata: Any, inference_config: Any, indexing_config: Any, run_options: dict) -> None:
    """ 評価セット（質問、模範解答等）, 推論結果（検索Top-Kチャンク、回答）, パラメータを、JSONファイルとして保存する"""

    jst_timestamp = datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y%m%d_%H%M%S")

    dir_path = Path(run_options["save_dir"]) / jst_timestamp
    dir_path.mkdir(parents=True)

    logger.debug("実験結果のJSONファイル出力を開始します")
    for i, (question_entry, result) in enumerate(tqdm(zip(evaluation_dataset, results))):

        data = {
            "metadata": metadata,
            "config": {
                "indexing_config": indexing_config,
                "inference_config": inference_config,
                "run_options": run_options,
            },
            "results": [question_entry | result]
        }

        # 出力ファイル名は 1-index にする
        file_path = dir_path / f"result_{question_entry["question_id"]}.json"

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(
                data,
                f,
                ensure_ascii=False,
                indent=2
            )

    if run_options["execution_source"] == "cli":
        save_scoring_csv(
            evaluation_dataset=evaluation_dataset,
            results=results,
            metadata=metadata,
            output_dir=dir_path
        )

    logger.debug(f"完了: 実験結果を{dir_path}/ 下に出力しました。")

    return



