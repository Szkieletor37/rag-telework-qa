"""
cliからYAMLファイルを読み込み、質問を送付して回答を受け取るモジュール
"""

import argparse
from logging import getLogger, DEBUG
from pathlib import Path
from typing import Any
import yaml

from src.config import setup_environment, DB_DIR, QUESTION_DIR, build_inference_config, build_run_options, RESULTS_DIR, RESULTS_TMP_DIR
from src.utils import get_win_host
from src.rag.vector_store import init_chroma_client, get_chroma_collection
from src.rag.core import rag_core_pipeline
from src.rag.output import save_experiment_result, generate_metadata

setup_environment()

logger = getLogger(__name__)
logger.setLevel(DEBUG)

def make_parser() -> Any:
    """parserをargparseで作成する関数"""
    parser = argparse.ArgumentParser()

    # 実行時オプション
    parser.add_argument(
        '--save-dir',
        type=Path,
        help="保存先ディレクトリの指定"
    )
    parser.add_argument(
        '--log-level',
        choices=['DEBUG', 'INFO'],
        help="logger のレベルの指定"
    )

    # 質問のファイル指定
    parser.add_argument(
        '--question-file',
        type=Path,
        nargs='+',
        required=True,
        help="質問ファイルの指定"
    )

    # Retrieval （検索）
    parser.add_argument(
        '--top-k',
        type=int,
        help='検索時のチャンクの上位何件を取得するか'
    )
    parser.add_argument(
        '--collection-name',
        choices=[
            "local_md_custom_fixed-length",
            "local_md_langchain_markdown-header",
            "local_md_langchain_recursive-character",
        ],
        help='検索対象の chroma collection の名前'
    )

    # generation（生成）
    parser.add_argument(
        '--model-name',
        choices=['gemini-3.5-flash-lite'],
        help="回答生成時のモデル"
    )
    parser.add_argument(
        '--temperature',
        type=float,
        help="推論時の temperature"
    )
    parser.add_argument(
        '--generation-prompt-path',
        type=Path,
        help="回答生成時の prompt の path"
    )

    return parser

def load_yaml(yaml_path_list: Any) -> Any:
    """yamlファイルを読み込み、構造体に変換する関数"""

    evaluation_dataset = []
    for yaml_path in yaml_path_list:
        with Path(yaml_path).open("r", encoding="utf-8") as f:
            evaluation_dataset.extend(yaml.safe_load(f))

    return evaluation_dataset

def cli_eval(argv=None) -> Any:
    """CLIでYAMLファイルの質問を読み込み、1問ずつRAGに処理させて回答を保存する関数"""

    args = make_parser().parse_args(argv)

    inference_config = build_inference_config(
        model_name=getattr(args, "model_name", None),
        temperature=getattr(args, "temperature", None),
        generation_prompt_path=getattr(args, "generation_prompt_path", None),
        top_k=getattr(args, "top_k", None),
        collection_name=getattr(args, "collection_name", None),
    )

    run_options = build_run_options(
        save_dir=getattr(args, "save_dir", None),
        log_level=getattr(args, "log_level", None),
        question_file_list=getattr(args, "question_file", None)
    )
    logger.debug(f"{run_options=}")

    logger.debug("cli_eval()の処理を開始します……")

    chroma_client = init_chroma_client(DB_DIR)

    chroma_collection = get_chroma_collection(chroma_client, inference_config["retrieval"]["collection_name"])

    indexing_config = chroma_collection.metadata

    #queries = load_yaml(args.yaml)
    evaluation_dataset = load_yaml(run_options["question_file"])
    logger.debug(evaluation_dataset)

    # 埋め込みベクトル作成用の Ollama 起動のための情報を取得
    win_host = get_win_host()
    logger.debug(win_host)

    query_texts = [question_entry["question"] for question_entry in evaluation_dataset]
    results = rag_core_pipeline(query_texts, win_host, chroma_collection, inference_config, indexing_config)

    metadata = generate_metadata(execution_source="cli")

    save_experiment_result(
        evaluation_dataset,
        results,
        metadata,
        inference_config,
        indexing_config,
        run_options
    )

    logger.debug("完了: cli_eval()のすべての処理が完了しました。")

    return

if __name__ == "__main__":
    cli_eval()
