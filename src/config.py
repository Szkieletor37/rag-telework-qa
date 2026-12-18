import hashlib
from logging import basicConfig, getLogger
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


load_dotenv()

# プロジェクトルートの定義
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 各ディレクトリの定義
DATA_DIR = PROJECT_ROOT / "data"
RAW_PDF_DIR = DATA_DIR / "raw_pdf"
RAW_MD_DIR = DATA_DIR / "raw_md"
CLEANED_MD_DIR = DATA_DIR / "cleaned_md"
QUESTION_DIR = DATA_DIR / "question"
RESULTS_DIR = DATA_DIR / "results"
RESULTS_TMP_DIR = RESULTS_DIR / "tmp"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
INFERENCE_PROMPT_DIR = PROMPTS_DIR / "inference"
PREPROCESS_PROMPT_DIR = PROMPTS_DIR / "preprocess"

# ターゲット資料のファイル名
# 一部はソースコードのどこかでハードコードされているはず。要修正
# もし、ファイルをアップロード可能にする場合は動的に命名するように変更する
TARGET_DOCUMENT_NAME = "telework_guide_v1"

# DBのパスの定義
DB_DIR = PROJECT_ROOT / "chroma_db"

# 推論用プロンプトファイルのパス
INFERENCE_PROMPT_PATH = INFERENCE_PROMPT_DIR / "prompt_template.md"

# 環境変数
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
GEMINI_API_KEY_FREE = os.getenv('GEMINI_API_KEY_FREE')

# 前処理時のパラメータ
CLEANING_MODEL = "gemini-3.6-flash"

# インデックス構築時のパラメータ
CHUNK_SIZE = 250
CHUNK_OVERLAP = 50

# 推論時のパラメータ
INFERENCE_MODEL = "gemini-3.5-flash-lite"
INFERENCE_MODEL_TEMPERATURE = 0.1

# 検索関連のパラメータ
TOP_K = 5
EMBEDDING_MODEL = "ruri-v3-30m"

def get_generation_prompt_info(prompt_path: Path) -> dict:
    """回答生成時のプロンプトの内容等を取得する関数
    """
    content = prompt_path.read_text(encoding="utf-8")
    # 内容のSHA-256ハッシュを計算（最初の12桁を使用）
    prompt_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    return {
        "template_prompt_path": str(prompt_path),
        "template_prompt_hash": prompt_hash,
        "template_prompt_content": content,
    }


def get_indexing_config() -> dict:
    return {
        "debug": False,
        "embedding": {
            "model_name": EMBEDDING_MODEL
        },
        "chunking": {
            "strategy": "custom_markdown-header",
            "params": {
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP,
            }
        }
    }

def get_default_inference_config() -> dict:
    """推論用のデフォルトの config を返す関数
    """

    return {
        "generation": {
            "model_name": INFERENCE_MODEL,
            "temperature": INFERENCE_MODEL_TEMPERATURE,
            "prompt": get_generation_prompt_info(INFERENCE_PROMPT_PATH)
        },
        "retrieval": {
            "top_k": TOP_K,
            "collection_name": "local_md_custom_markdown-header_size250_ovl50_ruri-30m"
        },
    }

def get_default_run_options() -> dict:
    return {
        "save_dir": str(RESULTS_TMP_DIR),
        "log_level": "DEBUG",
        # CLI実行の場合、引数での指定必須
        # None = streamlit での実行
        "question_file": None,
        "execution_source": None,
    }

def build_inference_config(model_name, temperature, generation_prompt_path, top_k, collection_name) -> Any:
    """推論用の config の dict を、デフォルトの設定のうち引数指定があったものは上書きして返す関数
    """

    config = get_default_inference_config()

    if model_name is not None:
        config["generation"]["model_name"] = model_name

    if temperature is not None:
        config["generation"]["temperature"] = temperature

    if generation_prompt_path is not None:
        config["generation"]["prompt"] = get_generation_prompt_info(generation_prompt_path)

    if top_k is not None:
        config["retrieval"]["top_k"] = top_k

    if collection_name is not None:
        config["retrieval"]["collection_name"] = collection_name

    return config


def build_run_options(save_dir: Path, log_level: str, question_file_list: list, execution_source: str) -> Any:
    """検索・生成時の実行時オプションについて、デフォルトの値を取得し、引数で指定されたものは上書きする関数
    """

    run_options = get_default_run_options()

    if save_dir is not None:
        # JSON 保存時のために str に変換しておく
        # 使用時は Path に変換して使用する
        run_options["save_dir"] = str(save_dir)

    if log_level is not None:
        run_options["log_level"] = log_level

    if question_file_list is not None:
        run_options["question_file"] = [str(path) for path in question_file_list]

    if execution_source is not None:
        run_options["execution_source"] = execution_source

    return run_options

def setup_environment() -> None:
    """環境変数の設定とルートロガーの設定を行う関数"""

    # ロガーの設定
    FORMATTER = '[%(levelname)s %(asctime)s] [%(funcName)s] - %(message)s'
    # basicConfig は何も設定されてないときのみ有効
    basicConfig(format=FORMATTER)