"""
save_chunking.py
- 分析のためにチャンキングを保存する関数
- 本来はトップレベルに作成するべきではない（別のファイルと統合すべき）とか、いろいろ問題があるが、時間がないので汚いコードも許容する
"""

from logging import DEBUG, getLogger
from pathlib import Path

from src.config import setup_environment, CLEANED_MD_DIR, DATA_DIR
from src.rag.chunking import split_text, save_chunks

setup_environment()

logger = getLogger(__name__)
logger.setLevel(DEBUG)

def main():

    # 時間がないのであちこちハードコードする
    md_path = CLEANED_MD_DIR / "telework_guide_v1.md"

    md = md_path.read_text(encoding="UTF-8")

    chunking_config = {
        "strategy": "custom_markdown-header",
        "params": {
            "chunk_size": 1000,
            "chunk_overlap": 50,
        }
    }
    chunks, metadatas = split_text(md, chunking_config)

    output_dir = DATA_DIR / "chunks" / "tmp"

    output_path = save_chunks(chunks, metadatas, chunking_config, md_path, output_dir)
    logger.debug(f"chunking を保存しました: {output_path}")

    return


if __name__ == "__main__":
    main()