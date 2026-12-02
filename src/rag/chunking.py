"""
chunking.py
チャンキングに関する処理をまとめたモジュール
"""

from datetime import datetime
import json
from logging import DEBUG, getLogger
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter

logger = getLogger(__name__)
logger.setLevel(DEBUG)

def _split_fixed_length_custom(text: str, chunk_size: int, chunk_overlap: int) -> tuple[list[str], list[str]]:
    """
    固定長チャンキング（自前実装）で text を分割する関数
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - chunk_overlap
    return chunks, []

def _split_recursive_character(text: str, chunk_size: int, chunk_overlap: int) -> tuple[list[str], list[str]]:
    """
    langchain-text-splitterの実装で、区切り文字 separators で再帰的にテキスト分割を行う関数
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n", # 段落区切り
            "\n",   # 改行
            "。",   # 句点
            "！",   # 感嘆符
            "？",   # 疑問符
            "、",   # 読点
            " ",    # 空白
            "",     # 文字単位（優先順位最低）
        ]
    )

    return text_splitter.split_text(text), []

def _split_markdown_header(text: str, chunk_size: int, chunk_overlap: int) -> tuple[list[str], list[str]]:
    """
    langchain-text-splitter の実装で、Markdown の Header に基づいて text を分割する関数
    """

    # ターゲットとする telework_guide.md の見出しは最大5レベルまで
    # "#", Header 1 は文書全体のタイトルであり、今回は単一文書のみ扱うため除外
    #   複数文書を扱う際は Header 1 も含めたほうがよい
    headers_to_split_on = [
        ("##", "Header 2"),
        ("###", "Header 3"),
        ("####", "Header 4"),
        ("#####", "Header 5"),
    ]

    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on)

    # 返り値は LangChain.Document
    md_header_splits = markdown_splitter.split_text(text)

    # chunk size を制限する
    recursive_character_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n", # 段落区切り
            "\n",   # 改行
            "。",   # 句点
            "！",   # 感嘆符
            "？",   # 疑問符
            "、",   # 読点
            " ",    # 空白
            "",     # 文字単位（優先順位最低）
        ]
    )

    splits = recursive_character_splitter.split_documents(md_header_splits)

    metadatas = [
        # 空にならないようデフォルト値与える
        doc.metadata if doc.metadata else {"Header 1": "テレワークの適切な導入及び実施の推進のためのガイドライン"}
        for doc in splits
    ]
    chunks = [doc.page_content for doc in splits]

    for i, metadata in enumerate(metadatas):
        if metadata == {}:
            logger.error(f"error, {i}, {chunks[i]}")
            return

    return chunks, metadatas


def split_text(text: str, chunking_config: dict) -> tuple[list[str], list[str]]:
    """
    設定された strategy に基づいてチャンキングを行う関数
    """
    strategy = chunking_config["strategy"]
    chunk_size = chunking_config["params"]["chunk_size"]
    chunk_overlap = chunking_config["params"]["chunk_overlap"]

    if strategy == "custom_fixed-length":
        return _split_fixed_length_custom(text, chunk_size, chunk_overlap)
    elif strategy == "langchain_recursive-character":
        return _split_recursive_character(text, chunk_size, chunk_overlap)
    elif strategy == "langchain_markdown-header":
        return _split_markdown_header(text, chunk_size, chunk_overlap)
    else:
        raise ValueError(f"Unknown Chunking strategy: {strategy}")

def save_chunks(chunks: Any, metadatas: Any, chunking_config: Any, source_path: Path, output_dir: Path):
    """チャンキング結果と分割設定をファイルへ保存する関数"""

    if len(chunks) != len(metadatas):
        raise ValueError(
            f"chunks と matadatasの長さが一致しません: {len(chunks)} != {len(metadatas)}"
        )

    jst_timestamp = datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y%m%d_%H%M%S")

    output_path = output_dir / f"chunks_{jst_timestamp}.jsonl"

    with output_path.open("w", encoding="utf-8") as f:
        for idx, (chunk, metadata) in enumerate(zip(chunks, metadatas)):
            record = {
                "chunk_id": f"chunk_{idx:04d}",
                "index": idx,
                "chunk": chunk,
                "metadata": metadata,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    metadata_path = output_path.with_name(f"{output_path.stem}_meta.json")

    run_meta = {
        "source_path": str(source_path) if source_path is not None else None,
        "chunk_count": len(chunks),
        "chunking_config": chunking_config
    }
    metadata_path.write_text(
        json.dumps(run_meta, ensure_ascii=False), encoding="utf-8"
    )

    return output_path
