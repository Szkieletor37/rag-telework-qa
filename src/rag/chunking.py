"""
chunking.py
チャンキングに関する処理をまとめたモジュール
"""

from datetime import datetime
import json
from logging import DEBUG, getLogger
from pathlib import Path
from typing import Any
import re
from zoneinfo import ZoneInfo

from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter

logger = getLogger(__name__)
logger.setLevel(DEBUG)

# Markdown の見出し行（行頭が '#' の1〜5個 + 半角スペース + 見出しテキスト）を検出する正規表現
# re.MULTILINE を指定することで、^ と $ が各行の先頭・末尾にマッチする
HEADING_PATTERN = re.compile(r"^(#{1,5}) +(.+?)[ \t]*$", re.MULTILINE)

# レベル番号から metadata キー名へ変換するマッピング（chunking.py の Header 2〜5 に合わせる）
LEVEL_TO_HEADER_KEY = {
    1: "Header 1",
    2: "Header 2",
    3: "Header 3",
    4: "Header 4",
    5: "Header 5",
}

class ExcerptNotFoundError(ValueError):
    """抜粋文字列が対象 Markdown 上で特定できない場合に送出する例外"""


class AmbiguousExcerptError(ValueError):
    """抜粋文字列が対象 Markdown 上で複数箇所に一致し一意に特定できない場合に送出する例外"""


class ExcerptMismatchError(ValueError):
    """特定した [start_char, end_char) のスライスと期待抜粋が食い違う場合に送出する例外"""


def _normalize_newlines(text: str) -> str:
    """改行コードを '\\n' に正規化する"""
    return text.replace("\r\n", "\n").replace("\r", "\n")

def _find_heading_positions(text: str) -> list[dict[str, Any]]:
    """
    元テキスト text から見出し行の位置（文字オフセット）をすべて検出し、
    見出し階層（パンくず）を付与したリストを返す。
    """
    headings: list[dict[str, Any]] = []
    current_hierarchy: dict[int, str] = {}

    for match in HEADING_PATTERN.finditer(text):
        level = len(match.group(1))
        title = match.group(2).strip()
        line_start = match.start()
        line_end = match.end()

        for deeper_level in [lvl for lvl in current_hierarchy if lvl >= level]:
            del current_hierarchy[deeper_level]
        current_hierarchy[level] = title

        hierarchy_snapshot = {
            LEVEL_TO_HEADER_KEY[lvl]: name
            for lvl, name in sorted(current_hierarchy.items())
            if lvl >= 2
        }

        headings.append(
            {
                "level": level,
                "title": title,
                "line_start": line_start,
                "line_end": line_end,
                "hierarchy": hierarchy_snapshot,
            }
        )

    return headings


def _split_span_with_overlap(
    text: str,
    span_start: int,
    span_end: int,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int]]:
    """
    指定された [span_start, span_end) の範囲内を、元 text 上のインデックスを
    保ったまま chunk_size 以下・chunk_overlap で分割し、(start, end) のタプル一覧を返す。
    """
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) は chunk_size ({chunk_size}) より小さくしてください。"
        )

    if span_end - span_start <= chunk_size:
        return [(span_start, span_end)]

    sub_spans: list[tuple[int, int]] = []
    current_start = span_start

    while current_start < span_end:
        current_end = min(current_start + chunk_size, span_end)

        search_floor = current_start + int((current_end - current_start) * 0.8)
        newline_pos = text.rfind("\n", search_floor, current_end)
        if newline_pos != -1 and newline_pos > current_start:
            current_end = newline_pos + 1

        sub_spans.append((current_start, current_end))

        if current_end >= span_end:
            break

        next_start = current_end - chunk_overlap
        if next_start <= current_start:
            next_start = current_end
        current_start = next_start

    return sub_spans


def split_markdown_by_heading_spans(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 50,
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    見出し位置を検出して元 text 上の [start, end) スパンを切り出し、
    chunks と metadatas（start_char, end_char 付き）を返す。
    """
    normalized_text = _normalize_newlines(text)
    if not normalized_text:
        return [], []

    headings = _find_heading_positions(normalized_text)
    sections: list[tuple[int, int, dict[str, Any]]] = []

    if not headings:
        sections.append((0, len(normalized_text), {}))
    else:
        first_heading_start = headings[0]["line_start"]
        if first_heading_start > 0:
            sections.append((0, first_heading_start, {"section_type": "preamble"}))

        for idx, heading in enumerate(headings):
            sec_start = heading["line_start"]
            sec_end = headings[idx + 1]["line_start"] if idx + 1 < len(headings) else len(normalized_text)
            sections.append((sec_start, sec_end, heading["hierarchy"]))

    chunks: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for sec_start, sec_end, hierarchy in sections:
        span_pairs = _split_span_with_overlap(
            text=normalized_text,
            span_start=sec_start,
            span_end=sec_end,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for start, end in span_pairs:
            chunk_text = normalized_text[start:end]
            if not chunk_text.strip():
                continue

            assert normalized_text[start:end] == chunk_text, f"オフセット不整合: [{start}, {end})"

            metadata: dict[str, Any] = {
                **hierarchy,
                "start_char": start,
                "end_char": end,
            }
            chunks.append(chunk_text)
            metadatas.append(metadata)

    return chunks, metadatas


def find_excerpt_span(md: str, excerpt: str) -> tuple[int, int]:
    """
    改行を '\\n' に正規化した Markdown 文字列 `md` 上で、抜粋 `excerpt` が該当する
    (start_char, end_char) 半開区間を検索して返す。

    探索手順:
      1. 完全一致（出現回数1件）を検索する。複数ヒットした場合は AmbiguousExcerptError。
      2. 完全一致しない場合、空白・改行の連続（\\s+）を正規化したパターンで元文字列上の
         [start_char, end_char) にマッピングする。
      3. 見つからない場合は ExcerptNotFoundError、スライス不整合時は ExcerptMismatchError。
    """
    norm_md = _normalize_newlines(md)
    norm_excerpt = _normalize_newlines(excerpt).strip()

    if not norm_excerpt:
        raise ExcerptNotFoundError("抜粋文字列（excerpt）が空です。")

    # 1. 完全一致（出現回数1件）
    exact_starts = [m.start() for m in re.finditer(re.escape(norm_excerpt), norm_md)]
    if len(exact_starts) == 1:
        start_char = exact_starts[0]
        end_char = start_char + len(norm_excerpt)
        if norm_md[start_char:end_char] != norm_excerpt:
            raise ExcerptMismatchError(
                f"完全一致スライスが一致しません: [{start_char}, {end_char})"
            )
        return start_char, end_char

    if len(exact_starts) > 1:
        raise AmbiguousExcerptError(
            f"完全一致が {len(exact_starts)} 箇所にヒットしました: offsets={exact_starts}"
        )

    # 2. 空白・改行（\s+）を正規化したマッチングで norm_md 上の [start_char, end_char) を特定
    tokens = [re.escape(tok) for tok in re.split(r"\s+", norm_excerpt) if tok]
    if not tokens:
        raise ExcerptNotFoundError("抜粋文字列に有効なトークンが含まれていません。")

    flex_pattern = re.compile(r"\s+".join(tokens))
    flex_matches = list(flex_pattern.finditer(norm_md))

    if len(flex_matches) == 1:
        start_char = flex_matches[0].start()
        end_char = flex_matches[0].end()
        matched_slice = norm_md[start_char:end_char]

        # 正規化後の文字列同士が一致することを確認
        if re.sub(r"\s+", " ", matched_slice).strip() != re.sub(r"\s+", " ", norm_excerpt):
            raise ExcerptMismatchError(
                f"正規化一致後のテキストが食い違います: expected={norm_excerpt!r}, actual={matched_slice!r}"
            )
        return start_char, end_char

    if len(flex_matches) > 1:
        spans = [(m.start(), m.end()) for m in flex_matches]
        raise AmbiguousExcerptError(
            f"空白・改行正規化一致が {len(flex_matches)} 箇所にヒットしました: spans={spans}"
        )

    raise ExcerptNotFoundError(
        f"Markdown 上に該当する抜粋が見つかりませんでした: excerpt={norm_excerpt!r}"
    )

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
    elif strategy == "custom_markdown-header":
        return split_markdown_by_heading_spans(text, chunk_size, chunk_overlap)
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
