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


def _find_heading_positions(text: str) -> list[dict[str, Any]]:
    """
    元テキスト `text` から見出し行の位置（文字オフセット）をすべて検出し、
    見出し階層（パンくず）を付与したリストを返す。
    """
    logger.info("見出し位置の検出を開始します（テキスト長: %d 文字）", len(text))

    headings: list[dict[str, Any]] = []
    # 現在の見出し階層を保持する辞書（例: {2: "第1章...", 3: "1.1 ..."}）
    current_hierarchy: dict[int, str] = {}

    for match in HEADING_PATTERN.finditer(text):
        level = len(match.group(1))  # '#' の個数（1〜5）
        title = match.group(2).strip()  # 見出し文字列
        line_start = match.start()  # 見出し行の先頭インデックス（text 上）
        line_end = match.end()  # 見出し行の末尾インデックス（改行を除く）

        # 自分と同じか深い階層の見出し情報はリセットし、現在階層を更新する
        for deeper_level in [lvl for lvl in current_hierarchy if lvl >= level]:
            del current_hierarchy[deeper_level]
        current_hierarchy[level] = title

        # 現時点での見出し階層を metadata 形式（"Header 2": "..." など）に整形する
        hierarchy_snapshot = {
            LEVEL_TO_HEADER_KEY[lvl]: name
            for lvl, name in sorted(current_hierarchy.items())
            if lvl >= 2  # Header 2 以降を対象にする場合（必要に応じて 1 も含める）
        }

        heading_info = {
            "level": level,
            "title": title,
            "line_start": line_start,
            "line_end": line_end,
            "hierarchy": hierarchy_snapshot,
        }
        headings.append(heading_info)

        logger.debug(
            "見出し検出: level=%d, start=%d, end=%d, title=%r",
            level,
            line_start,
            line_end,
            title,
        )

    logger.info("見出し位置の検出が完了しました（検出数: %d 件）", len(headings))
    return headings


def _split_span_with_overlap(
    text: str,
    span_start: int,
    span_end: int,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int]]:
    """
    指定された `[span_start, span_end)` の範囲内を、元 `text` 上のインデックスを
    保ったまま `chunk_size` 以下・`chunk_overlap` で分割し、(start, end) のタプル一覧を返す。
    """
    # 正常系ガード: overlap が chunk_size 以上になると無限ループや逆転の原因になるため防ぐ
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) は chunk_size ({chunk_size}) より小さくしてください。"
        )

    # セクション全体が chunk_size 以下なら分割せずにそのまま返す
    if span_end - span_start <= chunk_size:
        logger.debug(
            "セクション長(%d) <= chunk_size(%d) のため分割スキップ: [%d, %d)",
            span_end - span_start,
            chunk_size,
            span_start,
            span_end,
        )
        return [(span_start, span_end)]

    sub_spans: list[tuple[int, int]] = []
    current_start = span_start
    step = chunk_size - chunk_overlap

    while current_start < span_end:
        # セクション終端（span_end）を超えないように切る
        current_end = min(current_start + chunk_size, span_end)

        # 可能ならチャンク末尾付近（後半の20%以内）の改行「\n」で区切り、文の途中切断を減らす
        search_floor = current_start + int((current_end - current_start) * 0.8)
        newline_pos = text.rfind("\n", search_floor, current_end)
        if newline_pos != -1 and newline_pos > current_start:
            # 改行文字自体を含めるため +1
            current_end = newline_pos + 1

        sub_spans.append((current_start, current_end))
        logger.debug(
            "サブスパン切り出し: [%d, %d)（長さ: %d）",
            current_start,
            current_end,
            current_end - current_start,
        )

        # すでにセクション末尾に到達していれば終了
        if current_end >= span_end:
            break

        # 次の開始位置を進める（overlap 分だけ戻る）
        next_start = current_end - chunk_overlap
        # 万が一進まないケースを防ぐガード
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
    見出し位置を検出して元 `text` 上の `[start, end)` スパンを切り出し、
    `chunks` と `metadatas`（`start_char`, `end_char` 付き）を返す。
    """
    logger.info(
        "見出しスパン分割処理を開始します（chunk_size=%d, chunk_overlap=%d）",
        chunk_size,
        chunk_overlap,
    )

    if not text:
        logger.info("入力テキストが空のため、空のリストを返します。")
        return [], []

    headings = _find_heading_positions(text)

    # セクション境界 `[section_start, section_end)` のリストを組み立てる
    sections: list[tuple[int, int, dict[str, Any]]] = []

    if not headings:
        # 見出しが1つもない場合は文書全体を1セクションとして扱う
        logger.debug("見出しが見つからなかったため、文書全体を1セクションとします。")
        sections.append((0, len(text), {}))
    else:
        # 最初の見出しより前に前文（タイトルや導入文）がある場合、その範囲も保持する
        first_heading_start = headings[0]["line_start"]
        if first_heading_start > 0:
            sections.append((0, first_heading_start, {"section_type": "preamble"}))
            logger.debug("見出し前セクションを追加: [0, %d)", first_heading_start)

        # 各見出しの開始位置から「次の見出しの直前（またはテキスト末尾）」までを1セクションとする
        for idx, heading in enumerate(headings):
            sec_start = heading["line_start"]
            if idx + 1 < len(headings):
                sec_end = headings[idx + 1]["line_start"]
            else:
                sec_end = len(text)

            sections.append((sec_start, sec_end, heading["hierarchy"]))
            logger.debug(
                "セクション確定 [%d/%d]: [%d, %d), title=%r",
                idx + 1,
                len(headings),
                sec_start,
                sec_end,
                heading["title"],
            )

    chunks: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for sec_idx, (sec_start, sec_end, hierarchy) in enumerate(sections):
        logger.debug(
            "セクション %d を処理中: [%d, %d)",
            sec_idx,
            sec_start,
            sec_end,
        )
        span_pairs = _split_span_with_overlap(
            text=text,
            span_start=sec_start,
            span_end=sec_end,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for start, end in span_pairs:
            # 元テキストからそのままスライスすることで、オフセットのズレを防ぐ
            chunk_text = text[start:end]

            # 空白・改行のみのチャンクは除外したい場合はここで判定する
            if not chunk_text.strip():
                logger.debug("空白のみのチャンクをスキップ: [%d, %d)", start, end)
                continue

            # 整合性チェック: 切り出した文字列が元テキストの該当範囲と完全一致するか確認
            assert text[start:end] == chunk_text, f"オフセット不整合: [{start}, {end})"

            metadata: dict[str, Any] = {
                **hierarchy,
                "start_char": start,
                "end_char": end,
            }
            chunks.append(chunk_text)
            metadatas.append(metadata)

    logger.info(
        "見出しスパン分割処理が完了しました（生成チャンク数: %d）",
        len(chunks),
    )
    return chunks, metadatas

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
