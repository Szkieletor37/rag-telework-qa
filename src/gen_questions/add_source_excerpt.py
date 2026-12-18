"""
add_source_excerpt.py

- generate_questions.py で生成された質問yamlに対し、正解ソースの文章と位置を付加する関数
- 時短のため、このコードは Gemini （ブラウザ, たぶん Gemini 4?）を用いて生成した。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, field_validator

# 配置場所に合わせてインポートパスを調整してください
from src.config import GEMINI_API_KEY
from src.rag.chunking import (
    AmbiguousExcerptError,
    ExcerptMismatchError,
    ExcerptNotFoundError,
    find_excerpt_span,
)

BATCH_SIZE = 5

SYSTEM_INSTRUCTION = """\
あなたはQAデータセット作成の支援アシスタントです。
与えられた各項目（question, ground_truth, ideal_chunks.text）について、
question と ground_truth を裏付ける根拠となる箇所を ideal_chunks.text の中から抜粋してください。

厳守事項:
1. 入力された各項目（index）に対して必ず1件ずつ source_excerpt を出力すること。
2. ideal_chunks.text に含まれる文字列を、改行・空白・句読点・文字種・記号・Markdown記法等を含め、一字一句変更せずそのまま出力すること。
3. 根拠となる段落（または質問に答えるために必要な連続する複数段落）をまるごと抜き出すこと。文の断片だけにしたり、無関係な段落まで広げすぎたりしないこと。
4. 推測・要約・言い換え・補完は一切行わないこと。
"""


class ExcerptBatchItem(BaseModel):
    index: int = Field(description="入力バッチ内で付与された index")
    source_excerpt: str = Field(
        description="ideal_chunks.text から根拠箇所を原文のまま一字一句変えずに抜粋した文字列"
    )

    @field_validator("source_excerpt")
    @classmethod
    def validate_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("source_excerpt が空です。")
        return v


class ExcerptBatchResponse(BaseModel):
    items: list[ExcerptBatchItem]


def get_ideal_chunk_text(item: dict[str, Any]) -> str:
    """YAML要素から ideal_chunks.text（または ideal_chunk.text）を取得する。"""
    for key in ("ideal_chunks", "ideal_chunk"):
        val = item.get(key)
        if isinstance(val, dict) and isinstance(val.get("text"), str):
            return val["text"]
        if isinstance(val, list) and val:
            first = val[0]
            if isinstance(first, dict) and isinstance(first.get("text"), str):
                return first["text"]
    raise KeyError("ideal_chunks.text（または ideal_chunk.text）が見つかりません。")


def extract_excerpts_batch(
    client: genai.Client,
    model: str,
    batch_payload: list[dict[str, Any]],
) -> dict[int, str]:
    """最大5件の質問データをまとめて Gemini API に送り、{batch_local_index: source_excerpt} を返す。"""
    prompt = (
        "以下の入力項目ごとに、根拠となる source_excerpt を抽出してください。\n\n"
        f"```json\n{json.dumps(batch_payload, ensure_ascii=False, indent=2)}\n```\n"
    )

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=ExcerptBatchResponse,
        ),
    )
    if not response.text:
        raise RuntimeError("Gemini API から空の応答が返されました。")

    parsed = ExcerptBatchResponse.model_validate(json.loads(response.text))
    result_map: dict[int, str] = {}
    for entry in parsed.items:
        if entry.index in result_map:
            raise ValueError(f"バッチ内で index={entry.index} が重複しています。")
        result_map[entry.index] = entry.source_excerpt

    expected_indices = {row["index"] for row in batch_payload}
    missing = expected_indices - set(result_map.keys())
    if missing:
        raise ValueError(f"バッチ出力に欠損 index があります: {sorted(missing)}")

    return result_map


def attach_span_from_markdown(
    item: dict[str, Any],
    excerpt: str,
    source_md_text: str,
    strict: bool = False,
) -> None:
    """元 Markdown テキスト上で source_excerpt の [start_char, end_char) を特定し item に格納する。"""
    try:
        start_char, end_char = find_excerpt_span(source_md_text, excerpt)
        item["source_excerpt"] = {
            "text": excerpt,
            "start_char": start_char,
            "end_char": end_char,
        }
    except (AmbiguousExcerptError, ExcerptNotFoundError, ExcerptMismatchError) as exc:
        if strict:
            raise
        item["source_excerpt"] = {
            "text": excerpt,
            "start_char": None,
            "end_char": None,
            "span_error": f"{type(exc).__name__}: {exc}",
        }


def process_yaml(
    input_yaml: Path,
    source_md: Path,
    output_yaml: Path,
    model: str,
    batch_size: int = BATCH_SIZE,
    strict: bool = False,
) -> None:
    raw = yaml.safe_load(input_yaml.read_text(encoding="utf-8"))
    source_md_text = source_md.read_text(encoding="utf-8")

    if isinstance(raw, list):
        items = raw
        container: Any = items
    elif isinstance(raw, dict) and isinstance(raw.get("questions"), list):
        items = raw["questions"]
        container = raw
    else:
        raise ValueError("想定外のYAML構造です（list または {'questions': list} を想定）。")

    client = genai.Client(api_key=GEMINI_API_KEY)

    valid_entries: list[tuple[int, dict[str, Any], str]] = []
    for global_idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        try:
            chunk_text = get_ideal_chunk_text(item)
            valid_entries.append((global_idx, item, chunk_text))
        except Exception as exc:
            if strict:
                raise RuntimeError(f"global_index={global_idx} の前処理に失敗しました: {exc}") from exc
            print(f"[WARN] global_index={global_idx} の前処理に失敗しました: {exc}")

    for start in range(0, len(valid_entries), batch_size):
        chunk_group = valid_entries[start : start + batch_size]
        batch_payload = [
            {
                "index": local_idx,
                "question": str(item.get("question", "")),
                "ground_truth": str(item.get("ground_truth", "")),
                "ideal_chunks": {"text": chunk_text},
            }
            for local_idx, (_, item, chunk_text) in enumerate(chunk_group)
        ]

        try:
            excerpts_by_local_idx = extract_excerpts_batch(
                client=client,
                model=model,
                batch_payload=batch_payload,
            )
            for local_idx, (global_idx, item, _) in enumerate(chunk_group):
                excerpt = excerpts_by_local_idx[local_idx]
                try:
                    attach_span_from_markdown(
                        item=item,
                        excerpt=excerpt,
                        source_md_text=source_md_text,
                        strict=strict,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"global_index={global_idx} のスパン特定に失敗しました: {exc}"
                    ) from exc
        except Exception as exc:
            if strict:
                raise RuntimeError(
                    f"バッチ (global_index {chunk_group[0][0]}..{chunk_group[-1][0]}) の処理に失敗しました: {exc}"
                ) from exc
            print(
                f"[WARN] バッチ (global_index {chunk_group[0][0]}..{chunk_group[-1][0]}) の処理に失敗しました: {exc}"
            )

    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    output_yaml.write_text(
        yaml.safe_dump(container, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="質問YAML（5問/バッチ）から Gemini で source_excerpt を抽出し、元Markdown上の文字オフセットを付与します。"
    )
    parser.add_argument("input_yaml", type=Path, help="入力となる質問YAMLファイルのパス")
    parser.add_argument("source_md", type=Path, help="オフセット算出対象の元Markdownファイルのパス")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="出力YAMLファイルのパス（未指定時は <入力名>_with_excerpt.yaml）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-3.5-flash",
        help="使用するGeminiモデル名",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="1回のAPIコールで処理する質問数（デフォルト: 5）",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="抽出やオフセット特定に失敗した際に例外で停止する",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_yaml = args.output or args.input_yaml.with_name(
        f"{args.input_yaml.stem}_with_excerpt{args.input_yaml.suffix}"
    )
    process_yaml(
        input_yaml=args.input_yaml,
        source_md=args.source_md,
        output_yaml=output_yaml,
        model=args.model,
        batch_size=args.batch_size,
        strict=args.strict,
    )


if __name__ == "__main__":
    main()