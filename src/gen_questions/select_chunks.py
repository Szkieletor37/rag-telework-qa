"""
select_chunks.py

- 質問生成のため、chunking を与えて、質問生成に適切な chunk を絞り込み保存するモジュール
- 時短のため、このコードは Gemini （ブラウザ, たぶん Gemini 4?）を用いて生成した。
"""

import json
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.config import DATA_DIR, GEMINI_API_KEY

SYSTEM_INSTRUCTION = """あなたはRAG評価用データセットを構築する評価エンジニアです。
与えられたチャンク一覧から、単一チャンクの根拠のみで事実に基づく簡易な質問（single-hop / simple）を作成するのに適したチャンクを30件選定してください。

遵守ルール:
1. 選定数は必ず30件とし、重複や入力に存在しない chunk_id を含めないこと。
2. metadata に含まれる見出し階層（章・節など）を確認し、特定のセクションに偏らないようできるだけ均等に分散させること。
3. 以下のチャンクは優先度を下げるか除外すること。
   - 極端に短く文脈や事実が欠落している断片
   - 目次・ヘッダ/フッタ・参照リンクのみで具体的な規定や事実が含まれないもの
   - 複数箇所の情報を突き合わせないと意味が通らない記述
4. 推測や外部知識を交えず、提供されたチャンクデータのみに基づいて判断すること。"""


class SelectedChunkItem(BaseModel):
    chunk_id: str = Field(description="選定したチャンクのID（例: chunk_0022）")
    reason: str = Field(description="単一チャンクで質問作成に適している簡潔な理由")


class ChunkSelectionResult(BaseModel):
    selected_chunks: list[SelectedChunkItem] = Field(
        description="偏りなく選定された30件のチャンク情報"
    )


def load_chunks_jsonl(jsonl_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if "chunk_id" not in obj:
                raise ValueError(f"{jsonl_path}:{line_no} に 'chunk_id' がありません。")
            records.append(obj)
    return records


def select_chunks_for_simple_qa(
    chunks_path: Path,
    *,
    num_select: int = 30,
    model_name: str = "gemini-3.6-flash",
) -> list[dict[str, Any]]:
    chunks = load_chunks_jsonl(chunks_path)
    if len(chunks) < num_select:
        raise ValueError(
            f"総チャンク数（{len(chunks)}）が選定目標数（{num_select}）未満です。"
        )

    # 入力JSONLをそのままコンテキストとして渡す
    chunks_payload = "\n".join(
        json.dumps(c, ensure_ascii=False) for c in chunks
    )
    user_prompt = (
        f"<chunks>\n{chunks_payload}\n</chunks>\n\n"
        f"上記のチャンク一覧をもとに、章・節の偏りを抑えつつ、"
        f"単一チャンクで完結する質問作成に適したチャンクを{num_select}件選び、"
        f"chunk_id と選定理由を返してください。"
    )

    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=ChunkSelectionResult,
            temperature=0.2,
        ),
    )

    if not response.text:
        raise RuntimeError("モデルから空のレスポンスが返されました。")

    parsed = ChunkSelectionResult.model_validate_json(response.text)

    chunk_map = {c["chunk_id"]: c for c in chunks}
    seen_ids: set[str] = set()
    selected_records: list[dict[str, Any]] = []

    for item in parsed.selected_chunks:
        cid = item.chunk_id
        if cid not in chunk_map:
            continue
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        selected_records.append(
            {
                "chunk_id": cid,
                "reason": item.reason,
                "chunk": chunk_map[cid],
            }
        )
        if len(selected_records) >= num_select:
            break

    if len(selected_records) != num_select:
        raise RuntimeError(
            f"有効な選定件数が {len(selected_records)} 件となり、目標の {num_select} 件に達しませんでした。"
        )

    return selected_records


if __name__ == "__main__":
    input_file = DATA_DIR / "chunks" / "chunks_20261202_104018.jsonl"

    output_file = DATA_DIR / "selected_chunks" / f"selected_{input_file.stem}_30.json"

    results = select_chunks_for_simple_qa(input_file, num_select=30)
    output_file.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {len(results)} selected chunks to {output_file}")