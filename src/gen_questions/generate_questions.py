"""
generate_questions.py

- 絞り込まれた chunks から、Gemini API を用いてLLMに質問を生成させるモジュール
- 時短のため、このコードは Gemini （ブラウザ, たぶん Gemini 4?）を用いて生成した。
"""

import json
import logging
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, field_validator
from tqdm import tqdm
import yaml

from src.config import GEMINI_API_KEY, DATA_DIR

# ロガー設定
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

QUESTION_SYSTEM_INSTRUCTION = """あなたはRAGシステム評価用データセットを作成するAIエンジニアです。
与えられた各チャンクについて、その単一チャンクの記述のみを根拠として回答できる、難易度が低い事実確認型の質問（category: "simple" / single-hop）を1件ずつ作成してください。

遵守ルール:
1. 入力された各チャンクに対して、質問（question）を1件ずつ生成すること。chunk_id と index は入力チャンクと完全に一致させること。
2. 質問は、該当チャンクに明記された事実だけで答えられる具体的かつ平易な日本語にすること。
3. 複数チャンクの結合や外部の一般知識・推測が必要な質問にはしないこと。
4. 提示された few-shot 例の質問のトーン・粒度を踏襲すること。"""

GROUND_TRUTH_SYSTEM_INSTRUCTION = """あなたはRAGシステム評価用データセットを作成するAIエンジニアです。
与えられた「質問（question）」と「根拠チャンク（ideal_chunk）」のみをもとに、質問に対する正確な模範解答（ground_truth）と、根拠となる連続した原文抜粋（source_excerpt）を作成してください。

遵守ルール:
1. 入力された各項目に対して、ground_truth と source_excerpt を1件ずつ生成すること。chunk_id と index は入力と完全に一致させること。
2. ground_truth は提供されたチャンク本文（chunk）に明記された事実のみを根拠とし、外部知識・推測・独自解釈を混ぜないこと。
3. source_excerpt はチャンク本文（chunk）から一字一句変えずに抜き出した「単一で連続した文字列」とすること。要約や言い換えをしないこと。
4. source_excerpt は文の途中や1文だけの断片ではなく、根拠となる段落（または質問に答えるために必要な連続する複数段落）をまるごと抜き出すこと。関係のない段落まで広く含めすぎないこと。
5. 質問の問いかけに対して直接的かつ過不足なく答える文章とし、few-shot 例の回答スタイルに合わせること。"""

class GeneratedQuestionItem(BaseModel):
    """1回目のAPI呼び出し（質問生成）の1件分スキーマ"""

    chunk_id: str = Field(description="根拠チャンクの chunk_id")
    index: int = Field(description="根拠チャンクの index")
    question: str = Field(description="単一チャンクで回答できる簡易な質問文")

    @field_validator("question")
    @classmethod
    def validate_question_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("question が空です。")
        return cleaned


class BatchQuestionResponse(BaseModel):
    """1回目のAPI呼び出し（5問分）のレスポンススキーマ"""

    items: list[GeneratedQuestionItem]


class GeneratedGroundTruthItem(BaseModel):
    """2回目のAPI呼び出し（模範解答生成）の1件分スキーマ"""

    chunk_id: str = Field(description="根拠チャンクの chunk_id")
    index: int = Field(description="根拠チャンクの index")
    ground_truth: str = Field(description="チャンクの記述に基づく模範解答")
    source_excerpt: str = Field(description="根拠チャンク本文から連続して抜き出した原文")

    @field_validator("ground_truth")
    @classmethod
    def validate_gt_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("ground_truth が空です。")
        return cleaned


class BatchGroundTruthResponse(BaseModel):
    """2回目のAPI呼び出し（5件分）のレスポンススキーマ"""

    items: list[GeneratedGroundTruthItem]


class SimpleQAEntry(BaseModel):
    """質問と模範解答が揃った1件分のデータ"""

    chunk_id: str
    index: int
    question: str
    ground_truth: str
    source_excerpt: str


class DatasetValidationError(Exception):
    """チャンク整合性または生成結果の検証エラー"""


def load_chunks_map(chunks_jsonl_path: Path) -> dict[str, dict[str, Any]]:
    """chunks.jsonl を読み込み、chunk_id -> チャンク辞書 のマップを返す"""
    logger.info("チャンクファイルを読み込みます: %s", chunks_jsonl_path)
    chunks_map: dict[str, dict[str, Any]] = {}

    with chunks_jsonl_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            record = json.loads(raw)
            chunk_id = record.get("chunk_id")
            index = record.get("index")
            chunk_text = record.get("chunk")

            if not chunk_id or not isinstance(index, int) or not isinstance(chunk_text, str):
                raise DatasetValidationError(
                    f"{chunks_jsonl_path}:{line_num} の形式が不正です: {record}"
                )
            if chunk_id in chunks_map:
                raise DatasetValidationError(f"重複する chunk_id が存在します: {chunk_id}")

            chunks_map[chunk_id] = record

    logger.info("チャンクを %d 件読み込みました。", len(chunks_map))
    logger.debug("読み込んだ chunk_id 一覧: %s", list(chunks_map.keys()))
    return chunks_map


def load_selected_chunk_ids(selected_path: Path) -> list[str]:
    """Step 1 で選定された30件の chunk_id を読み込む"""
    logger.info("選定チャンクファイルを読み込みます: %s", selected_path)
    data = json.loads(selected_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise DatasetValidationError("選定チャンクJSONのトップレベルがリストではありません。")

    chunk_ids: list[str] = []
    for entry in data:
        if isinstance(entry, str):
            chunk_ids.append(entry)
        elif isinstance(entry, dict) and "chunk_id" in entry:
            chunk_ids.append(entry["chunk_id"])
        else:
            raise DatasetValidationError(f"不正な選定エントリです: {entry}")

    logger.info("選定チャンクIDを %d 件取得しました。", len(chunk_ids))
    return chunk_ids


def verify_chunk_identity(
    chunk_id: str,
    reported_index: int,
    chunks_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """モデルが返した chunk_id と index が元チャンク一覧と一致するか検証する"""
    if chunk_id not in chunks_map:
        raise DatasetValidationError(f"存在しない chunk_id が返されました: {chunk_id}")

    source_chunk = chunks_map[chunk_id]
    expected_index = source_chunk["index"]
    if reported_index != expected_index:
        raise DatasetValidationError(
            f"chunk_id={chunk_id} の index 不整合 "
            f"（返却値: {reported_index}, 元チャンク: {expected_index}）"
        )
    return source_chunk


def validate_questions_batch(
    batch_chunks: list[dict[str, Any]],
    question_items: list[GeneratedQuestionItem],
    chunks_map: dict[str, dict[str, Any]],
) -> dict[str, GeneratedQuestionItem]:
    """1回目（質問生成）の結果を検証し、chunk_id -> GeneratedQuestionItem で返す"""
    expected_ids = [c["chunk_id"] for c in batch_chunks]
    returned_ids = [item.chunk_id for item in question_items]

    logger.debug("質問生成 期待ID: %s / 返却ID: %s", expected_ids, returned_ids)

    if len(question_items) != len(batch_chunks):
        raise DatasetValidationError(
            f"質問生成件数が不一致です（期待: {len(batch_chunks)}, 実際: {len(question_items)}）"
        )
    if len(set(returned_ids)) != len(returned_ids):
        raise DatasetValidationError(f"質問生成結果で chunk_id が重複しています: {returned_ids}")
    if set(returned_ids) != set(expected_ids):
        raise DatasetValidationError(
            f"質問生成の chunk_id が入力バッチと一致しません（期待: {expected_ids}, 実際: {returned_ids}）"
        )

    forbidden_phrases = ["第1章と第2章", "複数の資料", "他の節", "提供された情報以外"]
    q_map: dict[str, GeneratedQuestionItem] = {}

    for item in question_items:
        source_chunk = verify_chunk_identity(item.chunk_id, item.index, chunks_map)
        q_text = item.question.strip()

        if len(q_text) < 8:
            raise DatasetValidationError(
                f"chunk_id={item.chunk_id} の質問文が短すぎます: '{q_text}'"
            )
        if any(phrase in q_text for phrase in forbidden_phrases):
            raise DatasetValidationError(
                f"chunk_id={item.chunk_id} の質問文に不適切な表現が含まれます: '{q_text}'"
            )
        if not source_chunk["chunk"].strip():
            raise DatasetValidationError(f"chunk_id={item.chunk_id} のチャンク本文が空です。")

        q_map[item.chunk_id] = item
        logger.debug("質問検証OK: chunk_id=%s, question='%s'", item.chunk_id, q_text)

    return q_map


def validate_ground_truth_batch(
    q_map: dict[str, GeneratedQuestionItem],
    gt_items: list[GeneratedGroundTruthItem],
    chunks_map: dict[str, dict[str, Any]],
) -> list[SimpleQAEntry]:
    """2回目（模範解答生成）の結果を検証し、質問と結合したリストを返す"""
    expected_ids = list(q_map.keys())
    returned_ids = [item.chunk_id for item in gt_items]

    logger.debug("模範解答生成 期待ID: %s / 返却ID: %s", expected_ids, returned_ids)

    if len(gt_items) != len(expected_ids):
        raise DatasetValidationError(
            f"模範解答生成件数が不一致です（期待: {len(expected_ids)}, 実際: {len(gt_items)}）"
        )
    if len(set(returned_ids)) != len(returned_ids):
        raise DatasetValidationError(f"模範解答結果で chunk_id が重複しています: {returned_ids}")
    if set(returned_ids) != set(expected_ids):
        raise DatasetValidationError(
            f"模範解答の chunk_id が質問バッチと一致しません（期待: {expected_ids}, 実際: {returned_ids}）"
        )

    entries: list[SimpleQAEntry] = []
    for item in gt_items:
        source_chunk = verify_chunk_identity(item.chunk_id, item.index, chunks_map)
        q_item = q_map[item.chunk_id]
        gt_text = item.ground_truth.strip()

        if len(gt_text) < 5:
            raise DatasetValidationError(
                f"chunk_id={item.chunk_id} の ground_truth が短すぎます: '{gt_text}'"
            )
        # 根拠チャンクの文字列と極端に無関係な模範解答でないか簡易チェック
        chunk_text = source_chunk["chunk"]
        if len(chunk_text) > 50 and len(gt_text) > len(chunk_text) * 2.5:
            raise DatasetValidationError(
                f"chunk_id={item.chunk_id} の ground_truth が元チャンクに対して過度に冗長です。"
            )

        # source_excerpt が source_chunk 中に含まれているかの validate
        norm_chunk = source_chunk["chunk"].replace("\r\n", "\n")
        norm_excerpt = item.source_excerpt.replace("\r\n", "\n").strip()
        if norm_excerpt not in norm_chunk:
            raise DatasetValidationError(
                f"chunk_id={item.chunk_id} の source_excerpt が対象チャンク内に見つかりません: '{norm_excerpt}'"
            )

        entries.append(
            SimpleQAEntry(
                chunk_id=item.chunk_id,
                index=item.index,
                question=q_item.question,
                ground_truth=gt_text,
                source_excerpt=norm_excerpt,
            )
        )
        logger.debug(
            "模範解答検証OK: chunk_id=%s, ground_truth='%s'",
            item.chunk_id,
            gt_text,
        )

    return entries


def call_generate_questions(
    client: genai.Client,
    model_name: str,
    batch_chunks: list[dict[str, Any]],
    few_shot_yaml: str,
    chunks_map: dict[str, dict[str, Any]],
) -> dict[str, GeneratedQuestionItem]:
    """1回目のAPI呼び出し：チャンク5件から質問のみを生成・検証する"""
    batch_jsonl = "\n".join(json.dumps(c, ensure_ascii=False) for c in batch_chunks)
    user_prompt = (
        f"<few_shot_examples>\n{few_shot_yaml}\n</few_shot_examples>\n\n"
        f'<target_chunks count="{len(batch_chunks)}">\n{batch_jsonl}\n</target_chunks>\n\n'
        f"上記の各チャンクについて、単一チャンクで回答可能な simple カテゴリの質問を1件ずつ作成してください。"
    )

    logger.debug("1回目APIコール（質問生成）送信: 件数=%d", len(batch_chunks))
    response = client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=QUESTION_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=BatchQuestionResponse,
            temperature=0.2,
        ),
    )

    if not response.text:
        raise DatasetValidationError("1回目APIコール（質問生成）で空のレスポンスが返されました。")

    parsed = BatchQuestionResponse.model_validate_json(response.text)
    return validate_questions_batch(batch_chunks, parsed.items, chunks_map)


def call_generate_ground_truths(
    client: genai.Client,
    model_name: str,
    q_map: dict[str, GeneratedQuestionItem],
    few_shot_yaml: str,
    chunks_map: dict[str, dict[str, Any]],
) -> list[SimpleQAEntry]:
    """2回目のAPI呼び出し：生成した質問と ideal_chunk を与えて模範解答を生成・検証する"""
    payload_rows: list[dict[str, Any]] = []
    for cid, q_item in q_map.items():
        source_chunk = chunks_map[cid]
        payload_rows.append(
            {
                "chunk_id": cid,
                "index": source_chunk["index"],
                "question": q_item.question,
                "ideal_chunk": {
                    "chunk_id": cid,
                    "index": source_chunk["index"],
                    "chunk": source_chunk["chunk"],
                },
            }
        )

    payload_jsonl = "\n".join(json.dumps(row, ensure_ascii=False) for row in payload_rows)
    user_prompt = (
        f"<few_shot_examples>\n{few_shot_yaml}\n</few_shot_examples>\n\n"
        f'<qa_targets count="{len(payload_rows)}">\n{payload_jsonl}\n</qa_targets>\n\n'
        f"上記の各項目について、question と ideal_chunk.chunk のみをもとに ground_truth を作成してください。"
    )

    logger.debug("2回目APIコール（模範解答生成）送信: 件数=%d", len(payload_rows))
    response = client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=GROUND_TRUTH_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=BatchGroundTruthResponse,
            temperature=0.1,
        ),
    )

    if not response.text:
        raise DatasetValidationError("2回目APIコール（模範解答生成）で空のレスポンスが返されました。")

    parsed = BatchGroundTruthResponse.model_validate_json(response.text)
    return validate_ground_truth_batch(q_map, parsed.items, chunks_map)


def format_as_simple_yaml(
    qa_entries: list[SimpleQAEntry],
    chunks_map: dict[str, dict[str, Any]],
) -> str:
    """検証済みの QA エントリを simple.yaml 形式の文字列へ整形する"""
    logger.info("全 %d 問を simple.yaml 形式へ整形します。", len(qa_entries))
    lines: list[str] = []

    for idx, entry in enumerate(qa_entries, start=1):
        question_id = f"simple_{idx:03d}"
        source_chunk = chunks_map[entry.chunk_id]
        metadata = source_chunk.get("metadata", {})

        header_comments = [f"# id: {question_id}"]
        for k, v in metadata.items():
            header_comments.append(f"#   {k}: {v}")

        record: dict[str, Any] = {
            "question_id": question_id,
            "category": "simple",
            "question": entry.question,
            "ground_truth": entry.ground_truth,
            "source_excerpt": entry.source_excerpt,
            "ideal_chunk": {
                "chunk_id": entry.chunk_id,
                "index": entry.index,
                "text": source_chunk["chunk"],
            },
        }

        dumped_item = yaml.safe_dump(
            [record],
            allow_unicode=True,
            sort_keys=False,
            indent=2,
        ).rstrip()

        lines.append("\n".join(header_comments))
        lines.append(dumped_item)
        lines.append("")

    full_yaml_str = "\n".join(lines).strip() + "\n"
    reparsed = yaml.safe_load(full_yaml_str)
    if not isinstance(reparsed, list) or len(reparsed) != len(qa_entries):
        raise DatasetValidationError("出力YAMLの再パース検証に失敗しました。")

    logger.debug("出力YAMLの再パース検証に成功しました（要素数=%d）。", len(reparsed))
    return full_yaml_str


def run_step2_two_stage(
    chunks_jsonl_path: Path,
    selected_chunks_path: Path,
    few_shot_yaml_path: Path,
    output_yaml_path: Path,
    *,
    target_total: int = 30,
    batch_size: int = 5,
    model_name: str = "gemini-2.5-flash",
) -> None:
    """質問生成（1回目）→ 模範解答生成（2回目）を5問バッチで実行し YAML 保存する"""
    logger.info(
        "2段階 Step 2 パイプラインを開始します（目標=%d問, バッチ=%d件, モデル=%s）",
        target_total,
        batch_size,
        model_name,
    )

    chunks_map = load_chunks_map(chunks_jsonl_path)
    selected_ids = load_selected_chunk_ids(selected_chunks_path)
    few_shot_yaml = few_shot_yaml_path.read_text(encoding="utf-8").strip()

    if not few_shot_yaml:
        raise DatasetValidationError(f"few-shot ファイルが空です: {few_shot_yaml_path}")
    if len(selected_ids) != target_total:
        raise DatasetValidationError(
            f"選定チャンク数が目標と一致しません（期待: {target_total}, 実際: {len(selected_ids)}）"
        )

    selected_chunks = [
        verify_chunk_identity(cid, chunks_map[cid]["index"], chunks_map)
        for cid in selected_ids
    ]
    batches = [
        selected_chunks[i : i + batch_size]
        for i in range(0, len(selected_chunks), batch_size)
    ]

    client = genai.Client(api_key=GEMINI_API_KEY)
    all_qa_entries: list[SimpleQAEntry] = []

    logger.info("全 %d バッチで2段階生成を実行します。", len(batches))
    for batch_idx, batch in enumerate(
        tqdm(batches, desc="Step2 (Question -> GroundTruth)", unit="batch"),
        start=1,
    ):
        logger.info("バッチ %d/%d の処理を開始します（チャンク数=%d）", batch_idx, len(batches), len(batch))

        # 1回目: 質問のみを生成
        q_map = call_generate_questions(
            client=client,
            model_name=model_name,
            batch_chunks=batch,
            few_shot_yaml=few_shot_yaml,
            chunks_map=chunks_map,
        )

        # 2回目: 生成した質問と ideal_chunk を渡して模範解答を生成
        batch_entries = call_generate_ground_truths(
            client=client,
            model_name=model_name,
            q_map=q_map,
            few_shot_yaml=few_shot_yaml,
            chunks_map=chunks_map,
        )
        all_qa_entries.extend(batch_entries)
        logger.info("バッチ %d/%d の生成・検証が完了しました。", batch_idx, len(batches))

    if len(all_qa_entries) != target_total:
        raise DatasetValidationError(
            f"最終問数が目標と一致しません（期待: {target_total}, 実際: {len(all_qa_entries)}）"
        )

    yaml_text = format_as_simple_yaml(all_qa_entries, chunks_map)
    output_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    output_yaml_path.write_text(yaml_text, encoding="utf-8")
    logger.info("Step 2 完了: %s に保存しました。", output_yaml_path)


if __name__ == "__main__":
    chunks_jsonl_path = DATA_DIR / "chunks" / "chunks_20261204_150726.jsonl"
    selected_chunks_path = DATA_DIR / "selected_chunks" / f"selected_{chunks_jsonl_path.stem}_30_test.json"
    few_shot_yaml_path = DATA_DIR / "question" / "simple" / "simple_5_by_hand.yaml"
    output_yaml_path = DATA_DIR / "question" / f"simple_30_{chunks_jsonl_path.stem}_test.yaml"


    run_step2_two_stage(
        chunks_jsonl_path,
        selected_chunks_path,
        few_shot_yaml_path,
        output_yaml_path,
        target_total=30,
        batch_size=5,
        model_name="gemini-3.5-flash",
    )