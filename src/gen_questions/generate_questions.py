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
import yaml
from tqdm import tqdm

from src.config import GEMINI_API_KEY, DATA_DIR

# ロガーの設定
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Step 2 用システムプロンプト
SYSTEM_INSTRUCTION = """あなたはRAGシステム評価用データセットを作成するAIエンジニアです。
与えられた5件のチャンクそれぞれについて、単一のチャンクのみを根拠として回答できる、難易度が低い事実確認型の質問（category: "simple" / single-hop）を1件ずつ（合計5問）作成してください。

遵守ルール:
1. 出力は必ず入力された5件のチャンクに対応させ、各チャンクから1問ずつ（計5問）生成すること。chunk_id と index は入力チャンクと完全に一致させること。
2. 質問（question）と正解（ground_truth）は、対象チャンクに明記された事実のみを根拠とし、外部知識や推測を混ぜないこと。
3. 複数チャンクの結合や高度な推論が必要な質問（multi-hop・応用問題）にはせず、該当チャンクを読めば直接答えられる平易で明確な質問にすること。
4. ground_truth は質問に対して正確かつ簡潔に答える文章とし、根拠となる記述を逸脱しないこと。
5. 提示された few-shot 例のトーンや構造を踏襲すること。"""


class GeneratedSimpleQAItem(BaseModel):
    """LLMから受け取る1問分の構造化スキーマ"""

    chunk_id: str = Field(description="根拠となるチャンクの chunk_id")
    index: int = Field(description="根拠となるチャンクの index")
    question: str = Field(description="単一チャンクで回答できる簡易な質問文")
    ground_truth: str = Field(description="チャンクの記述に基づく模範解答")

    @field_validator("question", "ground_truth")
    @classmethod
    def must_not_be_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("question および ground_truth は空文字にできません。")
        return v.strip()


class BatchSimpleQAResponse(BaseModel):
    """1回のAPIコール（5問）のレスポンススキーマ"""

    items: list[GeneratedSimpleQAItem] = Field(
        description="入力5チャンクに対応する5件の質問・正解ペア"
    )


class DatasetValidationError(Exception):
    """生成結果やチャンク整合性の検証エラー"""


def load_chunks_map(chunks_jsonl_path: Path) -> dict[str, dict[str, Any]]:
    """chunks.jsonl を読み込み、chunk_id をキーとした辞書を返す"""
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
                    f"{chunks_jsonl_path}:{line_num} のスキーマが不正です: {record}"
                )
            if chunk_id in chunks_map:
                raise DatasetValidationError(f"重複する chunk_id が検出されました: {chunk_id}")

            chunks_map[chunk_id] = record

    logger.info("合計 %d 件のチャンクをロードしました。", len(chunks_map))
    logger.debug("ロードした chunk_id 一覧: %s", list(chunks_map.keys()))
    return chunks_map


def load_selected_chunk_ids(selected_path: Path) -> list[str]:
    """Step 1 で選定された30件の chunk_id リストを読み込む"""
    logger.info("選定済みチャンク情報を読み込みます: %s", selected_path)
    data = json.loads(selected_path.read_text(encoding="utf-8"))

    # selected_chunks_30.json（辞書のリスト）または chunk_id 文字列のリストの両方に対応
    if isinstance(data, list):
        ids: list[str] = []
        for entry in data:
            if isinstance(entry, str):
                ids.append(entry)
            elif isinstance(entry, dict) and "chunk_id" in entry:
                ids.append(entry["chunk_id"])
            else:
                raise DatasetValidationError(f"不正な選定エントリ形式です: {entry}")
        logger.info("選定済みチャンクIDを %d 件取得しました。", len(ids))
        return ids

    raise DatasetValidationError("選定済みチャンクJSONのトップレベルがリストではありません。")


def load_few_shot_yaml(few_shot_path: Path) -> str:
    """few-shot として渡す simple.yaml の内容を読み込む"""
    logger.info("few-shot YAML を読み込みます: %s", few_shot_path)
    content = few_shot_path.read_text(encoding="utf-8").strip()
    if not content:
        raise DatasetValidationError(f"few-shot ファイルが空です: {few_shot_path}")
    return content


def validate_batch_items(
    batch_chunks: list[dict[str, Any]],
    response_items: list[GeneratedSimpleQAItem],
    chunks_map: dict[str, dict[str, Any]],
) -> None:
    """
    モデルが返した chunk_id / index および生成質問の妥当性を厳密に検証する。
    不適切な場合は DatasetValidationError を送出する。
    """
    expected_ids = [c["chunk_id"] for c in batch_chunks]
    returned_ids = [item.chunk_id for item in response_items]

    logger.debug("バッチ期待 chunk_id: %s", expected_ids)
    logger.debug("モデル返却 chunk_id: %s", returned_ids)

    if len(response_items) != len(batch_chunks):
        raise DatasetValidationError(
            f"生成件数が一致しません（期待: {len(batch_chunks)}, 実際: {len(response_items)}）。"
        )

    if len(set(returned_ids)) != len(returned_ids):
        raise DatasetValidationError(f"バッチ内で chunk_id が重複しています: {returned_ids}")

    if set(returned_ids) != set(expected_ids):
        raise DatasetValidationError(
            f"返却された chunk_id が入力バッチと一致しません（期待: {expected_ids}, 実際: {returned_ids}）。"
        )

    for item in response_items:
        # 1. 元のチャンク辞書と突き合わせ、index の整合性を検証
        if item.chunk_id not in chunks_map:
            raise DatasetValidationError(f"存在しない chunk_id が返されました: {item.chunk_id}")

        source_chunk = chunks_map[item.chunk_id]
        expected_index = source_chunk["index"]
        if item.index != expected_index:
            raise DatasetValidationError(
                f"chunk_id={item.chunk_id} の index が不整合です "
                f"（モデル返却: {item.index}, 元チャンク: {expected_index}）。"
            )

        # 2. 生成された質問・正解の基本的な妥当性チェック
        q = item.question.strip()
        gt = item.ground_truth.strip()
        chunk_text = source_chunk["chunk"]

        if len(q) < 8:
            raise DatasetValidationError(
                f"chunk_id={item.chunk_id} の質問が短すぎます: '{q}'"
            )
        if len(gt) < 5:
            raise DatasetValidationError(
                f"chunk_id={item.chunk_id} の ground_truth が短すぎます: '{gt}'"
            )
        # 複数チャンク跨ぎや外部参照を強く示唆する不適切な質問パターンの簡易チェック
        forbidden_phrases = ["第1章と第2章", "複数の資料", "他の節", "提供された情報以外"]
        if any(phrase in q or phrase in gt for phrase in forbidden_phrases):
            raise DatasetValidationError(
                f"chunk_id={item.chunk_id} の質問/解答に単一チャンク逸脱の疑いがあります。"
            )
        # チャンク本文が極端に短い／空でないか再確認
        if not chunk_text.strip():
            raise DatasetValidationError(f"chunk_id={item.chunk_id} の本文が空です。")

        logger.debug(
            "検証OK: chunk_id=%s, index=%d, question='%s'",
            item.chunk_id,
            item.index,
            q,
        )


def generate_questions_for_batch(
    client: genai.Client,
    model_name: str,
    batch_chunks: list[dict[str, Any]],
    few_shot_yaml: str,
    chunks_map: dict[str, dict[str, Any]],
) -> list[GeneratedSimpleQAItem]:
    """5件のチャンクから5問を生成し、検証済みのアイテムリストを返す"""
    batch_jsonl = "\n".join(json.dumps(c, ensure_ascii=False) for c in batch_chunks)
    user_prompt = (
        f"<few_shot_examples>\n{few_shot_yaml}\n</few_shot_examples>\n\n"
        f'<target_chunks count="{len(batch_chunks)}">\n{batch_jsonl}\n</target_chunks>\n\n'
        f"上記の{len(batch_chunks)}件のチャンクそれぞれについて、"
        f"単一チャンクで回答可能な simple カテゴリの質問を1問ずつ（計{len(batch_chunks)}問）作成してください。"
    )

    logger.debug("Gemini API へリクエスト送信（チャンク数=%d）", len(batch_chunks))
    response = client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=BatchSimpleQAResponse,
            temperature=0.2,
        ),
    )

    if not response.text:
        raise DatasetValidationError("Gemini API から空のレスポンスが返されました。")

    parsed = BatchSimpleQAResponse.model_validate_json(response.text)
    validate_batch_items(batch_chunks, parsed.items, chunks_map)
    return parsed.items


def format_as_simple_yaml(
    validated_entries: list[tuple[GeneratedSimpleQAItem, dict[str, Any]]]
) -> str:
    """
    検証済みの (GeneratedSimpleQAItem, 元チャンク辞書) のリストを
    simple.yaml 形式の文字列に整形する（YAMLエスケープ崩れを防止）。
    """
    logger.info("生成結果（%d 問）を simple.yaml 形式に整形します。", len(validated_entries))
    yaml_records: list[dict[str, Any]] = []
    lines: list[str] = []

    for idx, (item, source_chunk) in enumerate(validated_entries, start=1):
        question_id = f"simple_{idx:03d}"
        metadata = source_chunk.get("metadata", {})

        # コメント行を人間が読みやすい形式で組み立てる
        header_comments = [f"# id: {question_id}"]
        for k, v in metadata.items():
            header_comments.append(f"#   {k}: {v}")

        record: dict[str, Any] = {
            "question_id": question_id,
            "category": "simple",
            "question": item.question,
            "ground_truth": item.ground_truth,
            "ideal_chunk": {
                "chunk_id": item.chunk_id,
                "index": item.index,
            },
        }
        yaml_records.append(record)

        # 1問ごとに yaml.safe_dump で安全にシリアライズし、見出しコメントを付与する
        dumped_item = yaml.safe_dump(
            [record],
            allow_unicode=True,
            sort_keys=False,
            indent=2,
        ).rstrip()

        lines.append("\n".join(header_comments))
        lines.append(dumped_item)
        lines.append("")  # 質問間の空行

    # 最終的なYAMLパース確認（構文エラーがないことを保証）
    full_yaml_str = "\n".join(lines).strip() + "\n"
    reparsed = yaml.safe_load(full_yaml_str)
    if not isinstance(reparsed, list) or len(reparsed) != len(validated_entries):
        raise DatasetValidationError("出力YAMLの再パース検証に失敗しました。")

    logger.debug("YAML再パース検証成功: 要素数=%d", len(reparsed))
    return full_yaml_str


def run_step2_pipeline(
    chunks_jsonl_path: Path,
    selected_chunks_path: Path,
    few_shot_yaml_path: Path,
    output_yaml_path: Path,
    *,
    target_total: int = 30,
    batch_size: int = 5,
    model_name: str = "gemini-3.5-flash",
) -> None:
    """Step 2 の全体パイプラインを実行する"""
    logger.info(
        "Step 2 処理を開始します（目標問数=%d, バッチサイズ=%d, モデル=%s）",
        target_total,
        batch_size,
        model_name,
    )

    chunks_map = load_chunks_map(chunks_jsonl_path)
    selected_ids = load_selected_chunk_ids(selected_chunks_path)
    few_shot_yaml = load_few_shot_yaml(few_shot_yaml_path)

    if len(selected_ids) != target_total:
        raise DatasetValidationError(
            f"選定チャンク数が目標と一致しません（期待: {target_total}, 実際: {len(selected_ids)}）。"
        )

    # 選定IDに対応するチャンク実体を取得
    selected_chunks: list[dict[str, Any]] = []
    for cid in selected_ids:
        if cid not in chunks_map:
            raise DatasetValidationError(f"選定された chunk_id が元データに存在しません: {cid}")
        selected_chunks.append(chunks_map[cid])

    client = genai.Client(api_key=GEMINI_API_KEY)
    validated_all: list[tuple[GeneratedSimpleQAItem, dict[str, Any]]] = []

    # 5件ずつのバッチに分割して実行
    batches = [
        selected_chunks[i : i + batch_size]
        for i in range(0, len(selected_chunks), batch_size)
    ]
    logger.info("全 %d バッチで質問生成を実行します。", len(batches))

    for batch_idx, batch in enumerate(
        tqdm(batches, desc="Generating simple QA batches", unit="batch"),
        start=1,
    ):
        logger.info("バッチ %d/%d を処理中（チャンク数=%d）", batch_idx, len(batches), len(batch))
        items = generate_questions_for_batch(
            client=client,
            model_name=model_name,
            batch_chunks=batch,
            few_shot_yaml=few_shot_yaml,
            chunks_map=chunks_map,
        )
        for item in items:
            validated_all.append((item, chunks_map[item.chunk_id]))

    if len(validated_all) != target_total:
        raise DatasetValidationError(
            f"最終的な生成問数が目標と一致しません（期待: {target_total}, 実際: {len(validated_all)}）。"
        )

    yaml_output = format_as_simple_yaml(validated_all)
    output_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    output_yaml_path.write_text(yaml_output, encoding="utf-8")
    logger.info("Step 2 完了: 生成YAMLを %s に保存しました。", output_yaml_path)


if __name__ == "__main__":
    chunks_jsonl_path = DATA_DIR / "chunks" / "chunks_20261202_104018.jsonl"
    selected_chunks_path = DATA_DIR / "selected_chunks" / f"selected_{chunks_jsonl_path.stem}_30.json"
    few_shot_yaml_path = DATA_DIR / "question" / "simple.yaml"
    output_yaml_path = DATA_DIR / "question" / f"simple_{chunks_jsonl_path.stem}.yaml"

    run_step2_pipeline(
        chunks_jsonl_path,
        selected_chunks_path,
        few_shot_yaml_path,
        output_yaml_path,
        target_total=30,
        batch_size=5,
        model_name="gemini-3.5-flash",
    )