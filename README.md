# Naive RAG アプリケーション

## 概要
社内ドキュメント検索アプリを模して、Naive RAG によるシステムを実装しました。
* 前処理・検索・回答生成のパイプラインを実装しました。
* Streamlit によるローカルなチャット UI を備えています。
* 厚生労働省のガイドライン PDF を対象に評価用質問セットを作成し、chunking（分割手法） や埋め込みモデルの変更によって、検索・回答精度の向上を確認しました。

このアプリケーションは、就労移行支援事業所 Neuro Dive秋葉原の訓練の成果物（アウトプット）として作成しました。

**制作期間**: 2026/07~2026/12

## 工夫点・苦労点
### 性能向上
- 作成した質問セットに対して、当初の正答率が50%台だったが90%弱まで向上させた。
  - Markdown の Header に基づいて chunking を行い、さらに分割サイズを調整した
  - ベクトル埋め込みモデルを変更した

## ディレクトリ構成
```text
.
├── app.py                  # Streamlit チャット UI のエントリポイント
├── run_preprocessing.py    # PDF → Markdown 変換・整形スクリプト
├── build_index.py          # ChromaDB インデックス構築スクリプト
├── cli_eval.py             # 質問セットを用いた CLI 実行のスクリプト
├── pyproject.toml          # 依存関係・プロジェクト設定
├── .env.example            # 環境変数のテンプレート
├── prompts/                # 整形・回答生成等のプロンプト
├── src/
│   ├── config.py           # 各種設定値の定義
│   ├── rag/                # 前処理・検索・生成のコアとなる処理
│   └── eval/               # 評価に関する処理
└── data/
    ├── raw_pdf/            # 変換対象の元 PDF
    ├── cleaned_md/         # 前処理済みの Markdown
    ├── question/           # 評価用質問セット (YAML)
    └── results/            # 評価結果の出力先 (JSON)
```

## インストール方法
### 1. リポジトリのクローン
```sh
git clone <repository-url>
cd rag-telework-qa
```

### 2. 依存ライブラリのインストール
```sh
uv sync
```

### 3. 環境変数の設定
`.env.example`をコピーして`.env`を作成し、`GEMINI_API_KEY`を設定してください。
```sh
cp .env.example .env
```


### 4. 対象の資料の配置
以下のいずれかの方法で検索対象データを用意します。
* `./data/raw_pdf/`配下に PDF を配置して、前処理（Markdown への変換・整形）を実行する。
* または、`./data/cleaned_md`配下に、検索対象となる Markdown を直接配置する。

評価用の質問セットの作成には、[厚生労働省「テレワークの適切な導入及び実施の推進のためのガイドライン」](https://www.mhlw.go.jp/content/tw_guideline.pdf)を対象資料として使用しました。
* 以下のコマンドで `./data/raw_pdf/` 配下に配置できます。
```sh
curl -o ./data/raw_pdf/telework_guide.pdf https://www.mhlw.go.jp/content/tw_guideline.pdf
```
## 実行方法

### 前処理 (PDF → Markdown)
`./data/raw_pdf/` 配下の PDF を Markdown に変換・整形し、`./data/cleaned_md/` に出力します。
* **注意**: 整形時に Gemini API を使用しており、数円の料金がかかる可能性があります。
```sh
uv run run_preprocessing.py
```

### インデックス構築
`./data/cleaned_md/` の Markdown を分割・ベクトル化し、ChromaDB に保存します。
* 初回実行時、HuggingFace からモデルがダウンロードされます。
```sh
uv run build_index.py
```

### CLIでパイプラインを実行
質問セット(YAML)を読み込み、検索・回答生成を実行して結果を保存します。
* `uv run cli_eval.py -h` でヘルプが表示されます。
* 結果は `./data/results/` 配下に JSON で保存されます。
* **注意**: 回答生成に Gemini API を使用しており、数円の料金がかかる可能性があります。
```sh
uv run cli_eval.py \
	--save-dir ./data/results/ \
	--question-file \
		./data/question/simple/simple_20_chunks_20261202_104018_with_excerpt.yaml \
	--top-k 5 \
	--collection-name local_md_custom_markdown-header_size250_ovl50_ruri-30m \
	--model-name gemini-3.5-flash-lite \
	--temperature 0.1 \
	--generation-prompt-path ./prompts/inference/prompt_template.md
```

### Streamlit によるローカルでのチャットアプリのデモを実行
ローカル環境でチャット画面を起動します。
```sh
uv run streamlit run app.py
```

## 使用技術
* **言語**: Python 3.12
* **パッケージ管理**: uv
* **埋め込みモデル**: [cl-nagoya/ruri-v3-30m](https://huggingface.co/cl-nagoya/ruri-v3-30m)
* **ベクトルDB**: ChromaDB
* **LLM**: Google Gemini
  - Markdown整形: Gemini 3.6 Flash
  - 質問生成: Gemini 3.5 Flash
  - 回答生成: Gemini 3.5 Flash-Lite
* **UI**: Streamlit

## 謝辞
### 参考として利用したもの
作成にあたり、参考にした記事・リポジトリです。
* 評価指標を自動計算する箇所の一部（`./src/eval/metrics.py`の、資料中の正解箇所と取得チャンクの重なりから `Recall@k` を算出する箇所）: [【RAG】検索精度を測る｜y - note（ノート）](https://note.com/i38t7/n/n1dba3a373f07#9addc5bf-d8f8-49b1-8162-eeedf33f18e2)
* この`README.md`構成の参考: [dem3860/langchain_rag_system](https://github.com/dem3860/langchain_rag_system)
