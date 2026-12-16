"""
RAGの検索のためのベクトル化、インデックス作成等をまとめたモジュール。
"""

from logging import DEBUG, getLogger
from pathlib import Path
from typing import Any

import chromadb
from flatten_dict import flatten
import requests
import torch
import torch.nn.functional as F
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

from src.config import DB_DIR, EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
from src.utils import _check_l2_normalized
from src.rag.chunking import split_text

logger = getLogger(__name__)
logger.setLevel(DEBUG)

def get_embeddings(texts: list[str], win_host: Any, embedding_model: Any) -> list[float]:
    """短いテキストについての埋め込みベクトルを生成・取得する関数"""

    embeddings = []

    if embedding_model == "nomic-embed-text":
        for text in tqdm(texts):
            r = requests.post(
                f"http://{win_host}:12000/api/embed",
                json={"model": embedding_model, "input": text}
            )
            data = r.json()

            embedding = data["embeddings"][0]

            _check_l2_normalized(embedding)

            embeddings.append(embedding)

    elif embedding_model == "ruri-v3-30m":

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # HuggingFace からモデルをロード
        model = SentenceTransformer("cl-nagoya/ruri-v3-30m", device=device)

        # 埋め込みベクトルを生成
        embeddings = model.encode(texts, convert_to_tensor=True)
    else:
        raise ValueError(f"埋め込みモデルに対応していません: {embedding_model}")

    return embeddings


def generate_index(chroma_collection: Any, win_host: Any, md_path: Path, indexing_config: dict):
    """検索対象の資料のvector indexを構築して、chroma_dbへ格納する関数"""

    # markdown の読み込み
    logger.debug("資料のMarkdownファイルの読み込みを開始")
    md = md_path.read_text(encoding="UTF-8")
    logger.debug("完了: 資料のMarkdownファイルの読み込み")

    # チャンクに分割
    logger.debug("チャンクの分割の開始")
    chunks, metadatas = split_text(md, indexing_config["chunking"])

    logger.debug("完了: チャンクの分割")
    logger.debug(f"\t チャンク数: {len(chunks)}")

    if indexing_config["debug"] == True:
        logger.debug(f"注意: デバッグ用に、資料のチャンク数は 5 に制限しています")
        s = slice(50, 55)
        chunks = chunks[s]
        metadatas = metadatas[s]

    embeddings = get_embeddings(chunks, win_host, indexing_config["embedding"]["model_name"])
    ids = [f"telework_guide_{i}" for i in range(len(chunks))]

    chroma_collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas
    )

    logger.debug("完了: 全てのチャンクをべクタ化して Collection に格納")
    
    return

def init_chroma_client(db_path: Path):
    """ chroma_clientを初期化する関数"""

    # chroma_client の初期化
    chroma_client = chromadb.PersistentClient(db_path)

    return chroma_client


def create_chroma_collection(chroma_client: Any, collection_name: str, metadata: dict):
    """chroma_collection を作成する関数"""

    chroma_collection = chroma_client.create_collection(
        name=collection_name,
        metadata=metadata,
        configuration={
            "hnsw": {
                "space": "cosine",
            }
        }
    )
    logger.debug(f"CREATE: name: {collection_name}\nmetadata:{metadata}")

    return chroma_collection

def get_chroma_collection(chroma_client: Any, collection_name: str):
    """chroma_collection を取得する関数"""
    chroma_collection = chroma_client.get_collection(
        name=collection_name
    )

    logger.debug(f"GET: name={collection_name}\nmetadata: {chroma_collection.metadata}")

    return chroma_collection

def delete_chroma_collection(chroma_client: Any, collection_name: str):
    """ chroma_collection を削除する関数"""

    chroma_client.delete_collection(name=collection_name)

    return

def build_index(win_host: Any, md_path: Any, indexing_config: dict):

    logger.debug("chroma_client の初期化を開始")
    chroma_client = init_chroma_client(db_path=DB_DIR)

    if indexing_config["embedding"]["model_name"] == "nomic-embed-text":
        embed_model = "nomic"
    elif indexing_config["embedding"]["model_name"] == "ruri-v3-30m":
        embed_model = "ruri-30m"
    else:
        raise KeyError(f"indexing_config[\"embedding\"][\"model_name\"]が存在しません: {indexing_config["embedding"]["model_name"]}")

    chunk_strategy = indexing_config["chunking"]["strategy"]
    chunk_size = indexing_config["chunking"]["params"]["chunk_size"]
    chunk_overlap = indexing_config["chunking"]["params"]["chunk_overlap"]
    collection_name = f"local_md_{chunk_strategy}_size{chunk_size}_ovl{chunk_overlap}_{embed_model}"

    logger.debug(f"{chroma_client.list_collections()=}")

    if collection_name in [c.name for c in chroma_client.list_collections()]:
        delete_chroma_collection(chroma_client, collection_name)
        logger.debug(f"注意: 既存のCollection {collection_name}は削除されました")

    # 参照時のために metadata を付加
    # nested dict を受け付けないので flatten する
    metadata = flatten(indexing_config, reducer='dot')
    chroma_collection = create_chroma_collection(chroma_client, collection_name, metadata)

    logger.debug(chroma_collection)
    logger.debug(f"完了: Collection は新たに作成されました: {collection_name}")

    # インデックスの作成
    logger.debug("資料のインデックス化を開始")
    generate_index(chroma_collection, win_host, md_path, indexing_config)
    logger.debug("完了: 資料のインデックス化")

