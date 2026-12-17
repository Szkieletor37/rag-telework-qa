from logging import getLogger, DEBUG
import subprocess
import streamlit as st
import chromadb
import requests

from src.config import setup_environment, DB_DIR, CLEANED_MD_DIR, TARGET_DOCUMENT_NAME, build_inference_config, build_run_options, get_indexing_config
from src.utils import get_win_host
from src.rag.vector_store import init_chroma_client, get_chroma_collection, delete_chroma_collection, build_index
from src.rag.core import rag_core_pipeline
from src.rag.output import save_experiment_result, generate_metadata

setup_environment()

logger = getLogger(__name__)
logger.setLevel(DEBUG)


def main():

    inference_config = build_inference_config(None, None, None, None, None)

    run_options = build_run_options(
        save_dir=None, 
        log_level=None, 
        question_file_list=None, 
        execution_source="streamlit"
    )

    chroma_client = init_chroma_client(DB_DIR)

    chroma_collection = get_chroma_collection(chroma_client, inference_config["retrieval"]["collection_name"])

    indexing_config = chroma_collection.metadata

    logger.debug(f"indexing_config: {indexing_config}")

    if "collection" not in st.session_state:
        st.session_state.collection = chroma_collection
    
    win_host = get_win_host()

    # タイトル
    st.set_page_config(page_title="Local LLM Chat")

    # サイドバーの設定
    st.sidebar.title("設定")

    if st.sidebar.button("インデックス作成"):
        indexing_config = get_indexing_config()

        build_index(
            win_host, 
            md_path=(CLEANED_MD_DIR / (TARGET_DOCUMENT_NAME + ".md")), 
            indexing_config=indexing_config
        )

        chroma_collection = get_chroma_collection(chroma_client, inference_config["retrieval"]["collection_name"])
        st.session_state.collection = chroma_collection

        st.sidebar.success("インデックス作成完了")

        st.rerun()


    # 会話の履歴を保持
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # 会話の履歴をリセットするボタン
    if st.sidebar.button("会話をリセット"):
        st.session_state.messages = []
        st.rerun()

    # 会話の履歴を表示
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.write(m["content"])

    user_query_text = st.chat_input("メッセージを入力")

    if user_query_text:

        with st.chat_message("user"):
            st.write(user_query_text)

        st.session_state.messages.append({"role": "user", "content": user_query_text})

        evaluation_dataset = [{
            "question_id": None,
            "category": "demo",
            "question": user_query_text,
            "ground_truth": None,
            "ideal_source": [{
                "source": None,
                "text": None,
            }]
        }]

        results = rag_core_pipeline(evaluation_dataset, win_host, st.session_state.collection, inference_config, indexing_config, run_options)

        logger.debug(f"RAGの結果: {results}")
        # 検索チャンクを画面に表示する？
        #with st.chat_message('assistant'):
        #    st.write(f"RAGの結果: {result["retrieved_contexts"]}")

        metadata = generate_metadata(execution_source="streamlit", description="demo")

        save_experiment_result(
            evaluation_dataset,
            results,
            metadata, 
            inference_config,
            indexing_config,
            run_options
        )

        # 質問は常に1問なので、result[0]を取り出す
        result = results[0]
 
        with st.chat_message("assistant"):
            logger.debug(f"{result=}")
            st.write(result["generated_answer"])
        
        st.session_state.messages.append({"role": "assistant", "content": result["generated_answer"]})



if __name__ == "__main__":
    main()