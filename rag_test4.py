import os
import json

import streamlit as st
import tiktoken
from loguru import logger

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders import UnstructuredPowerPointLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langserve import RemoteRunnable

# [추가] 대화 기록과 벡터DB를 저장할 위치
HISTORY_FILE = "chat_history.json"
FAISS_DIR = "faiss_index"


# [추가] 파일에서 대화 기록 불러오기
def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


# [추가] 대화 기록을 파일에 저장하기
def save_history(messages):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)


def tiktoken_len(text):
    tokenizer = tiktoken.get_encoding("cl100k_base")
    tokens = tokenizer.encode(text)
    return len(tokens)


def get_text(docs):
    doc_list = []

    for doc in docs:
        file_name = doc.name  # doc 객체의 이름을 파일 이름으로 사용
        with open(file_name, "wb") as file:  # 파일을 doc.name으로 저장
            file.write(doc.getvalue())
            logger.info(f"Uploaded {file_name}")
        if '.pdf' in doc.name:
            loader = PyPDFLoader(file_name)
            documents = loader.load_and_split()
        elif '.docx' in doc.name:
            loader = Docx2txtLoader(file_name)
            documents = loader.load_and_split()
        elif '.pptx' in doc.name:
            loader = UnstructuredPowerPointLoader(file_name)
            documents = loader.load_and_split()

        doc_list.extend(documents)
    return doc_list


def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
        length_function=tiktoken_len
    )
    chunks = text_splitter.split_documents(text)
    return chunks


# [변경] 임베딩 모델은 한 번만 로드해서 재사용 (새로고침할 때마다 다시 로드하지 않도록)
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )


def get_vectorstore(text_chunks):
    vectordb = FAISS.from_documents(text_chunks, get_embeddings())
    vectordb.save_local(FAISS_DIR)  # [추가] 벡터DB를 폴더에 저장
    return vectordb


def main():

    st.set_page_config(
        page_title="Streamlit_remote_RAG",
        page_icon=":books:")

    st.title("_RAG_test4 :red[Q/A Chat]_ :books:")

    # [변경] 화면에 보여줄 대화는 새로고침하면 빈 상태로 시작
    #        (LLM이 기억할 대화는 chat_history.json 파일에 따로 계속 저장됨)
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # [변경] 메시지를 dict로 저장 (ChatMessage 객체는 JSON으로 저장이 안 됨)
    def print_history():
        for msg in st.session_state.messages:
            st.chat_message(msg["role"]).write(msg["content"])

    def add_history(role, content):
        # 1) 화면용 기록에 추가
        st.session_state.messages.append({"role": role, "content": content})
        # 2) 기억용 기록(파일)에도 추가해서 저장
        all_history = load_history()
        all_history.append({"role": role, "content": content})
        save_history(all_history)

    if "processComplete" not in st.session_state:
        st.session_state.processComplete = None

    if "retriever" not in st.session_state:
        st.session_state.retriever = None

    # [추가] 새로고침 후에도 저장해 둔 벡터DB가 있으면 다시 불러옴
    if st.session_state.retriever is None and os.path.exists(FAISS_DIR):
        vectorstore = FAISS.load_local(
            FAISS_DIR, get_embeddings(),
            allow_dangerous_deserialization=True  # 내가 직접 만든 파일이라 허용
        )
        st.session_state.retriever = vectorstore.as_retriever(search_type='mmr')
        st.session_state.processComplete = True

    with st.sidebar:
        uploaded_files = st.file_uploader("Upload your file", type=['pdf', 'docx'], accept_multiple_files=True)
        process = st.button("Process")


    if process:
        files_text = get_text(uploaded_files)
        text_chunks = get_text_chunks(files_text)
        vectorstore = get_vectorstore(text_chunks)
        retriever = vectorstore.as_retriever(search_type='mmr', verbose=True)
        st.session_state['retriever'] = retriever

        st.session_state.processComplete = True

    # [추가] 지금 문서가 처리되어 있는지 사이드바에 표시
    if st.session_state.processComplete:
        st.sidebar.success("문서 사용 중")
    else:
        st.sidebar.warning("문서 없음 - 파일을 올리고 Process를 눌러 주세요")

    def format_docs(docs):
        # 검색한 문서 결과를 하나의 문단으로 합쳐줍니다.
        return "\n\n".join(doc.page_content for doc in docs)

    # [추가] 지금까지의 대화를 글로 만들어 주는 함수 (LLM에게 같이 보내기 위해)
    def get_history_text():
        # 화면이 아니라 파일에 저장된 전체 기록에서 최근 10개를 사용
        recent = load_history()[-10:]
        lines = []
        for msg in recent:
            name = "사용자" if msg["role"] == "user" else "AI"
            lines.append(f"{name}: {msg['content']}")
        return "\n".join(lines)

    # [변경] 프롬프트에 이전 대화({history})를 추가
    # [변경] 언어 규칙과 "위의 답변" 같은 질문 처리 규칙을 정리
    RAG_PROMPT_TEMPLATE = """당신은 동서울대학교 컴퓨터소프트웨어과 안내 AI 입니다.
        검색된 문맥과 이전 대화 내용을 사용하여 질문에 맞는 답변을 30단어 이내로 하세요.
        사용자가 이전 대화에서 알려준 정보도 답변에 활용하세요.
        답을 모른다면 모른다고 답변하세요.
        이전 대화는 오래된 것부터 순서대로 적혀 있고, 맨 아래가 가장 최근 대화입니다.
        질문이 "위의 답변", "방금 말한 것"처럼 이전 대화를 가리키면 맨 아래의 AI 답변을 기준으로 하고, 검색된 문맥은 무시하세요.
        이전 대화:
        {history}
        Question: {question}
        Context: {context}
        (사용자가 다른 언어를 요청하지 않았다면 반드시 한국어로 답변하세요.)
        Answer:"""

    CHAT_PROMPT_TEMPLATE = """이전 대화 내용을 참고하여 다음의 질문에 간결하게 답변해 주세요.
        사용자가 이전 대화에서 알려준 정보도 답변에 활용하세요.
        이전 대화는 오래된 것부터 순서대로 적혀 있고, 맨 아래가 가장 최근 대화입니다.
        질문이 "위의 답변", "방금 말한 것"처럼 이전 대화를 가리키면 맨 아래의 AI 답변을 기준으로 하세요.
        이전 대화:
        {history}
        질문: {input}
        (사용자가 다른 언어를 요청하지 않았다면 반드시 한국어로 답변하세요.)
        답변:"""

    print_history()

    if user_input := st.chat_input("메시지를 입력해 주세요"):
        # [추가] 이번 질문을 저장하기 전에 이전 대화를 먼저 가져옴
        history_text = get_history_text()
        #사용자가 입력한 내용
        add_history("user", user_input)
        st.chat_message("user").write(f"{user_input}")
        with st.chat_message("assistant"):

            llm = RemoteRunnable("https://unmovable-lapped-pendant.ngrok-free.dev/llm/")
            chat_container = st.empty()

            if st.session_state.processComplete == True:
                prompt1 = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
                prompt1 = prompt1.partial(history=history_text)  # [추가] 이전 대화 넣기

                retriever = st.session_state['retriever']
                # 체인을 생성합니다.
                rag_chain = (
                    {
                        "context": retriever | format_docs,
                        "question": RunnablePassthrough(),
                    }
                    | prompt1
                    | llm
                    | StrOutputParser()
                )

                answer = rag_chain.stream(user_input)
                chunks = []
                for chunk in answer:
                    chunks.append(chunk)
                    chat_container.markdown("".join(chunks))
                add_history("assistant", "".join(chunks))

            else:
                prompt2 = ChatPromptTemplate.from_template(CHAT_PROMPT_TEMPLATE)
                prompt2 = prompt2.partial(history=history_text)  # [추가] 이전 대화 넣기

                # 체인을 생성합니다.
                chain = prompt2 | llm | StrOutputParser()

                answer = chain.stream(user_input)  # 문서에 대한 질의
                chunks = []
                for chunk in answer:
                    chunks.append(chunk)
                    chat_container.markdown("".join(chunks))
                add_history("assistant", "".join(chunks))


if __name__ == '__main__':
    main()
