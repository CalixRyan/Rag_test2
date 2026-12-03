import json
import os
import streamlit as st
import tiktoken
from loguru import logger

from langchain_core.messages import ChatMessage
from langchain_ollama import ChatOllama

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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HISTORY_FILE = os.path.join(BASE_DIR, "chat_history.json")


def save_messages_to_file(messages):
    """대화 기록을 JSON 파일에 저장"""
    data = [{"role": msg.role, "content": msg.content} for msg in messages]
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_messages_from_file():
    """재시작 시 JSON 파일에서 이전 대화 기록 불러오기"""
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return [
                ChatMessage(role=item["role"], content=item["content"])
                for item in data
            ]
        except Exception as e:
            logger.error(f"히스토리 로드 실패: {e}")
    return []


def format_history_text(messages, max_turns=10):
    """이전 대화 기록을 프롬프트용 문자열로 변환"""
    recent = messages[-max_turns:]
    lines = []
    for msg in recent:
        role_label = "사용자" if msg.role == "user" else "AI"
        lines.append(f"- {role_label}: {msg.content}")
    return "\n".join(lines)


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


def get_vectorstore(text_chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    vectordb = FAISS.from_documents(text_chunks, embeddings)
    return vectordb


def main():

    global retriever

    st.set_page_config(
        page_title="Streamlit_remote_RAG",
        page_icon=":books:")

    st.title("_RAG_test4 :red[Q/A Chat]_ :books:")

    if "messages" not in st.session_state:
        st.session_state["messages"] = load_messages_from_file()

    if "display_messages" not in st.session_state:
        st.session_state["display_messages"] = []

    # 채팅 대화기록을 점검
    if "store" not in st.session_state:
        st.session_state["store"] = dict()

    def print_history():
        for msg in st.session_state.display_messages:
            st.chat_message(msg.role).write(msg.content)

    def add_history(role, content):
        st.session_state.messages.append(ChatMessage(role=role, content=content))
        save_messages_to_file(st.session_state.messages)

    def add_display(role, content):
        st.session_state.display_messages.append(ChatMessage(role=role, content=content))

    if "processComplete" not in st.session_state:
        st.session_state.processComplete = None

    if "retriever" not in st.session_state:
        st.session_state.retriever = None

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

    def format_docs(docs):
        # 검색한 문서 결과를 하나의 문단으로 합쳐줍니다.
        return "\n\n".join(doc.page_content for doc in docs)

    RAG_PROMPT_TEMPLATE = """당신은 동서울대학교 컴퓨터소프트웨어과 안내 AI 입니다.
        이전 대화 기록과 검색된 문맥을 사용하여 질문에 맞는 답변을 30단어 이내로 하세요.
        답을 모른다면 모른다고 답변하세요.
        Chat History: {chat_history}
        Question: {question}
        Context: {context}
        Answer:"""

    print_history()

    if user_input := st.chat_input("메시지를 입력해 주세요"):
        history_text = format_history_text(st.session_state.messages)

        # 사용자가 입력한 내용
        add_history("user", user_input)
        add_display("user", user_input)
        st.chat_message("user").write(f"{user_input}")
        with st.chat_message("assistant"):

            llm = RemoteRunnable("https://unmovable-lapped-pendant.ngrok-free.dev/llm/")
            chat_container = st.empty()

            if st.session_state.processComplete == True:
                prompt1 = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

                retriever = st.session_state['retriever']
                # 체인을 생성합니다.
                rag_chain = (
                    {
                        "context": retriever | format_docs,
                        "question": RunnablePassthrough(),
                        "chat_history": lambda _: history_text if history_text else "없음",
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
                full_answer = "".join(chunks)
                add_history("ai", full_answer)
                add_display("ai", full_answer)

            else:
                if history_text:
                    prompt_input = (
                        "아래 이전 대화 기록에서 사용자가 알려준 정보(예: 김기원의 주소, 전화번호 등)는 "
                        "현재 질문과 직접 관련이 있을 때만 참고해서 한국어로 간결하게 답변하세요. "
                        "관련이 없는 일반 질문이나 별개 주제에는 이전 대화 정보를 억지로 적용하지 마세요.\n\n"
                        f"[이전 대화 기록]\n{history_text}\n\n"
                        f"[질문]\n{user_input}"
                    )
                else:
                    prompt_input = user_input

                prompt2 = ChatPromptTemplate.from_template(
                    "다음의 질문에 간결하게 답변해 주세요:\n{input}"
                )

                # 체인을 생성합니다.
                chain = prompt2 | llm | StrOutputParser()

                answer = chain.stream(prompt_input)  # 문서에 대한 질의
                chunks = []
                for chunk in answer:
                    chunks.append(chunk)
                    chat_container.markdown("".join(chunks))
                full_answer = "".join(chunks)
                add_history("ai", full_answer)
                add_display("ai", full_answer)


if __name__ == '__main__':
    main()