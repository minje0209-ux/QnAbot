
import streamlit as st
import os
import time
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_classic.retrievers import SelfQueryRetriever
from langchain_classic.chains.query_constructor.schema import AttributeInfo
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from pinecone import Pinecone

# 1. 환경 변수 로드 (API 키 설정)
load_dotenv()

# CSS 스타일링 (다크 모드, 깔끔한 UI)
st.set_page_config(page_title="FAQ 챗봇", page_icon="🛍️", layout="wide")

st.markdown("""
<style>
    /* 전체 배경 및 폰트 설정 */
    body {
        font-family: 'Pretendard', sans-serif;
    }
    
    /* 채팅 메시지 박스 스타일 */
    .stChatMessage {
        border-radius: 15px;
        padding: 10px;
        margin-bottom: 10px;
    }
    
    /* 유저 메시지 스타일 */
    [data-testid="stChatMessage"][data-author="human"] {
        background-color: #e3f2fd;
        border: 1px solid #bbdefb;
        color: #0d47a1;
    }

    /* 봇 메시지 스타일 */
    [data-testid="stChatMessage"][data-author="ai"] {
        background-color: #f1f8e9;
        border: 1px solid #dcedc8;
        color: #33691e;
    }
    
    /* 헤더 스타일 */
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #2c3e50;
        margin-bottom: 1rem;
        text-align: center;
    }
    
    .sub-header {
        font-size: 1.2rem;
        color: #7f8c8d;
        text-align: center;
        margin-bottom: 2rem;
    }

    /* 사이드바 스타일 */
    [data-testid="stSidebar"] {
        background-color: #f8f9fa;
        border-right: 1px solid #e9ecef;
    }
</style>
""", unsafe_allow_html=True)

# 2. 리소스 캐싱 (매번 새로 로드하지 않도록)
@st.cache_resource
def get_rag_chain():
    # Pinecone 연결
    pinecone_api_key = os.getenv("PINECONE_API_KEY") # .env에서 로드
    if not pinecone_api_key:
         st.error("PINECONE_API_KEY가 없습니다. .env 파일을 확인해주세요.")
         return None

    index_name = "faq-chatbot-index3" # 사용자가 만든 인덱스 이름
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # VectorStore 초기화
    vector_store = PineconeVectorStore(
        index_name=index_name,
        embedding=embedding_model,
        pinecone_api_key=pinecone_api_key
    )

    # SelfQueryRetriever 설정
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    
    metadata_field_info = [
        AttributeInfo(
            name="category",
            description="FAQ의 카테고리. 가능한 값: ['반품/교환', '배송', '가입', '적립', '보증', 'A/S', '입고', '영수증', '수령', '결제', '주소', '취소']",
            type="string",
        ),
        AttributeInfo(
            name="question",
            description="FAQ 질문 내용",
            type="string",
        ),
        AttributeInfo(
            name="answer",
            description="FAQ 답변 내용",
            type="string",
        ),
    ]
    document_content_description = "쇼핑몰 고객들의 자주 묻는 질문(FAQ) 목록"
    
    retriever = SelfQueryRetriever.from_llm(
        llm=llm,
        vectorstore=vector_store,
        document_contents=document_content_description,
        metadata_field_info=metadata_field_info,
        verbose=True # 디버깅용 로그
    )

    # RAG 파이프라인 구성
    template = """
    당신은 쇼핑몰 공식 AI 상담원입니다. 
    아래 [검색된 FAQ 정보]를 바탕으로 고객의 질문에 대해 친절하고 정확하게 답변해 주세요.
    답변은 존댓말을 사용하고, 정보가 없다면 솔직하게 모른다고 대답해 주세요.

    [검색된 FAQ 정보]:
    {context}

    [고객 질문]:
    {question}

    [답변]:
    """
    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join([d.page_content for d in docs])

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain

# 3. 앱 레이아웃 구성
st.markdown('<div class="main-header">🛍️ 쇼핑몰 AI 상담 센터</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">무엇이든 물어보세요! 배송, 반품, 회원 혜택 등 24시간 답변해 드립니다.</div>', unsafe_allow_html=True)

# 사이드바
with st.sidebar:
    st.header("💡 질문 예시")
    st.info("""
    - "배송 얼마나 걸려요?"
    - "반품 규정이 어떻게 되나요?"
    - "회원가입 하면 뭐가 좋나요?"
    """)
    st.divider()
    st.caption("Powered by LangChain & OpenAI")

# RAG 체인 초기화
rag_chain = get_rag_chain()

if rag_chain is None:
    st.stop() # 체인 생성 실패 시 중단

# 세션 상태 초기화 (대화 기록 저장)
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "ai", "content": "안녕하세요! 쇼핑몰 AI 상담원입니다. 무엇을 도와드릴까요? 😊"}]

# 4. 채팅 인터페이스 구현
# 이전 대화 내용 표시
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# 사용자 입력 처리
if prompt := st.chat_input("질문을 입력하세요..."):
    # 사용자 메시지 표시 및 저장
    st.session_state.messages.append({"role": "human", "content": prompt})
    with st.chat_message("human"):
        st.write(prompt)

    # AI 답변 생성
    with st.chat_message("ai"):
        # 로딩 스피너 표시
        with st.spinner("AI가 답변을 생성하고 있습니다..."):
            try:
                # RAG 체인 실행
                response = rag_chain.invoke(prompt)
                
                # 답변 출력 및 타이핑 효과 (옵션)
                message_placeholder = st.empty()
                full_response = ""
                for chunk in response.split():
                    full_response += chunk + " "
                    time.sleep(0.05) # 약간의 딜레이
                    message_placeholder.markdown(full_response + "▌")
                message_placeholder.markdown(full_response)
                
                # 대화 기록에 저장
                st.session_state.messages.append({"role": "ai", "content": full_response})
                
            except Exception as e:
                st.error(f"오류가 발생했습니다: {e}")
