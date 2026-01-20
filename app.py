
import streamlit as st
import os
import time
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from pinecone import Pinecone

# 1. 환경 변수 로드
load_dotenv()

# Streamlit 페이지 설정
st.set_page_config(page_title="FAQ 챗봇", page_icon="🛍️", layout="wide")

st.markdown("""
<style>
    .main-header { font-size: 2.5rem; font-weight: 700; text-align: center; margin-bottom: 1rem; color: #333; }
    .stChatMessage { border-radius: 12px; }
    [data-testid="stChatMessage"][data-author="human"] { background-color: #e3f2fd; }
    [data-testid="stChatMessage"][data-author="ai"] { background-color: #f9f9f9; border: 1px solid #eee; }
</style>
""", unsafe_allow_html=True)

# 2. RAG 체인 생성 (캐싱)
@st.cache_resource
def get_rag_chain():
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    if not pinecone_api_key:
         st.error("PINECONE_API_KEY가 없습니다.")
         return None

    # VectorStore 연결
    index_name = "faq-chatbot-index3" # 기존 인덱스
    
    # [핵심 수정] 노트북과 동일하게 기본 모델(ada-002) 사용!
    embedding_model = OpenAIEmbeddings() 
    
    vector_store = PineconeVectorStore(
        index_name=index_name,
        embedding=embedding_model,
        pinecone_api_key=pinecone_api_key
    )

    # 기본 검색기 (유사도 기반)
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    # LLM 설정
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)

    # 프롬프트
    template = """
    당신은 쇼핑몰 공식 AI 상담원입니다. 
    아래 [검색된 FAQ 정보]를 참고하여 고객의 질문에 친절하고 정확하게 답변해 주세요.
    만약 정보가 없다면, 지어내지 말고 솔직하게 모른다고 대답해 주세요.
    
    [검색된 FAQ 정보]:
    {context}

    [고객 질문]:
    {question}

    [답변]:
    """
    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        # [디버깅] 검색된 내용이 터미널에 출력됩니다.
        print(f"\n📢 [RAG 검색 결과] {len(docs)}개 문서 발견")
        for i, d in enumerate(docs):
             print(f"   {i+1}. {d.page_content.replace(chr(10), ' ')}") 
        print("-" * 50)
        
        return "\n\n".join([d.page_content for d in docs])

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain

# 3. UI 구성
st.markdown('<div class="main-header">🛍️ 쇼핑몰 AI 상담 센터</div>', unsafe_allow_html=True)

# 사이드바
with st.sidebar:
    # 캐시 초기화 버튼 (설정 변경 시 유용)
    if st.button("🔄 설정/캐시 초기화"):
        st.cache_resource.clear()
        st.rerun()
        
    st.header("💡 이용 가이드")
    st.markdown("""
    궁금한 내용을 물어보세요!
    - "배송은 얼마나 걸려요?"
    - "반품하고 싶은데 어떻게 해요?"
    - "회원가입 혜택이 뭔가요?"
    """)
    if st.button("대화 내용 지우기"):
        st.session_state.messages = []
        st.rerun()

rag_chain = get_rag_chain()

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "ai", "content": "안녕하세요! 무엇을 도와드릴까요? 😊"}]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if prompt := st.chat_input("질문을 입력하세요..."):
    st.session_state.messages.append({"role": "human", "content": prompt})
    with st.chat_message("human"):
        st.write(prompt)

    with st.chat_message("ai"):
        with st.spinner("답변을 찾고 있습니다..."):
            try:
                response = rag_chain.invoke(prompt)
                st.write(response)
                st.session_state.messages.append({"role": "ai", "content": response})
            except Exception as e:
                st.error(f"오류 발생: {e}")
