import os
import sys
from dotenv import load_dotenv

# 환경변수 로드 (.env 파일이 있으면 읽어옴)
load_dotenv()

# OpenRouter API Key 확인
if not os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENROUTER_API_KEY").startswith("sk-여기에"):
    print("❌ 오류: OPENROUTER_API_KEY가 설정되지 않았습니다.")
    print("   1. 프로젝트 폴더에 .env 파일을 생성하세요. (또는 .env.example을 복사하세요)")
    print("   2. OPENROUTER_API_KEY=sk-... 형태로 자신의 OpenRouter API 키를 입력하세요.")
    sys.exit(1)

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def main():
    print("1. [Load] 텍스트 문서 불러오기 중...")
    loader = TextLoader("sample_knowledge.txt")
    docs = loader.load()
    
    print("2. [Split/Chunking] 문서를 청크 단위로 분할 중...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300, 
        chunk_overlap=50
    )
    splits = text_splitter.split_documents(docs)
    print(f"   -> {len(splits)}개의 조각(Chunk)으로 나뉘었습니다.")

    print("3. [Embedding & Store] 임베딩 모델 로딩 및 시스템의 벡터 데이터베이스에 저장 중...")
    # 오픈소스 임베딩 모델 사용 (BGE-m3 혹은 BGE-small 등 성능 좋은 다국어 모델)
    # 처음 실행할 때 모델 가중치를 다운로드하느라 시간이 조금 걸릴 수 있습니다.
    model_name = "BAAI/bge-m3"
    model_kwargs = {'device': 'mps'}  # Mac의 Apple Silicon GPU 사용
    encode_kwargs = {'normalize_embeddings': True}
    hf = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    
    # Chroma 벡터스토어 생성 (인메모리로 동작)
    vectorstore = Chroma.from_documents(documents=splits, embedding=hf)
    
    # Retriever (검색기) 설정
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    print("4. [Generation] LLM 셋팅 및 프롬프트 체인 구성 중...")
    # OpenRouter를 통해 LLM 사용 (OpenAI SDK 호환)
    # 기본 모델: openai/gpt-oss-120b
    llm = ChatOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        model="openai/gpt-oss-120b",
        temperature=0
    )
    
    # RAG용 프롬프트 템플릿
    template = """
    당신은 회사 복지제도 안내를 도와주는 친절한 AI 어시스턴트입니다. 
    아래에 제공되는 문맥(Context) 정보만을 바탕으로 사용자의 질문에 답변하세요.
    문맥에 답을 찾을 수 없는 경우, "제공된 문서에서 답변을 찾을 수 없습니다."라고 정직하게 말하세요.
    
    [문맥 (Context)]
    {context}
    
    [사용자 질문]
    {question}

    답변:
    """
    prompt = PromptTemplate.from_template(template)

    def format_docs(docs):
        # 검색된 문서들의 내용을 줄바꿈으로 이어 붙입니다.
        return "\n\n".join(doc.page_content for doc in docs)

    # RAG 체인 파이프라인 생성 (LangChain의 LCEL 문법)
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("\n✅ RAG 준비 완료! 이제 질문을 입력해보세요. (종료하려면 q 또는 exit 입력)")
    
    while True:
        user_input = input("\n🤔 질문: ")
        if user_input.lower() in ['q', 'quit', 'exit']:
            print("프로그램을 종료합니다.")
            break
            
        print("🤖 답변:", end=" ")
        # 체인 실행을 통해 답변 실시간 출력(스트리밍이 아닌 일반 호출)
        response = rag_chain.invoke(user_input)
        print(response)

if __name__ == "__main__":
    main()
