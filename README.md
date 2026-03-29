# 🔍 RAG 실습 프로젝트 (Python + LangChain)

이 프로젝트는 **LangChain**과 **ChromaDB**, **OpenRouter API**를 활용하여 직접 RAG(검색 증강 생성) 원리를 실습하고 체험해볼 수 있는 간단한 파이썬 스크립트입니다. 
지정된 텍스트 문서(`sample_knowledge.txt`)를 벡터화하고 검색하여, LLM이 문서를 기반으로 정확하게 답변을 생성합니다.

---

## 🛠 사전 준비물

1. **Python 3.9 이상** 
2. **OpenRouter API Key** 
   - [OpenRouter](https://openrouter.ai/)에 가입하고 API Key를 발급받아야 합니다.

## 🚀 설치 및 초기 셋팅

### 1. API 키 설정
저장소에 있는 `.env.example` 파일을 복사하여 `.env` 파일을 생성하고, 발급받으신 OpenRouter API Key를 입력하세요.

```bash
cp .env.example .env
```
`.env` 파일 내용:
```env
OPENROUTER_API_KEY=sk-or-v1-자신의_키_입력
```

### 2. 파이썬 가상환경 생성 및 실행 (Mac/Linux 기준)
의존성 충돌을 방지하기 위해 가상환경 안에서 실행하는 것을 권장합니다.
```bash
# 가상환경 venv 생성
python3 -m venv venv

# 가상환경 활성화 (활성화 시 프롬프트 앞에 (venv)가 표시됨)
source venv/bin/activate
```

### 3. 패키지 설치
```bash
pip install -r requirements.txt
```

---

## ▶️ 실행 방법

설정이 끝났다면 파이썬 스크립트를 실행하여 봇과 대화할 수 있습니다.
```bash
python main.py
```

### 📝 데이터 수정하기
`sample_knowledge.txt` 파일 안에는 가상의 복지 제도가 적혀있습니다. 
원하시는 임의의 텍스트, 최신 뉴스, 회사 규정 등을 이 텍스트 파일에 자유롭게 넣으신 후 다시 실행(`python main.py`)하시면 LLM이 해당 문맥을 반영하여 똑똑하게 답변하는 것을 확인하실 수 있습니다.

> 💡 **현재 설정된 모델:** `openai/gpt-oss-120b` (OpenRouter)
> 만약 다른 모델을 테스트해보고 싶으시다면 `main.py` 내부의 `ChatOpenAI` 모델 파라미터를 변경하시면 됩니다.
