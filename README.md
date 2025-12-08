# Ewha + MMLU-Pro RAG Solver (Upstage Solar)

Ewha University Regulations(학칙) QA와  
MMLU-Pro 고난도 객관식 문제 풀이를 위해 설계된  
**Upstage Solar 기반 Retrieval-Augmented Generation (RAG) 시스템**입니다.

---

## 1. Overview

이 프로젝트는 다음 두 가지 주요 목적을 위해 개발되었습니다.

### 1) Ewha Regulations (학칙) RAG
- `ewha.pdf`를 파싱하여 Markdown 형태의 구조화된 문서로 변환
- 조항 단위로 분리 후 Upstage Embeddings → FAISS 인덱스 구축
- 사용자 질문에 대해 **근거 조항과 함께 답변 생성**

### 2) MMLU-Pro Multi-discipline RAG Solver
- 법학, 철학, 심리학, 경영·경제, 역사 등 5개 분야 처리
- Textbook + Wikipedia 기반 RAG
- Astute-RAG 스타일의 **3-Stage Reasoning Pipeline**
- Multi-sample CoT + Majority Voting으로 정답 안정화

---

## 2. Features

### 2.1 Ewha Regulations QA
- UpstageDocumentParseLoader로 PDF 파싱
- Solar LLM이 Markdown 구조 정리:
  - 제1장 → `# Chapter`
  - 제1조 → `## Article`
- 장/절/조 단위 재구성
- 학칙 근거 기반 질의응답 수행

---

### 2.2 MMLU-Pro Solver Pipeline

#### (1) Knowledge Retrieval
- Source:
  - Stanford Encyclopedia of Philosophy
  - OpenStax Psychology / Business
  - History summaries
  - Wikipedia (wikipediaapi)
- Workflow:
  1. Document load
  2. Chunking
  3. Upstage Embeddings
  4. FAISS index build

---

#### (2) Astute-RAG 3-Stage Reasoning

**Stage 1 – Internal Context Creation**
- Question에서 3–5개의 Key Clues 추출
- Retrieval 결과 중 관련성이 높은 문장만 선택해 Internal Context 구성

**Stage 2 – Source-aware Consolidation**
- Solar LLM이 retrieved evidence를 논리적으로 통합
- 출처 인식 기반으로 상충되는 증거 조정

**Stage 3 – Final Answering**
- 보기별 지원/모순 여부 판단
- Evidence-based scoring
- 최종 정답 선택

---

#### (3) Multi-sample CoT + Majority Voting
- 3~5개의 CoT reasoning 샘플 생성
- 각 샘플의 최종 선택지를 취합
- 빈도 기반 Majority Voting으로 최종 정답 결정

---

## 3. Project Structure

```
project/
│── data/
│   ├── ewha.pdf
│   ├── textbooks/
│   ├── wikipedia_cache/
│
│── index/
│   ├── ewha_faiss/
│   ├── mmlu_law_faiss/
│   ├── mmlu_philosophy_faiss/
│   ├── ...
│
│── src/
│   ├── ewha_preprocess.py
│   ├── rag_retriever.py
│   ├── wiki_fetcher.py
│   ├── mmlu_solver.py
│   ├── astute_style_prompt.py
│   ├── voting.py
│
│── notebooks/
│   ├── final_v2.ipynb
│   ├── final_v3_colab.pdf
│
└── README.md
```

---

## 4. Installation

```bash
pip install --no-cache-dir "transformers>=4.45.0"
pip install -qU python-dotenv langchain langchain-community langchain-core \
    langchain-text-splitters langchain_upstage oracledb faiss-cpu \
    langchain-classic openai pandas camelot-py[cv] PyMuPDF wikipedia_api \
    sentence-transformers rank_bm25
```

Environment variables:

```
UPSTAGE_API_KEY=your_key_here
OPENAI_API_KEY=your_key_here   # optional
```

---

## 5. Usage

### 5.1 Ewha QA Example

```python
from src.ewha_preprocess import load_ewha_index
from src.rag_retriever import ask_ewha

db = load_ewha_index()
answer = ask_ewha("졸업학점 요건이 어떻게 되나요?", db)
print(answer)
```

---

### 5.2 MMLU-Pro Solver Example

```python
from src.mmlu_solver import solve_mmlu_question

q = {
    "question": "...",
    "options": ["A ...", "B ...", "C ...", "D ..."],
    "category": "law"
}

result = solve_mmlu_question(q, k=3)
print(result["final_answer"])
print(result["cot_samples"])
```

---

## 6. Why Astute-RAG Instead of Category Prompts?

기존 방식:  
- 카테고리별 프롬프트만 사용하여 Solar LLM에 바로 질의

문제점:  
- 카테고리 간 편차 큼  
- 단일 호출 불안정  
- 증거 기반 reasoning 부족

Astute-RAG 방식의 장점:
- 모든 도메인을 **통합된 reasoning pipeline**으로 처리
- Multi-sample CoT로 안정성 확보
- Evidence filtering → 논리적 근거 강화
- Option-wise scoring으로 답변 일관성 증가

---

## 7. Example Accuracy Table

### Ewha 학칙 
 Method                  | Accuracy on testset.csv (%) | Accuracy on Random 20  Generated   Samples (%) |
|-------------------------|------------------------------|----------------------------------------------| 
| Majority Voting         | 88                           |                                            |
| Max Accurac             | 96                           |                                            |

### MMLU-Pro
| Method                  | Accuracy on testset.csv (%) | Accuracy on Random 100 MMLU-Pro Samples (%) |
|-------------------------|------------------------------|----------------------------------------------| 
| Category-specific Prompt | 80                           | 67                                           |
| Astute RAG Style        | 80                           | 67                                           |


---

## 8. Future Work

- Rerankers (ColBERT-lite, Jina)
- Multi-vector Wikipedia retrieval
- Category-aware tie-break rules
- Self-RAG style verifiable CoT

---

## 9. Citation

```
@misc{ewha_mmlu_rag_2025,
  title={Ewha + MMLU-Pro RAG Solver using Upstage Solar},
  author={Kim, Jihwan},
  year={2025}
}
```

---

## 10. Contact

For questions or collaboration:  
**Jihwan Kim**
