Ewha + MMLU-Pro RAG Solver (Upstage Solar)
This repository contains a Colab notebook that builds a Retrieval-Augmented Generation (RAG) pipeline for:
	1	Korean Ewha University regulations (학칙) QA, and
	2	MMLU-Pro style English multiple-choice questions in:
	◦	Law
	◦	Philosophy
	◦	Psychology
	◦	Business / Economics
	◦	History
The system uses Upstage Solar models for both embeddings and LLM, combines textbook-like FAISS indices with Wikipedia-based retrieval, and runs majority voting over multiple CoT samples to improve accuracy.
Main notebook: final_v2.ipynb Colab-friendly PDF export: final_v3.ipynb - Colab.pdf

1. Features
1.1 Ewha Regulations (학칙) RAG
	•	Loads ewha.pdf using UpstageDocumentParseLoader.
	•	Uses an LLM prompt to reformat the regulations into clean Markdown with:
	◦	Proper chapter and article headings (e.g., 제1장, 제1조 → #, ##).
	◦	Separation of main body and 부칙 (addenda).
	◦	Removal of page numbers and PDF artifacts.
	•	Splits the Markdown into:
	◦	Big chunks (chapter-level) and
	◦	Fine-grained small chunks (article / paragraph level) using MarkdownHeaderTextSplitter + RecursiveCharacterTextSplitter.
	•	Builds two FAISS indices (big/small) with UpstageEmbeddings("solar-embedding-1-large").
	•	Wraps them into an EnsembleRetriever with weights [0.3, 0.7] (small chunks weighted higher).
	•	Defines a RetrievalQA chain (ensemble_qa) with a custom prompt so that Solar-Pro2:
	◦	Cites relevant regulation articles in the answer.
	◦	Outputs a single final choice that can be post-processed.
Ewha questions (in Korean) are solved via:

solve_ewha_single(
    prompt: str,
    qa_chain=ensemble_qa,
    n_vote: int = 5
)
This function calls the QA chain multiple times and uses majority voting over extracted answers.

1.2 MMLU-Pro Style RAG for 5 Categories
For English MMLU-Pro style questions, the pipeline has three main stages:
	1	Category classification + keyword extraction    category, keywords = classify_and_extract_keywords(question_text)
	2	  
	◦	Prompt (category_prompt) asks Solar-Pro2 to:
	▪	Choose one category from: ["law", "psychology", "business", "philosophy", "history"]
	▪	Return exactly 3 JSON keywords useful for retrieval.
	◦	Parsed robustly via JSON (with fallback substring parsing).
	◦	If classification fails, falls back to "history" with default keywords.
	3	Context construction (Textbook FAISS + Wikipedia)    full_context = build_context_for_solver(question_text, category, keywords)
	4	  
	◦	vectorstore[category] is a FAISS index loaded from:    category_index = {
	◦	  "law":        "./mmlu_category/law",
	◦	  "psychology": "./mmlu_category/psychology",
	◦	  "business":   "./mmlu_category/business",
	◦	  "philosophy": "./mmlu_category/philosophy",
	◦	  "history":    "./mmlu_category/history",
	◦	}
	◦	  
	◦	TOP_K_TEXTBOOK = 5 textbook chunks are retrieved via similarity search.
	◦	wikipediaapi is used to fetch short pages for each keyword (up to ~1200 chars per page).
	◦	The final context is a concatenation of:    === TEXTBOOK CONTEXT (category) ===
	◦	[Textbook Doc 1] ...
	◦	...
	◦	=== WIKIPEDIA CONTEXT (keywords: kw1, kw2, kw3) ===
	◦	[Wikipedia: Title] ...
	◦	  
	5	Category-specific CoT solver    resp = llm_solver.invoke(messages)
	6	  
	◦	llm_solver = ChatUpstage(model="solar-pro2", temperature=0.1)
	◦	Uses different long-form CoT prompts depending on category:
	▪	solver_prompt_law
	▪	solver_prompt_philosophy
	▪	solver_prompt_psychology
	▪	solver_prompt_business
	▪	solver_prompt_history
	◦	Each solver prompt enforces:
	▪	Prioritize the question text.
	▪	Extract key clues.
	▪	Use the context as textbook/Wikipedia support.
	▪	Compare options carefully.
	▪	Do a consistency check and output:
	▪	A reasoning trace
	▪	A line containing "Final Answer: X" (or similar).
	◦	The helper solve_mmlu_with_rag_and_wiki(question_text):
	▪	Runs the classification + context building + solver.
	▪	Parses the final answer letter from the model output (searching from the bottom for FINAL ANSWER line; falls back to first capital letter if needed).

1.3 Voting and MMLU-Pro Variants
There are two higher-level solvers for evaluation:
	•	solve_mmlu_pro1_single(prompt, outer_votes=5)
	◦	Uses an Astute-RAG-style approach + external context.
	◦	Runs multiple solver calls and aggregates answers by majority vote.
	•	solve_mmlu_pro2_single(prompt, outer_votes=5)
	◦	Uses the category-aware RAG + Wikipedia pipeline described above.
	◦	Also runs multi-sampling and majority voting.
The notebook then loops over a test set CSV:
	•	TESTSET_PATH = "./dataset/testset.csv"
	•	Expected columns:
	◦	"prompts" – the question text
	◦	"answers" – ground-truth answer (for evaluation, outside this notebook’s main export)
For each row:
	•	If is_korean(question) → treat as Ewha regulations and solve with solve_ewha_single.
	•	Else → treat as MMLU-Pro style and:
	◦	Use solve_mmlu_pro1_single for version 1.
	◦	Use solve_mmlu_pro2_single for version 2.
Finally, it writes two prediction CSVs:
	•	testset_ewha_mmlu1.csv:
	◦	Original columns + pred_lang (ko/en) + rag_cot_answer from Ewha or MMLU-Pro1.
	•	testset_ewha_mmlu2.csv:
	◦	Original columns + pred_lang + rag_cot_answer from Ewha or MMLU-Pro2.

2. File / Directory Structure (expected)

.
├── final_v2.ipynb                  # Main Colab-style notebook with full pipeline
├── final_v3.ipynb - Colab.pdf      # PDF export of the notebook (for reference)
├── requirements.txt                # Python dependencies (can be generated from imports)
├── ewha.pdf                        # Ewha University regulations PDF (input)
├── dataset/
│   └── testset.csv                 # Testset with 'prompts' and 'answers' columns
└── mmlu_category/
    ├── law/                        # FAISS index for law category
    ├── psychology/
    ├── business/
    ├── philosophy/
    └── history/
The FAISS directories are expected to contain the index files built beforehand using Upstage embeddings.

3. Installation
Create a fresh virtual environment (optional but recommended):

python -m venv .venv
source .venv/bin/activate    # on Linux / macOS
# .venv\Scripts\activate     # on Windows
Install dependencies:

pip install -r requirements.txt
If you’re running in Colab, the first cell of the notebook already runs:

pip install --no-cache-dir "transformers>=4.45.0"
!pip3 install -qU python-dotenv langchain langchain-community langchain-core \
    langchain-text-splitters langchain_upstage oracledb faiss-cpu \
    langchain-classic openai pandas camelot-py[cv] PyMuPDF wikipedia_api \
    sentence-transformers rank_bm25
You don’t need to run both requirements.txt and the Colab cell; choose one method depending on your environment.

4. API Keys and Configuration
The notebook uses Upstage APIs via two mechanisms:
	1	Upstage Embeddings    upstage_embeddings = UpstageEmbeddings(
	2	    api_key=UPSTAGE_API_KEY,
	3	    model="solar-embedding-1-large"
	4	)
	5	emb = UpstageEmbeddings(
	6	    api_key=UPSTAGE_API_KEY,
	7	    model="solar-embedding-1-large-passage"
	8	)
	9	  
	10	Solar-Pro2 LLM via OpenAI-compatible client    from openai import OpenAI
	11	
	12	client = OpenAI(
	13	    api_key=UPSTAGE_API_KEY,
	14	    base_url="https://api.upstage.ai/v1"
	15	)
	16	llm_classifier = ChatUpstage(..., api_key=UPSTAGE_API_KEY, model="solar-pro2")
	17	llm_solver     = ChatUpstage(..., api_key=UPSTAGE_API_KEY, model="solar-pro2")
	18	  
Recommended: use environment variables
For safety (especially if you push to GitHub):

export UPSTAGE_API_KEY="your-upstage-api-key"
Then in the notebook (or a small config cell):

import os
UPSTAGE_API_KEY = os.getenv("UPSTAGE_API_KEY")
assert UPSTAGE_API_KEY, "Please set UPSTAGE_API_KEY environment variable."
In your local Colab copy you can hard-code UPSTAGE_API_KEY = "..." for convenience, but don’t commit that notebook to a public repo with the key included.

5. How to Run (Colab / Jupyter)
	1	Open the notebook
	◦	In Colab: upload final_v2.ipynb or click the “Open in Colab” badge (if present).
	◦	Locally: open with Jupyter Lab / VSCode / Jupyter Notebook.
	2	Set your API key
	◦	Either via environment variable (recommended), or edit the cell that defines UPSTAGE_API_KEY.
	3	Place input files
	◦	Put ewha.pdf in the notebook’s working directory.
	◦	Put dataset/testset.csv in ./dataset/.
	◦	Ensure FAISS indices for each category exist under ./mmlu_category/<category>.
	4	Run cells in order The typical flow inside the notebook is:
	1	Install dependencies (for Colab).
	2	Import libraries and set global constants (TESTSET_PATH, EWHA_PDF_PATH, etc.).
	3	Load Ewha PDF → convert to Markdown → split → build two FAISS indices → build EnsembleRetriever → RetrievalQA (ensemble_qa).
	4	Load category-wise FAISS indices for MMLU-Pro (vectorstore).
	5	Define helper functions:
	▪	classify_and_extract_keywords
	▪	fetch_wiki_context
	▪	build_context_for_solver
	▪	solve_mmlu_with_rag_and_wiki
	▪	solve_ewha_single, solve_mmlu_pro1_single, solve_mmlu_pro2_single
	6	Load dataset/testset.csv.
	7	Run the evaluation loop over all questions and export:
	▪	testset_ewha_mmlu1.csv
	▪	testset_ewha_mmlu2.csv.

6. Customization
	•	Change number of voting samples For Ewha:    solve_ewha_single(prompt, qa_chain=ensemble_qa, n_vote=3)
	•	   For MMLU-Pro:    solve_mmlu_pro1_single(prompt, outer_votes=3)
	•	solve_mmlu_pro2_single(prompt, outer_votes=7)
	•	  
	•	Change retrieval depth Modify:    TOP_K_TEXTBOOK = 5
	•	  
	•	Adjust ensemble weights (Ewha) In the EnsembleRetriever:    retriever = EnsembleRetriever(
	•	    retrievers=[big_retriever, small_retriever],
	•	    weights=[0.3, 0.7]
	•	)
	•	   You can change weights to prioritize big- vs small-chunk retrieval differently.
	•	Swap or fine-tune prompts Category-specific solver prompts are defined as large strings:
	◦	SOLVER_PROMPT_LAW_TMPL
	◦	SOLVER_PROMPT_PHILOSOPHY_TMPL
	◦	SOLVER_PROMPT_PSYCHOLOGY_TMPL
	◦	SOLVER_PROMPT_BUSINESS_TMPL
	◦	SOLVER_PROMPT_HISTORY_TMPL
	•	You can:
	◦	Add few-shot examples,
	◦	Tighten instructions,
	◦	Adapt them to a different exam style.

7. Notes & Limitations
	•	The category FAISS indices (./mmlu_category/...) are assumed to exist. If you don’t have them, you must first:
	◦	Collect domain-specific documents (textbook chapters, lecture notes, etc.).
	◦	Build FAISS indices using UpstageEmbeddings("solar-embedding-1-large-passage").
	•	Wikipedia retrieval depends on the stability of wikipediaapi and the availability of pages for the chosen keywords.
	•	The notebook is currently oriented toward offline evaluation on a given CSV test set; for interactive use (e.g., web app), you would wrap the same pipeline in an API or UI layer.

8. Acknowledgements
	•	Upstage Solar (Solar-Pro2, Solar-Embedding-1) for LLM and embedding models.
	•	Wikipedia as a secondary knowledge source.
	•	MMLU-Pro for the general task setup and domain taxonomy inspiration.
	•	Ewha University regulations (학칙) for the Korean legal QA part.
