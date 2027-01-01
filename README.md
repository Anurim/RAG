# Document RAG

Ask questions about your own documents and get answers with sources.

It reads PDF, Word, PowerPoint, Excel, CSV, Markdown, text and image files, including tables. It works with four vector databases, and each user sees answers only from files they are allowed to read.

## Features

- **Many file types:** text, tables, scanned PDF pages and images
- **Hybrid search:** meaning (vectors) and exact words (keywords), merged with reciprocal rank fusion
- **Table questions:** row lookups by search, totals and averages by SQL
- **Four databases:** Qdrant, Pinecone, pgvector and Milvus, chosen with one option
- **Access control:** file permissions are applied inside the search, before the LLM sees anything
- **Evaluation:** built-in quality gate, plus Ragas, DeepEval, Langfuse and Phoenix
- **Web API:** API keys, rate limits, logging, feedback and background indexing
- **GraphRAG:** optional scripts for questions that depend on links between documents

## How it works

```mermaid
flowchart LR
    subgraph Indexing
        A[Files] --> B[Read text and tables] --> C[Chunk] --> D[Embed] --> E[(Vector database)]
    end
    subgraph Question
        Q[User and question] --> P[Find files the user may read] --> S[Hybrid search]
        E --> S
        S --> T{Needs a calculation?}
        T -- Yes --> L[SQL on the table]
        T -- No --> G[Gemini answers from the text]
        L --> R[Answer with sources]
        G --> R
    end
```

## Requirements

- Python 3.10 or later
- A free Gemini API key from [Google AI Studio](https://aistudio.google.com)
- A Pinecone API key, only if you use Pinecone

## Install

```powershell
python -m pip install -r requirements.txt
```

Set your key in the same window. On Mac or Linux, use `export GEMINI_API_KEY="your-key"`.

```powershell
$env:GEMINI_API_KEY="your-key"
```

Extra packages for the other databases:

| Database | Install |
|---|---|
| Pinecone | `pip install -U pinecone`, and set `PINECONE_API_KEY` |
| pgvector | `pip install -U "psycopg[binary]" pgvector pixeltable-pgserver` |
| Milvus | `pip install -U pymilvus milvus-lite` |

On Windows with Python 3.15, install Milvus this way, because `faiss-cpu` is not available there yet:

```powershell
python -m pip install -U pymilvus pyarrow
python -m pip install -U --no-deps milvus-lite
```

## Quick start

```powershell
python rag_service.py init       # creates rag_demo and two users. Save the API keys
python rag_service.py index      # reads and indexes the documents
python rag_service.py ask asha "How much paid leave does a manager get?"
```

### The permissions demo

`asha` is an employee. `ravi` is in HR. Only HR may read the `hr` folder.

```powershell
python rag_service.py ask asha "What is the salary band for a manager?"
python rag_service.py ask ravi "What is the salary band for a manager?"
```

Asha should be told that the answer was not found. Ravi should get 18 to 28 lakh.

## The demo folder

```
rag_demo/
  leave.md            leave and notice period by role
  travel.md           travel rules
  hr/salary.md        salary bands, HR only
  permissions.json    who may read which files
  golden.json         test questions with the right answers
```

### permissions.json

The first rule that matches a file wins. A file with no matching rule is hidden from everyone. Changes work at once, without indexing again.

```json
{
  "hr/*": ["hr"],
  "*": ["everyone"]
}
```

### golden.json

Use `"source": null` for a question that the user should **not** get an answer to.

```json
[
  {
    "user": "asha",
    "question": "How much paid leave does a manager get?",
    "source": "leave.md",
    "answer": "22 days"
  }
]
```

## Use your own documents

Put your files in a folder, then add `--docs`:

```powershell
python rag_service.py --docs my_docs index
python rag_service.py --docs my_docs ask asha "Your question"
```

Add a `permissions.json` to that folder. Without one, every user can read every file.

Files that have not changed are skipped the next time you index. Use `index --rebuild` to index everything again.

To choose another database, add `--db pinecone`, `--db pgvector` or `--db milvus`. Index once for each database.

## Web API

```powershell
python rag_service.py serve
```

Open <http://127.0.0.1:8000/docs>, click **Authorize** and paste an API key.

| Endpoint | Who | What it does |
|---|---|---|
| `GET /health` | Anyone | Checks that the service is running |
| `POST /ask` | Users | Answers a question |
| `POST /feedback` | Users | Marks one of your own answers as good or bad |
| `POST /index` | Admins | Starts indexing in the background |
| `GET /index` | Admins | Shows the indexing progress |
| `GET /report` | Admins | Shows usage, speed, cost and problems |

Example question:

```json
{"question": "How much paid leave does a manager get?", "check": false}
```

Set `check` to `true` to verify the answer against the documents before it is shown. This adds one LLM call.

Add a user, or replace a lost key:

```powershell
python rag_service.py add-user ravi hr,admin
```

## Evaluation

Stop `serve` before you run these, because local Qdrant allows only one program at a time.

Quick check with a pass or fail result:

```powershell
python rag_service.py eval
```

With Ragas and DeepEval:

```powershell
python -m pip install -U ragas deepeval langfuse arize-phoenix-client
python eval_tools.py collect
python eval_tools.py ragas
python eval_tools.py deepeval
python eval_tools.py report
```

`python eval_tools.py langfuse` and `python eval_tools.py phoenix` send the results to a dashboard.

### Results

Fill this in from your own run of `python eval_tools.py report`.

| Metric | Ragas | DeepEval | Target |
|---|---|---|---|
| Faithfulness | | | 0.80 |
| Answer relevancy | | | 0.70 |
| Context precision | | | 0.60 |
| Context recall | | | 0.80 |

## Tests

These need no API key:

```powershell
python -m pytest test_rag.py
```

## GraphRAG (optional)

```powershell
python graph_rag.py --offline       # needs no API key. Open graph.html to see the graph
```

`neo4j_rag.py` does the same with a Neo4j database. Its setup steps are at the top of the file.

## Files

| File | Purpose |
|---|---|
| `rag_service.py` | Users, permissions, logging, evaluation and the API |
| `document_rag.py` | Chunking, indexing and answering |
| `document_readers.py` | Reads each file type |
| `document_stores.py` | The four databases |
| `embeddings.py` | Gemini embeddings and keyword vectors |
| `llm.py` | Gemini calls, with waiting and retries |
| `chunking.py` | Text chunking methods |
| `pgvector_rag.py` | Starts PostgreSQL. Needed only for pgvector |
| `eval_tools.py` | Ragas, DeepEval, Langfuse and Phoenix |
| `graph_rag.py`, `neo4j_rag.py` | GraphRAG |
| `test_rag.py` | Tests that need no API key |

These are created when you run the project. Do not commit them to Git:

```
users.json
*.db
qdrant_docs_data/
pg_data/
eval_samples.json
eval_scores.json
graph_cache.json
```

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | | Required |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | The model to try first |
| `GEMINI_RPM` | `9` | Gemini requests allowed per minute |
| `RAG_MASK_PII` | off | Set to `1` to hide emails and phone numbers |
| `PRICE_IN`, `PRICE_OUT` | `0.30`, `2.50` | US dollars per million tokens, for cost estimates |
| `DATABASE_URL` | | Your own PostgreSQL, for pgvector |

Run `index --rebuild` after you change `RAG_MASK_PII`.

## Common problems

| Message | Fix |
|---|---|
| `already accessed by another instance` or `AlreadyLocked` | Stop `serve` or the notebook that is using Qdrant |
| `Missing or wrong API key` | Click **Authorize** and paste the key, or make a new one with `add-user` |
| `{"detail":"Not Found"}` | Open `/docs`, not the address on its own |
| `limit reached (429)` | Gemini's free limit. The program waits and tries again |
| `cannot import name ...` | Your files are from different versions. Copy all of them again |
| `no text or tables found` | Check that the file opens, and that Gemini is available for scanned pages |

## Limits

- This is a demo. It runs on one computer and has no company login, backups or encryption of stored data.
- Free Gemini can use what you send to improve Google's products. Do not use confidential documents with it.
- Pictures inside Word files, and pictures on PDF pages that also contain text, are not read.
- Masking finds only emails and phone numbers.
- Permissions work per file, not per paragraph.
