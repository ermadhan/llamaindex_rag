Examples from below course from deeplearning.ai

Building Agentic RAG with Llamaindexx

https://learn.deeplearning.ai/courses/building-agentic-rag-with-llamaindex

## Python setup

Both examples use ChromaDB. On Windows, use Python 3.12: the current ChromaDB
dependency `onnxruntime` is not available for Python 3.15. From the project
directory, create a separate environment without replacing an existing one:

```powershell
py -3.12 -m venv venv-chroma
.\venv-chroma\Scripts\python.exe -m pip install -r requirements.txt
```

Both examples store embeddings and document text in `example1\chroma_db`.
Unchanged documents reuse saved embeddings; changes to the document or embedding
settings create a new collection. The database is excluded from Git, but keep
it private because it contains document content. Old collections are retained.
Only run one example at a time against the database. If a model is replaced
under the same name, its existing embeddings are not automatically refreshed.

## Using AICredits

Set the AICredits API key and URL in the terminal before running `example1.py`:

```powershell
$env:AI_CREDIT_KEY = "your-aicredits-api-key"
$env:AI_CREDIT_URL = "https://api.aicredits.in/v1"
Set-Location example1
..\venv-chroma\Scripts\python.exe example1.py
```

The example uses AICredits for both chat and embeddings when
`AI_CREDIT_KEY` is set; otherwise, it retains the original OpenAI defaults.
Use a key created in the [AICredits dashboard](https://aicredits.in/dashboard/keys),
not an OpenAI key. Do not commit the key to source control.

To run the MetaGPT tool-calling example with the same configuration, from the
project directory:

```powershell
.\venv-chroma\Scripts\python.exe .\example2\example1.py
```

It reads `example1\metagpt.pdf` and shares the ChromaDB directory described
above. When `AI_CREDIT_KEY` is set, `AI_CREDIT_URL` must also be set.

## Using Ollama

Install [Ollama](https://ollama.com/download) and ensure its local server is
running. From the project directory, pull the chat and embedding models:

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
.\venv-chroma\Scripts\python.exe .\example1\example2.py
```

The example reads `example1\MadhanmohanS.pdf` and sends queries and embeddings
to the local Ollama server at `http://localhost:11434`. Its chat context window
is limited to 4096 tokens to reduce memory use. If the model still runs out of
memory, use a smaller Ollama chat model that supports structured output. The router
uses schema-constrained output to select between summary and detail queries. Summarization
runs synchronously, with a 10-minute timeout per model request for slower CPUs.

Files used in the example
urls = [
    "https://openreview.net/pdf?id=VtmBAGCN7o",
    "https://openreview.net/pdf?id=6PmJoRfdaK",
    "https://openreview.net/pdf?id=LzPWWPAdY4",
    "https://openreview.net/pdf?id=VTF8yNQM66",
    "https://openreview.net/pdf?id=hSyW5go0v8",
    "https://openreview.net/pdf?id=9WD9KwssyT",
    "https://openreview.net/pdf?id=yV6fD7LYkF",
    "https://openreview.net/pdf?id=hnrB5YHoYu",
    "https://openreview.net/pdf?id=WbWtOYIzIK",
    "https://openreview.net/pdf?id=c5pwL0Soay",
    "https://openreview.net/pdf?id=TpD2aG1h0D"
]

papers = [
    "metagpt.pdf",
    "longlora.pdf",
    "loftq.pdf",
    "swebench.pdf",
    "selfrag.pdf",
    "zipformer.pdf",
    "values.pdf",
    "finetune_fair_diffusion.pdf",
    "knowledge_card.pdf",
    "metra.pdf",
    "vr_mcl.pdf"
]