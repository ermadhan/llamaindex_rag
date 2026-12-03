Examples from below course from deeplearning.ai

Building Agentic RAG with Llamaindexx

https://learn.deeplearning.ai/courses/building-agentic-rag-with-llamaindex

## Using AICredits

Install the requirements in your virtual environment, then set the AICredits API
key in the terminal before running `example1.py`:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
$env:AICREDITS_API_KEY = "your-aicredits-api-key"
Set-Location example1
..\venv\Scripts\python.exe example1.py
```

The example uses AICredits for both chat and embeddings when
`AICREDITS_API_KEY` is set; otherwise, it retains the original OpenAI defaults.
Use a key created in the [AICredits dashboard](https://aicredits.in/dashboard/keys),
not an OpenAI key. Do not commit the key to source control.