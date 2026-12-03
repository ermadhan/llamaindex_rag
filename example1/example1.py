import sys

from pathlib import Path
import nest_asyncio
import os
from chroma_store import build_vector_index

nest_asyncio.apply()
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

#https://openreview.net/pdf?id=VtmBAGCN7o%22

from llama_index.core import SimpleDirectoryReader

# load documents
documents = SimpleDirectoryReader(input_files=["MadhanmohanS.pdf"]).load_data()

from llama_index.core.node_parser import SentenceSplitter

splitter = SentenceSplitter(
    chunk_size=1024,
    id_func=lambda i, document: f"{document.hash}-{i}",
)
nodes = splitter.get_nodes_from_documents(documents)

from llama_index.core import Settings
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

aicredits_api_key = os.environ.get("AI_CREDIT_KEY")
if aicredits_api_key:
    from llama_index.llms.openai_like import OpenAILike

    api_base = os.environ.get("AI_CREDIT_URL")
    Settings.llm = OpenAILike(
        model="gpt-4o-mini",
        api_base=api_base,
        api_key=aicredits_api_key,
        context_window=128000,
        is_chat_model=True,
    )
    Settings.embed_model = OpenAIEmbedding(
        model_name="text-embedding-3-small",
        api_base=api_base,
        api_key=aicredits_api_key,
    )
else:
    Settings.llm = OpenAI(model="gpt-4o-mini")
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-ada-002")

from llama_index.core import SummaryIndex

summary_index = SummaryIndex(nodes)
vector_index = build_vector_index(nodes, Settings.embed_model)

summary_query_engine = summary_index.as_query_engine(
    response_mode="tree_summarize",
    use_async=True,
)
vector_query_engine = vector_index.as_query_engine()

from llama_index.core.tools import QueryEngineTool


summary_tool = QueryEngineTool.from_defaults(
    query_engine=summary_query_engine,
    description=(
        "Useful for summarization questions related to MadhanmohanS Resume"
    ),
)

vector_tool = QueryEngineTool.from_defaults(
    query_engine=vector_query_engine,
    description=(
        "Useful for retrieving specific context from the MadhanmohanS Resume."
    ),
)

from llama_index.core.query_engine.router_query_engine import RouterQueryEngine
from llama_index.core.selectors import LLMSingleSelector


query_engine = RouterQueryEngine(
    selector=LLMSingleSelector.from_defaults(),
    query_engine_tools=[
        summary_tool,
        vector_tool,
    ],
    verbose=True
)

response = query_engine.query("What is the summary of the document?")
print(str(response))

print(len(response.source_nodes))

response = query_engine.query(
    "what is the education qualification of MadhanmohanS?"
)
print(str(response))


response = query_engine.query(
    "Which company does MadhanmohanS work at the latest?"
)
print(str(response))

response = query_engine.query("How is the MadhanmohanS profile?")
print(str(response))

