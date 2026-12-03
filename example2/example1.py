import os
from pathlib import Path
import sys

import nest_asyncio
nest_asyncio.apply()

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from example1.chroma_store import build_vector_index
from llama_index.core import Settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

aicredits_api_key = os.environ.get("AI_CREDIT_KEY")
if aicredits_api_key:
    from llama_index.llms.openai_like import OpenAILike

    api_base = os.environ.get("AI_CREDIT_URL")
    if not api_base:
        raise ValueError("Set AI_CREDIT_URL when using AI_CREDIT_KEY.")
    llm = OpenAILike(
        model="gpt-4o-mini",
        api_base=api_base,
        api_key=aicredits_api_key,
        context_window=128000,
        is_chat_model=True,
        is_function_calling_model=True,
        temperature=0,
    )
    Settings.embed_model = OpenAIEmbedding(
        model_name="text-embedding-3-small",
        api_base=api_base,
        api_key=aicredits_api_key,
    )
else:
    llm = OpenAI(model="gpt-4o-mini", temperature=0)
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-ada-002")
Settings.llm = llm

from llama_index.core.tools import FunctionTool

def add(x: int, y: int) -> int:
    """Adds two integers together."""
    return x + y

def mystery(x: int, y: int) -> int: 
    """Mystery function that operates on top of two numbers."""
    return (x + y) * (x + y)


add_tool = FunctionTool.from_defaults(fn=add)
mystery_tool = FunctionTool.from_defaults(fn=mystery)

response = llm.predict_and_call(
    [add_tool, mystery_tool], 
    "Tell me the output of the mystery function on 2 and 9", 
    verbose=True
)
print(str(response))

from llama_index.core import SimpleDirectoryReader
# load documents
documents = SimpleDirectoryReader(
    input_files=[str(project_root / "metagpt.pdf")]
).load_data()

from llama_index.core.node_parser import SentenceSplitter
splitter = SentenceSplitter(
    chunk_size=1024,
    id_func=lambda i, document: f"{document.hash}-{i}",
)
nodes = splitter.get_nodes_from_documents(documents)

print(nodes[0].get_content(metadata_mode="all"))

vector_index = build_vector_index(nodes, Settings.embed_model)
query_engine = vector_index.as_query_engine(similarity_top_k=2)

from llama_index.core.vector_stores import MetadataFilters

query_engine = vector_index.as_query_engine(
    similarity_top_k=2,
    filters=MetadataFilters.from_dicts(
        [
            {"key": "page_label", "value": "2"}
        ]
    )
)

response = query_engine.query(
    "What are some high-level results of MetaGPT?", 
)

print(str(response))

for n in response.source_nodes:
    print(n.metadata)


from typing import List
from llama_index.core.base.response.schema import RESPONSE_TYPE
from llama_index.core.vector_stores import FilterCondition


def vector_query(
    query: str, 
    page_numbers: List[str]
) -> RESPONSE_TYPE:
    """Perform a vector search over an index.
    
    query (str): the string query to be embedded.
    page_numbers (List[str]): Filter by set of pages. Leave BLANK if we want to perform a vector search
        over all pages. Otherwise, filter by the set of specified pages.
    
    """

    metadata_dicts = [
        {"key": "page_label", "value": p} for p in page_numbers
    ]
    
    filters = None
    if metadata_dicts:
        filters = MetadataFilters.from_dicts(
            metadata_dicts,
            condition=FilterCondition.OR
        )
    query_engine = vector_index.as_query_engine(similarity_top_k=2, filters=filters)
    response = query_engine.query(query)
    return response
    

vector_query_tool = FunctionTool.from_defaults(
    name="vector_tool",
    fn=vector_query
)

response = llm.predict_and_call(
    [vector_query_tool], 
    "What are the high-level results of MetaGPT as described on page 2?", 
    verbose=True
)

for n in response.source_nodes:
    print(n.metadata)

from llama_index.core import SummaryIndex
from llama_index.core.tools import QueryEngineTool

summary_index = SummaryIndex(nodes)
summary_query_engine = summary_index.as_query_engine(
    response_mode="tree_summarize",
    use_async=True,
)
summary_tool = QueryEngineTool.from_defaults(
    name="summary_tool",
    query_engine=summary_query_engine,
    description=(
        "Useful if you want to get a summary of MetaGPT"
    ),
)

response = llm.predict_and_call(
    [vector_query_tool, summary_tool], 
    "What are the MetaGPT comparisons with ChatDev described on page 8?", 
    verbose=True
)


for n in response.source_nodes:
    print(n.metadata)

response = llm.predict_and_call(
    [vector_query_tool, summary_tool], 
    "What is a summary of the paper?", 
    verbose=True
)