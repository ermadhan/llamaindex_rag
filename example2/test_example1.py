import contextlib
import io
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

from llama_index.core import Document, Settings, SimpleDirectoryReader
from llama_index.core.base.response.schema import Response
from llama_index.core.chat_engine.types import AgentChatResponse
from llama_index.llms.openai import OpenAI
from llama_index.llms.openai_like import OpenAILike


project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
import example1.chroma_store as chroma_store


class FakeQueryEngine:
    def query(self, _query):
        return Response("test response", source_nodes=[])


class FakeIndex:
    def __init__(self):
        self.calls = []

    def as_query_engine(self, **kwargs):
        self.calls.append(kwargs)
        return FakeQueryEngine()


class MetaGPTExampleTests(unittest.TestCase):
    def run_example(self, env):
        index = FakeIndex()
        document = Document(text="Test MetaGPT results.", metadata={"page_label": "2"})
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(SimpleDirectoryReader, "load_data", return_value=[document]),
            patch.object(chroma_store, "build_vector_index", return_value=index) as build,
            patch.object(OpenAI, "predict_and_call", return_value=AgentChatResponse(response="test")),
            patch.object(OpenAILike, "predict_and_call", return_value=AgentChatResponse(response="test")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = runpy.run_path(str(Path(__file__).with_name("example1.py")))
            self.assertIs(build.call_args.args[1], Settings.embed_model)
            self.assertIs(result["llm"], Settings.llm)
            return result, index, Settings.llm, Settings.embed_model

    def test_aicredits_configures_both_models_and_page_filters(self):
        env = {"AI_CREDIT_KEY": "test-key", "AI_CREDIT_URL": "http://localhost:9999/v1"}
        result, index, llm, embed_model = self.run_example(env)
        self.assertIsInstance(llm, OpenAILike)
        self.assertTrue(llm.metadata.is_function_calling_model)
        self.assertEqual(llm.api_base, env["AI_CREDIT_URL"])
        self.assertEqual(embed_model.api_base, env["AI_CREDIT_URL"])

        self.assertIsInstance(result["vector_query"]("all pages", []), Response)
        self.assertIsNone(index.calls[-1]["filters"])
        result["vector_query"]("selected pages", ["2", "8"])
        self.assertEqual(
            [item.value for item in index.calls[-1]["filters"].filters], ["2", "8"]
        )

    def test_openai_remains_the_default(self):
        _, _, llm, embed_model = self.run_example({"OPENAI_API_KEY": "test-key"})
        self.assertIs(type(llm), OpenAI)
        self.assertEqual(embed_model.model_name, "text-embedding-ada-002")

    def test_aicredits_requires_url(self):
        with self.assertRaisesRegex(ValueError, "AI_CREDIT_URL"):
            self.run_example({"AI_CREDIT_KEY": "test-key"})


if __name__ == "__main__":
    unittest.main()
