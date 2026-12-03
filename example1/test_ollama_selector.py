import asyncio
from pathlib import Path
import runpy
import sys
import types
import unittest
from unittest.mock import patch

from llama_index.core.selectors import PydanticSingleSelector
from llama_index.core.tools.types import ToolMetadata
from llama_index.llms.ollama import Ollama
from pydantic import ValidationError


stub = types.ModuleType("chroma_store")
stub.build_vector_index = None
with patch.dict(sys.modules, {"chroma_store": stub}):
    example = runpy.run_path(str(Path(__file__).with_name("example2.py")))


class OllamaSelectorTests(unittest.TestCase):
    def setUp(self):
        llm = Ollama(model="qwen2.5:3b", context_window=4096)
        program = example["OllamaSelectionProgram"](llm)
        self.selector = PydanticSingleSelector.from_defaults(program=program)
        self.choices = [
            ToolMetadata(name="summary", description="Summarize the document."),
            ToolMetadata(name="details", description="Find specific details."),
        ]

    def test_routes_using_constrained_schema(self):
        response = {"message": {"role": "assistant", "content": '{"index": 2, "reason": "detail"}'}}
        with patch("ollama.Client.chat", return_value=response) as chat:
            result = self.selector.select(self.choices, "Find a detail")
        self.assertEqual(result.selections[0].index, 1)
        self.assertEqual(chat.call_args.kwargs["format"]["properties"]["index"]["enum"], [1, 2])
        self.assertFalse(chat.call_args.kwargs["tools"])

    def test_rejects_malformed_and_out_of_range_choices(self):
        outputs = (
            '{"choices": [{"index": 1, "reason": "summary"}]}',
            '{"index": 3, "reason": "invalid"}',
        )
        for output in outputs:
            with self.subTest(output=output):
                response = {"message": {"role": "assistant", "content": output}}
                with patch("ollama.Client.chat", return_value=response):
                    with self.assertRaises(ValidationError):
                        self.selector.select(self.choices, "Summarize")

    def test_async_route_uses_same_schema(self):
        response = {"message": {"role": "assistant", "content": '{"index": 1, "reason": "summary"}'}}
        with patch("ollama.AsyncClient.chat", return_value=response) as chat:
            result = asyncio.run(self.selector.aselect(self.choices, "Summarize"))
        self.assertEqual(result.selections[0].index, 0)
        self.assertEqual(chat.call_args.kwargs["format"]["properties"]["index"]["enum"], [1, 2])


if __name__ == "__main__":
    unittest.main()
