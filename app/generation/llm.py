import os
from time import perf_counter

from dotenv import load_dotenv
from google import genai
from google.genai import types


class LLMClient:
    """Generate responses using the Gemini API."""

    def __init__(self):

        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")
        self.model_name = os.getenv("GEMINI_MODEL")

        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing")

        if not self.model_name:
            raise ValueError("GEMINI_MODEL is missing")

        self.client = genai.Client(api_key=api_key)

    def generate(
        self,
        prompt: str,
        system_instruction: str
    ) -> dict:

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        start_time = perf_counter()

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                max_output_tokens=1024
            )
        )

        latency = perf_counter() - start_time

        answer = response.text

        if not answer:
            raise RuntimeError("LLM returned no text")

        usage = response.usage_metadata

        return {
            "answer": answer.strip(),
            "model": self.model_name,
            "generation_latency": latency,
            "input_tokens": (
                usage.prompt_token_count if usage else None
            ),
            "output_tokens": (
                usage.candidates_token_count
                if usage else None
            ),
            "total_tokens": (
                usage.total_token_count if usage else None
            )
        }

    def close(self) -> None:

        self.client.close()
