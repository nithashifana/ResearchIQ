import os
from time import perf_counter
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from time import sleep
from google.genai import errors


class LLMClient:
    """Generate text and multimodal responses using Gemini."""
    def _generate_with_retry(self, contents, config):

        max_attempts = 3

        retryable_codes = {500, 502, 503, 504}

        for attempt in range(max_attempts):

            try:

                return self.client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config
                )

            except errors.APIError as error:

                if (
                    error.code not in retryable_codes
                    or attempt == max_attempts - 1
                ):
                    raise

                delay = 2 ** attempt

                sleep(delay)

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
        system_instruction: str,
        image_paths: list[str] | None = None
    ) -> dict:

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        start_time = perf_counter()

        # 1. PREPARE INPUT CONTENT

        contents = []

        # Include images for multimodal generation.

        if image_paths:

            for image_path in image_paths:

                path = Path(image_path)

                if not path.is_file():
                    raise FileNotFoundError(
                        f"Image not found: {path}"
                    )

                if path.suffix.lower() != ".png":
                    raise ValueError(
                        "Only PNG images are supported"
                    )

                image_bytes = path.read_bytes()

                if not image_bytes:
                    raise ValueError(
                        f"Image is empty: {path}"
                    )

                image_part = types.Part.from_bytes(
                    data=image_bytes,
                    mime_type="image/png"
                )

                contents.append(image_part)

        # Include the text prompt.

        contents.append(prompt)

        # 2. GENERATE RESPONSE

        response = self._generate_with_retry(
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                max_output_tokens=1024
            )
        )
        latency = perf_counter() - start_time

        # 3. VALIDATE RESPONSE

        answer = response.text

        if not answer or not answer.strip():
            raise RuntimeError("LLM returned no text")

        # 4. EXTRACT TOKEN USAGE

        usage = response.usage_metadata

        # 5. RETURN STRUCTURED RESPONSE

        return {
            "answer": answer.strip(),
            "model": self.model_name,
            "generation_latency": latency,
            "input_tokens": (
                usage.prompt_token_count
                if usage else None
            ),
            "output_tokens": (
                usage.candidates_token_count
                if usage else None
            ),
            "total_tokens": (
                usage.total_token_count
                if usage else None
            )
        }

    def close(self) -> None:

        self.client.close()
