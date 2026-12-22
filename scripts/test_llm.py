import os
from time import perf_counter

from dotenv import load_dotenv
from google import genai


def main():

    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing")

    if not model_name:
        raise ValueError("GEMINI_MODEL is missing")

    client = genai.Client(api_key=api_key)

    try:

        start_time = perf_counter()

        response = client.models.generate_content(
            model=model_name,
            contents=(
                "Explain Retrieval-Augmented "
                "Generation in two sentences."
            )
        )

        elapsed = perf_counter() - start_time

        print("\nModel:", model_name)
        print("\nResponse:")
        print(response.text)

        print(
            "\nGeneration latency:",
            round(elapsed, 2),
            "seconds"
        )

        if response.usage_metadata:
            print(
                "Token usage:",
                response.usage_metadata
            )

    finally:
        client.close()


if __name__ == "__main__":
    main()
