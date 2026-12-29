"""
Week 6 Day 1 - Task 1: Creating Embeddings

Run:
    py task1_embeddings.py

Set OPENAI_API_KEY in PowerShell before running to enable API embeddings.
Optional cost setting:
    $env:OPENAI_EMBEDDING_INPUT_PRICE_PER_1M = "0.02"

The price is USD per 1 million input tokens. Check OpenAI's current pricing
before relying on the estimate.
"""
import os
import time

from sentence_transformers import SentenceTransformer

SENTENCES = [
    "I enjoy learning Python programming.",
    "The weather is sunny today.",
    "How can I reset my account password?",
    "Employees can request annual leave.",
    "Machine learning helps computers find patterns.",
    "Please send the project report by Friday.",
    "The train arrives at the central station.",
    "Good communication improves teamwork.",
]

# A repeatable 100-sentence sample for local/API timing and cost comparison.
SENTENCES_100 = [
    f"{SENTENCES[i % len(SENTENCES)]} Example number {i + 1}."
    for i in range(100)
]


def main():
    print("Loading local model: all-MiniLM-L6-v2")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    start = time.perf_counter()
    local_vectors = model.encode(SENTENCES, convert_to_numpy=True)
    local_8_seconds = time.perf_counter() - start

    print(f"\nLocal embedding shape for 8 sentences: {local_vectors.shape}")
    print(f"Local time for 8 sentences: {local_8_seconds:.3f} seconds")
    print("First 5 numbers of the first vector:")
    print(local_vectors[0][:5])
    print(
        "These five values are the first five coordinates of a 384-dimensional "
        "semantic vector. Each coordinate is a learned numeric feature; "
        "individual values do not have a simple human-readable meaning."
    )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\nOPENAI_API_KEY is not set. Skipping OpenAI API calls.")
        print("Set it in PowerShell using: $env:OPENAI_API_KEY = 'your-key'")
    else:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        start = time.perf_counter()
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=SENTENCES,
        )
        api_8_seconds = time.perf_counter() - start
        api_vectors = [item.embedding for item in response.data]
        print(f"\nOpenAI API dimension: {len(api_vectors[0])}")
        print(f"API time for 8 sentences: {api_8_seconds:.3f} seconds")

        # Compare 100 sentences. Token usage comes from the API response,
        # so cost is calculated from actual reported input tokens.
        start = time.perf_counter()
        local_100_vectors = model.encode(SENTENCES_100, convert_to_numpy=True)
        local_100_seconds = time.perf_counter() - start

        start = time.perf_counter()
        response_100 = client.embeddings.create(
            model="text-embedding-3-small",
            input=SENTENCES_100,
        )
        api_100_seconds = time.perf_counter() - start

        input_tokens = response_100.usage.prompt_tokens
        price_per_million = float(
            os.getenv("OPENAI_EMBEDDING_INPUT_PRICE_PER_1M", "0.02")
        )
        estimated_api_cost = input_tokens / 1_000_000 * price_per_million

        print("\n--- Comparison for 100 sentences ---")
        print(f"Local vectors shape: {local_100_vectors.shape}")
        print(f"Local embedding time: {local_100_seconds:.3f} seconds")
        print(f"API embedding time: {api_100_seconds:.3f} seconds")
        print(f"API input tokens reported: {input_tokens}")
        print(
            "Estimated API cost: "
            f"${estimated_api_cost:.8f} USD "
            f"(using ${price_per_million:.4f} per 1M input tokens)"
        )
        print("Local model API usage cost: $0.00 (excluding hardware/electricity).")

    print("\n--- How to choose: local vs API (4 lines) ---")
    print("1. Choose a local model when privacy, offline use, or data control matters.")
    print("2. Choose an API when you want managed infrastructure and simple scaling.")
    print("3. Compare quality, dimensions, latency, and total operating cost.")
    print("4. Check data policies and current pricing before choosing a provider.")


if __name__ == "__main__":
    main()
