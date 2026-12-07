
import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
RATE_LIMIT_RECOVERIES = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send chat messages to the mock or configured live API and return the response text."""
    global RATE_LIMIT_RECOVERIES

    live_mode = os.getenv("LLM_MODE", "mock").lower() == "live"

    if live_mode:
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise ValueError("LLM_API_KEY environment variable is missing.")

        url = os.getenv(
            "LLM_URL",
            "https://openrouter.ai/api/v1/chat/completions"
        )
        post_request = requests.post
    else:
        api_key = "mock-token"
        url = mock_llm.URL
        post_request = mock_llm.post

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    recovered = False

    for retry_number in range(4):
        response = post_request(url, headers=headers, json=payload)

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if recovered:
                RATE_LIMIT_RECOVERIES += 1

            if choice.get("finish_reason") == "length":
                print("Note: Response was cut short because of the token limit.")

            return choice["message"]["content"]

        if response.status_code == 429:
            if retry_number == 3:
                raise RuntimeError("API rate limit exceeded after 3 retries.")

            recovered = True
            time.sleep(BASE_DELAY * (2 ** retry_number))
            continue

        if response.status_code in [400, 401, 404]:
            raise RuntimeError(
                f"API request failed with status {response.status_code}: "
                f"{response.text}"
            )

        raise RuntimeError(
            f"Unexpected API error {response.status_code}: {response.text}"
        )
