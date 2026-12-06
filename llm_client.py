import os
import time
import requests
import mock_llm

# API configuration
API_KEY = os.getenv("LLM_API_KEY")
API_URL = os.getenv("LLM_API_URL")
MODEL_NAME = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")

LLM_MODE = os.getenv("LLM_MODE", "mock")

MAX_RETRIES = 3
BASE_DELAY = 0.05
TIMEOUT = 30

# Track rate-limit responses
RATE_LIMIT_COUNT = 0


def reset_rate_limit_count():
    """Reset the rate-limit counter."""
    global RATE_LIMIT_COUNT
    RATE_LIMIT_COUNT = 0


def get_rate_limit_count():
    """Return the number of rate-limit responses."""
    return RATE_LIMIT_COUNT


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send messages to the mock or live LLM API with retry handling."""

    global RATE_LIMIT_COUNT

    # Prepare headers
    headers = {
        "Authorization": f"Bearer {API_KEY or 'mock-mode'}",
        "Content-Type": "application/json"
    }

    # Prepare request payload
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    # Select mock or live API
    if LLM_MODE == "mock":
        post_request = mock_llm.post
        request_url = mock_llm.URL

    elif LLM_MODE == "live":
        if not API_KEY or not API_URL:
            raise ValueError("API configuration is missing")

        post_request = requests.post
        request_url = API_URL

    else:
        raise ValueError("LLM_MODE must be either mock or live")

    # Send request with retry handling
    for attempt in range(MAX_RETRIES + 1):

        try:
            response = post_request(
                request_url,
                headers=headers,
                json=payload,
                timeout=TIMEOUT
            )

        except requests.RequestException as error:
            raise RuntimeError(
                f"LLM request failed: {error}"
            ) from error

        # Successful response
        if response.status_code == 200:
            result = response.json()
            return result["choices"][0]["message"]["content"]

        # Retry only when rate limited
        if response.status_code == 429:

            RATE_LIMIT_COUNT += 1

            if attempt < MAX_RETRIES:
                wait_time = BASE_DELAY * (2 ** attempt)
                time.sleep(wait_time)
                continue

            raise RuntimeError(
                "LLM request failed after 3 retries due to rate limiting"
            )

        # Do not retry other errors
        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"LLM request failed with status {response.status_code}: "
                f"{response.text}"
            )

        raise RuntimeError(
            f"Unexpected LLM response: {response.status_code}: "
            f"{response.text}"
        )
