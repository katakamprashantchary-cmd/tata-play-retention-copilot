import mock_llm
from llm_client import call_llm


# Reset mock call counter
mock_llm.reset()


# Test 1: Missing Authorization header
print("\nTEST 1: Missing Authorization")

response = mock_llm.post(
    mock_llm.URL,
    headers={"Content-Type": "application/json"},
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}]
    }
)

print("Status code:", response.status_code)
print("Expected: 401")


# Test 2: Wrong URL
print("\nTEST 2: Wrong URL")

response = mock_llm.post(
    "https://wrong-url.com",
    headers={"Authorization": "Bearer test-key"},
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}]
    }
)

print("Status code:", response.status_code)
print("Expected: 404")


# Test 3: Maximum token limit
print("\nTEST 3: Maximum Token Limit")

response = mock_llm.post(
    mock_llm.URL,
    headers={"Authorization": "Bearer test-key"},
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [
            {"role": "user", "content": "Explain machine learning in detail"}
        ],
        "max_tokens": 3
    }
)

result = response.json()

print("Response:", result["choices"][0]["message"]["content"])
print("Finish reason:", result["choices"][0]["finish_reason"])
print("Expected finish reason: length")


# Test 4: Conversation Memory
print("\nTEST 4: Conversation Memory")

messages = [
    {"role": "user", "content": "My name is Asha."},
    {"role": "user", "content": "What is my name?"}
]

answer = call_llm(messages)

print("Assistant:", answer)
print("Expected: Your name is Asha.")

print("\nAll four demonstrations completed.")

# Test 5: Rate Limit Retry

print("\nTEST 5: Rate Limit Retry")

mock_llm.reset()

successful_calls = 0

for i in range(30):
    answer = call_llm([
        {"role": "user", "content": "Hello"}
    ])
    successful_calls += 1

print("Successful requests:", successful_calls)
print("Total API calls including retries:", mock_llm._state["calls"])
print("Expected successful requests: 30")
print("Expected total API calls: 33")
