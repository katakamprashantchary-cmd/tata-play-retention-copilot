from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import Literal
from pydantic import BaseModel, Field
from pydantic import ValidationError
from pathlib import Path
import re
from features import build_features
import chromadb
import joblib
import sqlite3
from chromadb.utils import embedding_functions
from llm_client import (
    call_llm,
    reset_rate_limit_count,
    get_rate_limit_count
)
import json
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException
import pandas as pd
import mock_llm
import os
class TicketRecord(BaseModel):
    """Store the extracted details from a customer support ticket."""

    subscriber_id: str | None = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str
retention_parser = PydanticOutputParser(
    pydantic_object=RetentionBrief
)
# Test 1: Valid input
print("\nTEST 1: Valid input")

valid_ticket = TicketRecord(
    subscriber_id="TP00123",
    category="billing",
    urgency="3",
    wants_refund=True
)

print(valid_ticket.model_dump())


# Test 2: Invalid urgency
print("\nTEST 2: Invalid urgency")

try:
    TicketRecord(
        subscriber_id="TP00124",
        category="billing",
        urgency=9,
        wants_refund=False
    )
except ValidationError as error:
    for item in error.errors():
        print("Field:", item["loc"])
        print("Error type:", item["type"])


# Test 3: Invalid category
print("\nTEST 3: Invalid category")

try:
    TicketRecord(
        subscriber_id="TP00125",
        category="rewards",
        urgency=3,
        wants_refund=False
    )
except ValidationError as error:
    for item in error.errors():
        print("Field:", item["loc"])
        print("Error type:", item["type"])
def run_llm(prompt_value):
    """Convert LangChain messages and send them to the LLM client."""

    messages = []

    for message in prompt_value.to_messages():
        role = message.type

        if role == "human":
            role = "user"
        elif role == "ai":
            role = "assistant"

        messages.append({
            "role": role,
            "content": message.content
        })

    return call_llm(messages)
# Create Pydantic output parser
ticket_parser = PydanticOutputParser(
    pydantic_object=TicketRecord
)


# Create the ticket extraction prompt
extraction_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "TICKET EXTRACTOR\n"
        "Extract the required information from the customer support ticket.\n"
        "Return the result in the required JSON format.\n"
        "{format_instructions}"
    ),
    ("human", "{ticket}")
])


# Add format instructions to the prompt
extraction_prompt = extraction_prompt.partial(
    format_instructions=ticket_parser.get_format_instructions()
)


# Create the extraction chain
extraction_chain = (
    extraction_prompt
    | run_llm
    | ticket_parser
)
def extract_ticket_with_retry(ticket):
    """Extract ticket details and retry when Pydantic validation fails."""

    prompt_value = extraction_prompt.invoke({"ticket": ticket})
    messages = []

    for message in prompt_value.to_messages():
        role = message.type

        if role == "human":
            role = "user"
        elif role == "ai":
            role = "assistant"

        messages.append({
            "role": role,
            "content": message.content
        })

    for attempt in range(3):
        try:
            if attempt == 0:
                result = extraction_chain.invoke({"ticket": ticket})
            else:
                response = call_llm(messages)
                result = ticket_parser.parse(response)

            return result, "valid", attempt + 1

        except OutputParserException as error:
            bad_response = error.llm_output or ""

            messages.append({
                "role": "assistant",
                "content": bad_response
            })

            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR: "
                    + str(error)
                    + "\nPlease correct the JSON response."
                )
            })

        except Exception as error:
            print("Unexpected error:", error)
            break

    return None, "manual_review", 3
# Load few-shot examples
examples_df = pd.read_csv("data/raw/few_shot_examples.csv")

few_shot_examples = ""

for _, row in examples_df.iterrows():
    few_shot_examples += (
        f"Ticket: {row['text']}\n"
        f"Label: {row['label']}\n\n"
    )


# Create prompts
weak_system_prompt = """
TICKET CLASSIFIER. Classify the ticket.
"""

strong_system_prompt = """
TICKET CLASSIFIER

You are a customer support ticket classification assistant.
Your task is to classify the given customer ticket into exactly one category.

Allowed labels:
- billing
- signal
- plan_change
- cancellation

Respond with only the label.
Do not create or use any new labels.
"""

few_shot_system_prompt = strong_system_prompt + """

Here are some examples of correctly classified tickets:

""" + few_shot_examples


# Create prompt templates
weak_prompt = ChatPromptTemplate.from_messages([
    ("system", weak_system_prompt),
    ("human", "{ticket}")
])

zero_shot_prompt = ChatPromptTemplate.from_messages([
    ("system", strong_system_prompt),
    ("human", "{ticket}")
])

few_shot_prompt = ChatPromptTemplate.from_messages([
    ("system", few_shot_system_prompt),
    ("human", "{ticket}")
])


# Create chains
weak_chain = weak_prompt | run_llm | StrOutputParser()
zero_shot_chain = zero_shot_prompt | run_llm | StrOutputParser()
few_shot_chain = few_shot_prompt | run_llm | StrOutputParser()


# Load and clean tickets
tickets_df = pd.read_csv("data/raw/tickets.csv")

tickets_df["text"] = tickets_df["text"].fillna("").astype(str)

tickets_df = tickets_df[
    (tickets_df["text"].str.strip() != "")
    & (tickets_df["text"].str.strip() != "...")
].copy()

tickets_df.reset_index(drop=True, inplace=True)

print("Total valid tickets:", len(tickets_df))


# Run weak prompt
weak_results = []

mock_llm.reset()
reset_rate_limit_count()

for ticket in tickets_df["text"]:
    result = weak_chain.invoke({"ticket": ticket})
    weak_results.append(result)

weak_rate_limits = get_rate_limit_count()

print("Weak prompt classification completed.")


# Run zero-shot prompt
zero_shot_results = []

mock_llm.reset()
reset_rate_limit_count()

for ticket in tickets_df["text"]:
    result = zero_shot_chain.invoke({"ticket": ticket})
    zero_shot_results.append(result)

zero_shot_rate_limits = get_rate_limit_count()

print("Zero-shot classification completed.")


# Run few-shot prompt
few_shot_results = []

mock_llm.reset()
reset_rate_limit_count()

for ticket in tickets_df["text"]:
    result = few_shot_chain.invoke({"ticket": ticket})
    few_shot_results.append(result)

few_shot_rate_limits = get_rate_limit_count()

print("Few-shot classification completed.")


# Display rate-limit results
print("\nRATE LIMIT RESULTS")
print("Weak prompt rate limits:", weak_rate_limits)
print("Zero-shot rate limits:", zero_shot_rate_limits)
print("Few-shot rate limits:", few_shot_rate_limits)

# Calculate classification metrics
valid_labels = [
    "billing",
    "signal",
    "plan_change",
    "cancellation"
]


def evaluate_results(results, true_labels):
    """Calculate valid predictions and accuracy."""

    predictions = [
        str(result).strip().lower()
        for result in results
    ]

    valid_count = sum(
        prediction in valid_labels
        for prediction in predictions
    )

    correct_count = sum(
        prediction == str(actual).strip().lower()
        for prediction, actual in zip(predictions, true_labels)
    )

    accuracy = (
        correct_count / len(true_labels) * 100
        if true_labels else 0
    )

    return valid_count, correct_count, accuracy


true_labels = tickets_df["true_category"].tolist()

weak_metrics = evaluate_results(weak_results, true_labels)
zero_shot_metrics = evaluate_results(zero_shot_results, true_labels)
few_shot_metrics = evaluate_results(few_shot_results, true_labels)


# Display results
print("\nCLASSIFICATION RESULTS")

print("\nWeak Prompt:")
print("Valid labels:", weak_metrics[0], "/", len(tickets_df))
print("Correct predictions:", weak_metrics[1])
print("Accuracy:", round(weak_metrics[2], 2), "%")

print("\nZero-Shot Prompt:")
print("Valid labels:", zero_shot_metrics[0], "/", len(tickets_df))
print("Correct predictions:", zero_shot_metrics[1])
print("Accuracy:", round(zero_shot_metrics[2], 2), "%")

print("\nFew-Shot Prompt:")
print("Valid labels:", few_shot_metrics[0], "/", len(tickets_df))
print("Correct predictions:", few_shot_metrics[1])
print("Accuracy:", round(few_shot_metrics[2], 2), "%")


# Save classification results
classification_df = pd.DataFrame({
    "ticket_id": tickets_df["ticket_id"].values,
    "true_category": tickets_df["true_category"].values,
    "zero_shot": zero_shot_results,
    "few_shot": few_shot_results
})

os.makedirs("outputs", exist_ok=True)

classification_df.to_csv(
    "outputs/ticket_classification.csv",
    index=False
)

print("\nClassification results saved successfully.")
print(classification_df.head())


# Find incorrectly classified tickets
wrong_tickets = classification_df[
    classification_df["true_category"].str.strip().str.lower()
    != classification_df["few_shot"].astype(str).str.strip().str.lower()
]

print("\nIncorrectly classified few-shot tickets:")
print(wrong_tickets.to_string(index=False))

print("\nNumber of incorrect tickets:", len(wrong_tickets))


# Display original ticket text
wrong_ticket_details = tickets_df[
    tickets_df["ticket_id"].isin(wrong_tickets["ticket_id"])
][["ticket_id", "text", "true_category"]]

print("\nIncorrect tickets with their original text:")
print(wrong_ticket_details.to_string(index=False))


# Explain why chain-of-thought is not needed
print("\nWhy chain-of-thought is not needed:")

print(
    "This is a simple four-category classification task. "
    "Clear instructions and few-shot examples are enough. "
    "Chain-of-thought would increase token usage and API cost."
)

# Process all 150 tickets for structured extraction

mock_llm.reset()

all_tickets_df = pd.read_csv("data/raw/tickets.csv")
all_tickets_df["text"] = all_tickets_df["text"].fillna("").astype(str)

extraction_results = []

for _, row in all_tickets_df.iterrows():

    ticket_id = row["ticket_id"]
    ticket_text = row["text"]

    record, status, attempts = extract_ticket_with_retry(ticket_text)

    result = {
        "ticket_id": ticket_id,
        "status": status,
        "attempts": attempts,
        "record": record.model_dump() if record else None
    }

    extraction_results.append(result)

    print(ticket_id, status, attempts)


# Save results as JSON Lines
with open("outputs/ticket_extractions.jsonl", "w") as file:
    for result in extraction_results:
        file.write(json.dumps(result) + "\n")


# Display summary
valid_count = sum(
    result["status"] == "valid"
    for result in extraction_results
)

manual_count = sum(
    result["status"] == "manual_review"
    for result in extraction_results
)

print("\nEXTRACTION SUMMARY")
print("Total tickets:", len(extraction_results))
print("Valid tickets:", valid_count)
print("Manual review:", manual_count)
print("Saved to outputs/ticket_extractions.jsonl")
# Extraction statistics

first_attempt = sum(
    result["status"] == "valid" and result["attempts"] == 1
    for result in extraction_results
)

after_retry = sum(
    result["status"] == "valid" and result["attempts"] > 1
    for result in extraction_results
)

manual_review = sum(
    result["status"] == "manual_review"
    for result in extraction_results
)

valid_records = [
    result["record"]
    for result in extraction_results
    if result["record"] is not None
]

refund_count = sum(
    record["wants_refund"] is True
    for record in valid_records
)

missing_subscriber = sum(
    record["subscriber_id"] is None
    for record in valid_records
)

print("\nDETAILED EXTRACTION STATISTICS")
print("Valid on first attempt:", first_attempt)
print("Valid after retry:", after_retry)
print("Manual review:", manual_review)
print("Wants refund:", refund_count)
print("Missing subscriber ID:", missing_subscriber)



def chunk_text(text, size=400, overlap=60):
    """Split policy text into overlapping chunks."""
    chunks = []
    start = 0

    while start < len(text):
        end = start + size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        # Stop if the current chunk already covers the remaining text
        if end >= len(text):
            break

        start += size - overlap

    return chunks

# Load and split all policy documents
policy_files = list(Path("data/policies").glob("*.txt"))

all_chunks = []

for file_path in policy_files:
    text = file_path.read_text(encoding="utf-8")

    chunks = chunk_text(text)

    print(file_path.name, ":", len(chunks), "chunks")

    for i, chunk in enumerate(chunks):
        all_chunks.append({
            "source": file_path.name,
            "chunk_id": i,
            "text": chunk
        })

print("\nTotal chunks:", len(all_chunks))

# Create an in-memory ChromaDB client
client = chromadb.Client()

# Load the embedding model
embedding_function = (
    embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
)

# Create a collection using cosine similarity
collection = client.create_collection(
    name="tataplay_policies",
    metadata={"hnsw:space": "cosine"},
    embedding_function=embedding_function
)

print("ChromaDB collection created successfully.")
# Store policy chunks in ChromaDB
collection.add(
    ids=[
        f"{chunk['source']}_{chunk['chunk_id']}"
        for chunk in all_chunks
    ],
    documents=[
        chunk["text"]
        for chunk in all_chunks
    ],
    metadatas=[
        {
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"]
        }
        for chunk in all_chunks
    ]
)

# Compare retrieval with smaller chunks (200/30)
small_chunks = []

for file_path in policy_files:
    text = file_path.read_text(encoding="utf-8")
    chunks = chunk_text(text, size=200, overlap=30)

    for i, chunk in enumerate(chunks):
        small_chunks.append({
            "source": file_path.name,
            "chunk_id": i,
            "text": chunk
        })

print("Small chunk count:", len(small_chunks))

# Create a separate ChromaDB collection
small_collection = client.create_collection(
    name="tataplay_policies_small",
    metadata={"hnsw:space": "cosine"},
    embedding_function=embedding_function
)

# Store smaller chunks
small_collection.add(
    ids=[
        f"small_{chunk['source']}_{chunk['chunk_id']}"
        for chunk in small_chunks
    ],
    documents=[chunk["text"] for chunk in small_chunks],
    metadatas=[
        {
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"]
        }
        for chunk in small_chunks
    ]
)

print("Small collection stored:", small_collection.count())
policy_eval_df = pd.read_csv("data/raw/policy_eval.csv")
# Evaluate retrieval using smaller chunks

small_top3_correct = 0
small_fact_correct = 0
small_answerable_count = 0

for _, row in policy_eval_df.iterrows():

    expected_file = row["expected_file"]

    # Only evaluate answerable questions
    if pd.isna(expected_file) or str(expected_file).strip() == "":
        continue

    small_answerable_count += 1

    results = small_collection.query(
        query_texts=[row["question"]],
        n_results=3
    )

    retrieved_sources = results["metadatas"][0]
    retrieved_texts = results["documents"][0]

    # Check whether expected file is in top 3
    if expected_file in [item["source"] for item in retrieved_sources]:
        small_top3_correct += 1

    # Check whether expected fact exists in retrieved chunks
    combined_text = " ".join(retrieved_texts).lower()
    expected_fact = str(row["expected_fact"]).lower()

    if expected_fact in combined_text:
        small_fact_correct += 1

print("\nSMALL CHUNK RETRIEVAL RESULTS")
print("Answerable questions:", small_answerable_count)
print("Top-3 correct:", small_top3_correct)
print("Expected facts found:", small_fact_correct)
def retrieve(query, k=3):
    """Retrieve the top-k relevant policy chunks."""
    results = collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved_chunks = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved_chunks.append({
            "source": metadata["source"],
            "text": document,
            "similarity": 1 - distance
        })

    return retrieved_chunks
def retrieve_small(query, k=3):
    """Retrieve top-k relevant chunks from the smaller chunk collection."""
    results = small_collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved_chunks = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved_chunks.append({
            "source": metadata["source"],
            "text": document,
            "similarity": 1 - distance
        })

    return retrieved_chunks
print("Policy chunks stored successfully.")
print("Total stored chunks:", collection.count())
# Test policy retrieval
query = "How much does a replacement remote cost?"

retrieved_chunks = retrieve(query, k=3)

print("\nUSER QUESTION:", query)
print("\nRETRIEVED POLICY CHUNKS:")

for i, chunk in enumerate(retrieved_chunks):
    print(f"\nResult {i + 1}:")
    print("Source:", chunk["source"])
    print("Text:", chunk["text"])
    print("Similarity:", round(chunk["similarity"], 4))
# Load policy evaluation questions
policy_eval_df = pd.read_csv("data/raw/policy_eval.csv")

print("\nPOLICY EVALUATION QUESTIONS")
print("Total questions:", len(policy_eval_df))
print(policy_eval_df.head())

# Evaluate retrieval for all policy questions
evaluation_results = []

for _, row in policy_eval_df.iterrows():
    question = row["question"]
    expected_file = row["expected_file"]

    retrieved = retrieve(question, k=3)

    retrieved_sources = [
        chunk["source"] for chunk in retrieved
    ]

    top1_correct = (
        retrieved_sources[0] == expected_file
    )

    top3_correct = (
        expected_file in retrieved_sources
    )

    evaluation_results.append({
        "question": question,
        "expected_file": expected_file,
        "top1_source": retrieved_sources[0],
        "top1_correct": top1_correct,
        "top3_correct": top3_correct,
        "top1_similarity": retrieved[0]["similarity"]
    })

print("\nRETRIEVAL EVALUATION")
print("Total questions:", len(evaluation_results))
print("Top-1 correct:", sum(r["top1_correct"] for r in evaluation_results))
print("Top-3 correct:", sum(r["top3_correct"] for r in evaluation_results))
# Separate answerable and unanswerable questions
answerable_similarities = [
    r["top1_similarity"]
    for r in evaluation_results
    if pd.notna(r["expected_file"])
    and str(r["expected_file"]).strip() != ""
]

unanswerable_similarities = [
    r["top1_similarity"]
    for r in evaluation_results
    if pd.isna(r["expected_file"])
    or str(r["expected_file"]).strip() == ""
]

print("\nSIMILARITY ANALYSIS")

print(
    "Answerable similarity range:",
    round(min(answerable_similarities), 3),
    "to",
    round(max(answerable_similarities), 3)
)

print(
    "Unanswerable similarities:",
    [round(value, 3) for value in unanswerable_similarities]
)

# Keyword-based retrieval baseline
def keyword_baseline(question):
    """Find the policy file with the most shared keywords."""

    question_words = set(
        re.findall(r"[a-z]+", question.lower())
    ) - set(mock_llm.STOP)

    scores = {}

    for file_path in sorted(Path("data/policies").glob("*.txt")):
        policy_text = file_path.read_text(encoding="utf-8")

        policy_words = set(
            re.findall(r"[a-z]+", policy_text.lower())
        ) - set(mock_llm.STOP)

        scores[file_path.name] = len(
            question_words & policy_words
        )

    # Highest score wins; alphabetical order breaks ties
    best_file = sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0])
    )[0][0]

    return best_file

# Evaluate keyword baseline on answerable questions
keyword_correct = 0
answerable_count = 0

for _, row in policy_eval_df.iterrows():
    expected_file = row["expected_file"]

    if pd.notna(expected_file) and str(expected_file).strip() != "":
        answerable_count += 1

        predicted_file = keyword_baseline(row["question"])

        if predicted_file == expected_file:
            keyword_correct += 1

keyword_accuracy = keyword_correct / answerable_count * 100

print("\nKEYWORD BASELINE RESULTS")
print("Answerable questions:", answerable_count)
print("Correct predictions:", keyword_correct)
print("Top-1 accuracy:", round(keyword_accuracy, 2), "%")

def answer_question(question):
    """Answer a question using only retrieved policy context."""

    retrieved = retrieve(question, k=3)

    # Check similarity threshold
    threshold = 0.32

    if retrieved[0]["similarity"] < threshold:
        return "I don't have enough information to answer that."

    context = "\n\n".join(
        f"[{chunk['source']}]\n{chunk['text']}"
        for chunk in retrieved
    )

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT\n"
                "Answer the question using only the context provided. "
                "Do not use outside knowledge."
            )
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION:\n{question}"
            )
        }
    ]

    return call_llm(messages)
# Evaluate grounded and ungrounded answers

def answer_question_ungrounded(question):
    """Answer without providing policy context."""

    messages = [
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question."
        },
        {
            "role": "user",
            "content": question
        }
    ]

    return call_llm(messages)


rag_results = []

for _, row in policy_eval_df.iterrows():

    question = row["question"]
    expected_file = row["expected_file"]

    # Get retrieved policy chunks
    retrieved = retrieve(question, k=3)

    top1_source = retrieved[0]["source"]
    top1_similarity = retrieved[0]["similarity"]

    hit_at_3 = (
        expected_file in [chunk["source"] for chunk in retrieved]
        if pd.notna(expected_file)
        else False
    )

    # Generate grounded answer
    grounded_answer = answer_question(question)

    # Generate ungrounded answer
    ungrounded_answer = answer_question_ungrounded(question)

    rag_results.append({
        "question": question,
        "expected_file": expected_file,
        "top1_source": top1_source,
        "top1_similarity": top1_similarity,
        "hit_at_3": hit_at_3,
        "grounded_answer": grounded_answer,
        "ungrounded_answer": ungrounded_answer
    })


def answer_question_small(question):
    """Generate an answer using the smaller policy chunks."""

    retrieved = retrieve_small(question, k=3)

    if retrieved[0]["similarity"] < 0.32:
        return "I don't have enough information to answer that."

    context = "\n\n".join(
        f"[{chunk['source']}]\n{chunk['text']}"
        for chunk in retrieved
    )

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT\n"
                "Answer using only the provided policy context. "
                "Do not use outside knowledge."
            )
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION:\n{question}"
            )
        }
    ]

    return call_llm(messages)

# Save evaluation results
rag_eval_df = pd.DataFrame(rag_results)

rag_eval_df.to_csv(
    "outputs/rag_eval.csv",
    index=False
)

print("\nRAG EVALUATION COMPLETED")
print("Total questions:", len(rag_eval_df))
print("Saved to outputs/rag_eval.csv")

print("\nGrounded answers:")
print(rag_eval_df[[
    "question",
    "grounded_answer"
]].to_string(index=False))

print("\nUngrounded answers:")
print(rag_eval_df[[
    "question",
    "ungrounded_answer"
]].to_string(index=False))

# Compare smaller chunks using answerable questions

small_top3_fact_count = 0
small_grounded_fact_count = 0
small_comparison_results = []

for _, row in policy_eval_df.iterrows():

    expected_file = row["expected_file"]

    if pd.isna(expected_file) or str(expected_file).strip() == "":
        continue

    question = row["question"]
    expected_fact = str(row["expected_fact"]).lower()

    retrieved = retrieve_small(question, k=3)

    retrieved_text = " ".join(
        chunk["text"] for chunk in retrieved
    ).lower()

    fact_in_chunks = expected_fact in retrieved_text

    if fact_in_chunks:
        small_top3_fact_count += 1

    small_answer = answer_question_small(question)

    normalized_answer = " ".join(
        small_answer.lower().split()
    )
    normalized_fact = " ".join(expected_fact.split())

    fact_in_answer = normalized_fact in normalized_answer

    if fact_in_answer:
        small_grounded_fact_count += 1

    small_comparison_results.append({
        "question": question,
        "expected_fact": expected_fact,
        "fact_in_top3": fact_in_chunks,
        "small_grounded_answer": small_answer,
        "fact_in_answer": fact_in_answer
    })

print("\nSMALL CHUNK COMPARISON")
print("Answerable questions:", len(small_comparison_results))
print("Expected facts in top-3:", small_top3_fact_count)
print("Expected facts in grounded answers:", small_grounded_fact_count)

# PART D - TASK 5: RETENTION COPILOT

# Load priority subscribers
priority_df = pd.read_csv("outputs/retention_priority.csv")

# Load subscriber segments
segments_df = pd.read_csv("outputs/segments.csv")

# Load the saved churn model
churn_model = joblib.load("outputs/churn_model.joblib")

print("\nRETENTION COPILOT DATA LOADED")
print("Priority subscribers:", len(priority_df))
print("Segments:", len(segments_df))
print("Churn model loaded successfully.")

def get_subscriber_details(subscriber_id):
    """Get subscriber information from the SQLite database."""

    with sqlite3.connect("data/tataplay.db") as connection:
        query = """
        SELECT *
        FROM subscribers
        WHERE subscriber_id = ?
        """

        result = pd.read_sql_query(
            query,
            connection,
            params=(subscriber_id,)
        )

    if result.empty:
        raise ValueError(f"Subscriber {subscriber_id} not found")

    return result.iloc[0].to_dict()
# Test subscriber lookup
test_subscriber = get_subscriber_details("TP01119")

print("\nSUBSCRIBER LOOKUP TEST")
print(test_subscriber)

def prepare_subscriber_features(subscriber_id):
    """Prepare one subscriber's features for churn prediction."""

    subscriber = get_subscriber_details(subscriber_id)

    recharge_features = build_features([subscriber_id])

    recharge_data = recharge_features.iloc[0].to_dict()

    subscriber.update({
        "n_success_6m": recharge_data["n_success_6m"],
        "n_failed_6m": recharge_data["n_failed_6m"],
        "recency_days": recharge_data["recency_days"]
    })

    feature_df = pd.DataFrame([subscriber])

    # Keep the same feature columns used during model training
    feature_df = feature_df.drop(
        columns=[
            "subscriber_id",
            "churned",
            "closure_request_logged",
            "next_cycle_recharge_inr"
        ]
    )

    # Convert missing values to NaN
    feature_df = feature_df.replace({None: float("nan")})

    return feature_df
# Test subscriber feature preparation
test_features = prepare_subscriber_features("TP01119")

print("\nPREPARED SUBSCRIBER FEATURES")
print(test_features)
print("Shape:", test_features.shape)

# Predict churn probability
churn_probability = churn_model.predict_proba(test_features)[0][1]

print("\nCHURN PROBABILITY:", round(churn_probability, 4))
def get_risk_band(churn_probability):
    """Assign a risk band based on churn probability."""

    if churn_probability >= 0.40:
        return "High"
    elif churn_probability >= 0.20:
        return "Medium"
    else:
        return "Low"


# Test risk band
risk_band = get_risk_band(churn_probability)

print("\nRISK BAND:", risk_band)
def get_subscriber_segment(subscriber_id):
    """Get the subscriber's segment name."""

    result = segments_df[
        segments_df["subscriber_id"] == subscriber_id
    ]

    if result.empty:
        raise ValueError("Subscriber segment not found")

    return result.iloc[0]["segment_name"]


# Test segment lookup
segment_name = get_subscriber_segment("TP01119")

print("\nSUBSCRIBER SEGMENT:", segment_name)
def get_retention_policy():
    """Read the retention offers policy."""

    policy_path = Path(
        "data/policies/retention_offers_policy.txt"
    )

    return policy_path.read_text(encoding="utf-8")

def get_policy_context(risk_band):
    """Retrieve the top 3 policy chunks for the risk band."""

    query = f"Retention offer for a {risk_band} risk subscriber"

    results = retrieve(query, k=3)

    context = ""

    for item in results:
        context += f"[{item['source']}]\n"
        context += item["text"] + "\n\n"

    return context

def generate_retention_brief(
    subscriber_id,
    risk_band,
    tenure_months,
    failed_recharges,
    segment_name,
    policy_context
):
    """Generate a retention brief using the LLM."""

    system_message = (
    "You are a Tata Play RETENTION BRIEF assistant.\n"
    "Use only the provided subscriber facts and policy context.\n"
    "Follow the retention policy exactly.\n"
    "Do not invent offers or combine multiple offers.\n"
    "Return the result in this JSON format:\n"
    + retention_parser.get_format_instructions()
)

    user_message = f"""
FACTS:
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure_months}
failed_recharges_6m: {failed_recharges}
segment: {segment_name}

POLICY CONTEXT:
{policy_context}
"""

    response = call_llm([
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message}
    ])

    return response

def generate_validated_brief(
    subscriber_id,
    risk_band,
    tenure_months,
    failed_recharges,
    segment_name,
    policy_context
):
    """Generate and validate a retention brief with retries."""

    response = generate_retention_brief(
        subscriber_id,
        risk_band,
        tenure_months,
        failed_recharges,
        segment_name,
        policy_context
    )

    for attempt in range(3):
        try:
            brief = retention_parser.parse(response)
            return brief.model_dump()

        except OutputParserException as error:
            if attempt == 2:
                print("Brief validation failed:", error)
                return None

            response = call_llm([
                {
                    "role": "system",
                    "content": (
                        "Correct the JSON response. "
                        "Return only valid JSON matching the required schema."
                        + retention_parser.get_format_instructions()
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"Previous response:\n{response}\n\n"
                        f"Validation error:\n{error}"
                    )
                }
            ])

    return None

def recommend_retention_offer(risk_band, tenure_months, failed_recharges):
    """Recommend an offer using the retention policy rules."""

    if risk_band != "High":
        return "No retention offer applies"

    if failed_recharges >= 3:
        return "Auto-renew setup call and 7-day grace extension"

    if tenure_months >= 12:
        return "15% loyalty discount on next 3 recharges"

    return "Free add-on pack for 2 months"
# Test retention offer recommendation
test_offer = recommend_retention_offer(
    risk_band=risk_band,
    tenure_months=16,
    failed_recharges=0
)

print("\nRECOMMENDED RETENTION OFFER:", test_offer)

def retrieve_retention_context(risk_band, tenure_months, failed_recharges):
    """Retrieve relevant retention policy chunks."""

    query = (
        f"Retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{failed_recharges} failed recharges in the last six months"
    )

    results = retrieve(query, k=3)

    context = "\n\n".join(
        f"[{chunk['source']}]\n{chunk['text']}"
        for chunk in results
    )

    return context
# Test retention policy retrieval
retention_context = retrieve_retention_context(
    risk_band=risk_band,
    tenure_months=16,
    failed_recharges=0
)

print("\nRETRIEVED RETENTION POLICY")
print(retention_context)

def build_brief(subscriber_id):
    """Build a complete retention brief for one subscriber."""

    # Get subscriber details
    subscriber = get_subscriber_details(subscriber_id)

    # Prepare features and predict churn probability
    features = prepare_subscriber_features(subscriber_id)

    churn_probability = churn_model.predict_proba(features)[0][1]

    # Assign risk band
    risk_band = get_risk_band(churn_probability)

    # Get subscriber segment
    segment_name = get_subscriber_segment(subscriber_id)

    # Get recharge information
    failed_recharges = features.iloc[0]["n_failed_6m"]
    tenure_months = subscriber["tenure_months"]

    # Retrieve policy context
    policy_context = get_policy_context(risk_band)

    # Generate and validate the final brief
    brief = generate_validated_brief(
        subscriber_id=subscriber_id,
        risk_band=risk_band,
        tenure_months=tenure_months,
        failed_recharges=failed_recharges,
        segment_name=segment_name,
        policy_context=policy_context
    )

    return brief
# Verify one high-risk subscriber

subscriber_id = "TP00798"

details = get_subscriber_details(subscriber_id)
features = prepare_subscriber_features(subscriber_id)

print("Subscriber ID:", subscriber_id)
print("Tenure:", details["tenure_months"])
print("Failed recharges:", features.iloc[0]["n_failed_6m"])
print("Retention brief:", build_brief(subscriber_id))
# Test retention brief for one subscriber
brief = build_brief("TP01119")

print("\nFINAL RETENTION BRIEF")
print(brief)
# Generate retention briefs for all priority subscribers

retention_briefs = []

for subscriber_id in priority_df["subscriber_id"]:
    brief = build_brief(subscriber_id)

    if brief is not None:
        retention_briefs.append(brief)

with open("outputs/retention_briefs.jsonl", "w") as file:
    for brief in retention_briefs:
        file.write(json.dumps(brief) + "\n")

print("Total retention briefs generated:", len(retention_briefs))
