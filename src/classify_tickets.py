
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import mock_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from llm_client import call_llm


def call_prompt(prompt_value):
    """Convert prompt messages and send them to the mock LLM."""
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


def classify_tickets(prompt, tickets):
    """Classify each ticket and return the predicted labels."""
    chain = prompt | call_prompt | StrOutputParser()
    predictions = []

    for ticket in tickets:
        prediction = chain.invoke({"ticket": ticket})
        predictions.append(prediction.strip())

    return predictions


def main():
    # Load ticket data and few-shot examples.
    tickets = pd.read_csv("data/raw/tickets.csv")
    examples = pd.read_csv("data/raw/few_shot_examples.csv")

    # Remove missing, empty and unreadable tickets.
    tickets = tickets.dropna(
        subset=["text", "true_category"]
    ).copy()

    tickets["text"] = tickets["text"].astype(str).str.strip()

    tickets = tickets[
        (tickets["text"] != "") &
        (tickets["text"] != "...")
    ].copy()

    print("Readable tickets:", len(tickets))
    print("Few-shot examples:", len(examples))

    # Weak zero-shot prompt.
    weak_prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET CLASSIFIER. Classify the ticket."),
        ("human", "{ticket}")
    ])

    # Strong zero-shot prompt.
    strong_system = """
You are a customer support ticket classifier.

TICKET CLASSIFIER

Classify the given customer support ticket into exactly one of these labels:
billing, signal, plan_change, cancellation, other.

Return only the label.
Do not explain your answer.
Do not create new labels.
"""

    strong_prompt = ChatPromptTemplate.from_messages([
        ("system", strong_system),
        ("human", "{ticket}")
    ])

    # Few-shot prompt with 13 examples in the system message.
    few_shot_system = """
You are a customer support ticket classifier.

TICKET CLASSIFIER

Classify the given customer support ticket into exactly one of these labels:
billing, signal, plan_change, cancellation, other.

Return only the label.
Do not explain your answer.
Do not create new labels.

Here are examples of correctly classified tickets:
"""

    for _, example in examples.iterrows():
        few_shot_system += (
            f"\nTicket: {example['text']}\n"
            f"Label: {example['label']}\n"
        )

    few_shot_prompt = ChatPromptTemplate.from_messages([
        ("system", few_shot_system),
        ("human", "Ticket: {ticket}")
    ])

    print("Three prompt approaches are ready.")

    ticket_texts = tickets["text"].tolist()

    # Run weak zero-shot classification.
    mock_llm.reset()
    weak_predictions = classify_tickets(
        weak_prompt, ticket_texts
    )
    weak_calls = mock_llm._state["calls"]

    # Run strong zero-shot classification.
    mock_llm.reset()
    zero_shot_predictions = classify_tickets(
        strong_prompt, ticket_texts
    )
    zero_shot_calls = mock_llm._state["calls"]

    # Run few-shot classification.
    mock_llm.reset()
    few_shot_predictions = classify_tickets(
        few_shot_prompt, ticket_texts
    )
    few_shot_calls = mock_llm._state["calls"]

    # Save classification results.
    results = pd.DataFrame({
        "ticket_id": tickets["ticket_id"],
        "true_category": tickets["true_category"],
        "zero_shot": zero_shot_predictions,
        "few_shot": few_shot_predictions
    })

    results.to_csv(
        "outputs/ticket_classification.csv",
        index=False
    )

    # Evaluate predictions.
    allowed_labels = {
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    }

    for name, predictions, total_calls in [
        ("Weak zero-shot", weak_predictions, weak_calls),
        ("Strong zero-shot", zero_shot_predictions, zero_shot_calls),
        ("Few-shot", few_shot_predictions, few_shot_calls)
    ]:
        valid = sum(
            prediction in allowed_labels
            for prediction in predictions
        )

        correct = sum(
            prediction == actual
            for prediction, actual in zip(
                predictions, tickets["true_category"]
            )
        )

        accuracy = correct / len(tickets) * 100

        print(f"\n{name}")
        print("Valid labels:", valid, "/", len(tickets))
        print("Correct predictions:", correct)
        print("Accuracy:", round(accuracy, 2), "%")
        print("Total API calls:", total_calls)
        print("Recovered rate limits:", total_calls - len(tickets))

    print("\nClassification results saved successfully.")
    print("File: outputs/ticket_classification.csv")
    print("Total records:", len(results))


if __name__ == "__main__":
    main()
