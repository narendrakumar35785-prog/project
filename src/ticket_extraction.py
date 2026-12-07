
import sys
import json
from pathlib import Path
from typing import Optional, Literal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from llm_client import call_llm


class TicketRecord(BaseModel):
    """Structure and validate extracted ticket information."""

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


def extract_ticket(ticket_text):
    """Extract structured information from a support ticket."""

    messages = [
        {
            "role": "system",
            "content": """
You are a customer support ticket information extractor.

TICKET EXTRACTOR

Extract these fields from the ticket:
subscriber_id, category, urgency, wants_refund.

Category must be one of:
billing, signal, plan_change, cancellation, other.

Urgency must be an integer between 1 and 5.
wants_refund must be true or false.

Return only a valid JSON object.
Do not include explanations or markdown.
"""
        },
        {
            "role": "user",
            "content": ticket_text
        }
    ]

    response = call_llm(messages)

    return response


def validate_with_retry(ticket_text, max_retries=2):
    """Validate an extracted record and retry invalid responses."""

    response = extract_ticket(ticket_text)

    for attempt in range(max_retries + 1):
        try:
            data = json.loads(response)
            record = TicketRecord.model_validate(data)

            return record.model_dump(), True

        except (json.JSONDecodeError, ValidationError) as error:

            if attempt == max_retries:
                return None, False

            error_message = str(error)

            messages = [
                {
                    "role": "system",
                    "content": """
You are a customer support ticket information extractor.

TICKET EXTRACTOR

Return only a valid JSON object containing:
subscriber_id, category, urgency, wants_refund.

Use only these categories:
billing, signal, plan_change, cancellation, other.

Urgency must be between 1 and 5.
wants_refund must be a Boolean.
"""
                },
                {
                    "role": "user",
                    "content": ticket_text
                },
                {
                    "role": "assistant",
                    "content": response
                },
                {
                    "role": "user",
                    "content": (
                        "VALIDATION ERROR: "
                        + error_message
                        + ". Correct the previous response and return valid JSON only."
                    )
                }
            ]

            response = call_llm(messages)

    return None, False


def main():
    """Process all support tickets and save validated records."""

    tickets = pd.read_csv("data/raw/tickets.csv")

    output_path = Path("outputs/ticket_extractions.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    valid_count = 0
    manual_review_count = 0
    retry_count = 0

    with output_path.open("w", encoding="utf-8") as file:

        for _, ticket in tickets.iterrows():

            ticket_id = ticket["ticket_id"]
            ticket_text = str(ticket["text"])

            if pd.isna(ticket["text"]) or ticket_text.strip() in ("", "..."):
                result = {
                    "ticket_id": ticket_id,
                    "subscriber_id": (
                        None if pd.isna(ticket["subscriber_id"])
                        else ticket["subscriber_id"]
                    ),
                    "category": None,
                    "urgency": None,
                    "wants_refund": None,
                    "status": "manual_review"
                }

                manual_review_count += 1

            else:
                result_data, success = validate_with_retry(ticket_text)

                if success:
                    result = {
                        "ticket_id": ticket_id,
                        **result_data,
                        "status": "valid"
                    }

                    valid_count += 1

                else:
                    result = {
                        "ticket_id": ticket_id,
                        "subscriber_id": ticket["subscriber_id"],
                        "category": None,
                        "urgency": None,
                        "wants_refund": None,
                        "status": "manual_review"
                    }

                    manual_review_count += 1

            file.write(json.dumps(result) + "\n")

    print("\nTicket extraction completed.")
    print("Total tickets:", len(tickets))
    print("Valid extractions:", valid_count)
    print("Manual review:", manual_review_count)
    print("Output file:", output_path)


if __name__ == "__main__":
    main()
