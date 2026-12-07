
import sys
import json
import sqlite3
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from typing import Literal
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from features import build_feature_frame
from llm_client import call_llm
from rag_policy import build_policy_collection, retrieve_policy


DB_PATH = ROOT / "data" / "tataplay.db"
MODEL_PATH = ROOT / "outputs" / "churn_model.joblib"
PRIORITY_PATH = ROOT / "outputs" / "retention_priority.csv"
SEGMENTS_PATH = ROOT / "outputs" / "segments.csv"
OUTPUT_PATH = ROOT / "outputs" / "retention_briefs.jsonl"

CUTOFF_DATE = "2026-03-31"
POLICY_DIR = ROOT / "data" / "policies"


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def get_subscriber_features(subscriber_id):
    """Get subscriber details and recharge features from SQLite."""

    connection = sqlite3.connect(DB_PATH)

    try:
        subscriber = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?",
            connection,
            params=(subscriber_id,)
        )

        recharge_features = pd.read_sql_query(
            """
            SELECT
                ? AS subscriber_id,

                COALESCE(
                    SUM(CASE
                        WHEN status = 'success'
                        AND date(recharge_date) > date(?, '-6 months')
                        AND date(recharge_date) <= date(?)
                        THEN 1 ELSE 0
                    END), 0
                ) AS n_success_6m,

                COALESCE(
                    SUM(CASE
                        WHEN status = 'failed'
                        AND date(recharge_date) > date(?, '-6 months')
                        AND date(recharge_date) <= date(?)
                        THEN 1 ELSE 0
                    END), 0
                ) AS n_failed_6m,

                CAST(
                    julianday(?) -
                    julianday(MAX(
                        CASE
                            WHEN status = 'success'
                            AND date(recharge_date) <= date(?)
                            THEN recharge_date
                        END
                    ))
                    AS INTEGER
                ) AS recency_days

            FROM recharges
            WHERE subscriber_id = ?
            """,
            connection,
            params=(
                subscriber_id,
                CUTOFF_DATE, CUTOFF_DATE,
                CUTOFF_DATE, CUTOFF_DATE,
                CUTOFF_DATE, CUTOFF_DATE,
                subscriber_id
            )
        )

    finally:
        connection.close()

    if subscriber.empty:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    return build_feature_frame(subscriber, recharge_features)


def score_subscriber(subscriber_id):
    """Recalculate churn probability using the saved model."""

    saved_model = joblib.load(MODEL_PATH)
    model = saved_model["model"]

    priority = pd.read_csv(PRIORITY_PATH)

    subscriber_priority = priority[
        priority["subscriber_id"] == subscriber_id
    ]

    if subscriber_priority.empty:
        raise ValueError("Subscriber not found in priority file.")

    original_probability = float(
        subscriber_priority.iloc[0]["churn_probability"]
    )

    features = get_subscriber_features(subscriber_id)

    # Convert SQLite None values into proper missing values.
    features = features.replace({None: np.nan})

    feature_names = model.feature_names_in_.tolist()
    feature_row = features[feature_names]

    new_probability = float(
        model.predict_proba(feature_row)[0][1]
    )

    if round(original_probability, 4) != round(new_probability, 4):
        raise ValueError(
            f"Probability mismatch for {subscriber_id}: "
            f"original={original_probability:.4f}, "
            f"new={new_probability:.4f}"
        )

    return original_probability, features.iloc[0]


def get_risk_band(probability):
    """Assign a risk band using churn probability."""

    if probability >= 0.40:
        return "High"
    elif probability >= 0.20:
        return "Medium"
    else:
        return "Low"


def get_expected_action(risk_band, tenure_months, failed_recharges):
    """Apply the retention offer policy rules."""

    if risk_band == "High" and failed_recharges >= 3:
        return (
            "Offer an auto-renew setup call and a "
            "7 day grace extension."
        )

    elif risk_band == "High" and tenure_months >= 12:
        return (
            "Offer a 15% loyalty discount on the next "
            "three recharges."
        )

    elif risk_band == "High":
        return "Offer a free add-on pack for 2 months."

    return "No retention offer applies."


POLICY_COLLECTION = None
POLICY_EMBEDDING_FUNCTION = None


def get_policy_store():
    """Build the policy collection once and reuse it."""

    global POLICY_COLLECTION, POLICY_EMBEDDING_FUNCTION

    if POLICY_COLLECTION is None:
        POLICY_COLLECTION, POLICY_EMBEDDING_FUNCTION = (
            build_policy_collection()
        )

    return POLICY_COLLECTION, POLICY_EMBEDDING_FUNCTION


def build_brief(subscriber_id):
    """Generate a validated retention brief for one subscriber."""

    probability, subscriber = score_subscriber(subscriber_id)

    risk_band = get_risk_band(probability)
    tenure_months = int(subscriber["tenure_months"])
    failed_recharges = int(subscriber["n_failed_6m"])

    segments = pd.read_csv(SEGMENTS_PATH)

    segment_row = segments[
        segments["subscriber_id"] == subscriber_id
    ]

    if segment_row.empty:
        raise ValueError("Subscriber segment not found.")

    segment = segment_row.iloc[0]["segment_name"]

    expected_action = get_expected_action(
        risk_band,
        tenure_months,
        failed_recharges
    )

    print("Expected action:", repr(expected_action))

    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{failed_recharges} failed recharges"
    )

    collection, embedding_function = get_policy_store()

    retrieved = retrieve_policy(
        collection,
        embedding_function,
        query,
        top_k=3
    )

    policy_context = "\n\n".join(
        f'[{item["source"]}]\n{item["text"]}'
        for item in retrieved
    )

    facts = (
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {failed_recharges}\n"
        f"segment: {segment}"
    )

    messages = [
        {
            "role": "system",
            "content": (
                "RETENTION BRIEF. Return JSON only with these fields: "
                "subscriber_id, risk_band, recommended_action, "
                "policy_source. Use only the supplied policy context. "
                "Follow the retention offer rules exactly. "
                "Do not invent offers or policy sources."
            )
        },
        {
            "role": "user",
            "content": (
                f"FACTS:\n{facts}\n\n"
                f"POLICY CONTEXT:\n{policy_context}"
            )
        }
    ]

    brief, attempts = generate_validated_brief(
        subscriber_id,
        messages,
        expected_action,
        risk_band
    )

    return {
        "subscriber_id": subscriber_id,
        "churn_probability": probability,
        "risk_band": risk_band,
        "facts": facts,
        "brief": brief.model_dump(),
        "attempts": attempts
    }



def action_matches_policy(actual, expected):
    """Check whether the recommended action follows the policy."""

    actual = actual.lower().replace("-", " ")
    expected = expected.lower().replace("-", " ")

    if "auto renew setup call" in expected:
        return (
            "auto renew" in actual
            and "grace extension" in actual
            and "7 day" in actual
        )

    elif "15%" in expected or "15 percent" in expected:
        return (
            "loyalty discount" in actual
            and ("15%" in actual or "15 percent" in actual)
            and "three recharges" in actual
        )

    elif "free add on" in expected:
        return (
            "free add on" in actual
            and "2 months" in actual
        )

    else:
        return "no retention offer" in actual

def generate_validated_brief(
    subscriber_id, messages, expected_action, risk_band
):
    """Generate a brief and retry if validation fails."""

    for attempt in range(3):
        response = call_llm(messages)

        try:
            data = json.loads(response)
            brief = RetentionBrief.model_validate(data)

            if brief.subscriber_id != subscriber_id:
                raise ValueError("Subscriber ID does not match.")

            if brief.risk_band != risk_band:
                raise ValueError("Risk band does not match.")

            if brief.policy_source != "retention_offers_policy.txt":
                raise ValueError("Incorrect policy source.")

            if not (POLICY_DIR / brief.policy_source).is_file():
                raise ValueError("Policy source file does not exist.")

            if not action_matches_policy(
                brief.recommended_action,
                expected_action
            ):
                raise ValueError(
                    "Recommended action does not match policy rules."
                )

            # Store the action in one consistent format.
            brief.recommended_action = expected_action

            return brief, attempt + 1

        except Exception as error:
            print("Validation error:", error)
            print("LLM response:", response)

            messages.append({
                "role": "assistant",
                "content": response
            })

            messages.append({
                "role": "user",
                "content": (
                    f"FACTS:\n{messages[1]['content'].split('FACTS:\n', 1)[-1]}"
                    f"\n\nPOLICY CONTEXT:\n"
                    f"{messages[1]['content'].split('POLICY CONTEXT:\n', 1)[-1]}"
                    f"\n\nVALIDATION ERROR: {error}\n"
                    f"Return corrected JSON only. Use exactly this "
                    f"recommended_action: {expected_action}"
                )
            })

    raise ValueError(
        f"Could not generate a valid brief for {subscriber_id}"
    )


def main():
    """Generate retention briefs for all priority subscribers."""

    priority = pd.read_csv(PRIORITY_PATH)
    results = []

    for subscriber_id in priority["subscriber_id"]:
        print(f"\nGenerating brief for {subscriber_id}...")

        result = build_brief(subscriber_id)
        results.append(result)

        print("Risk band:", result["risk_band"])
        print("Action:", result["brief"]["recommended_action"])
        print("Attempts:", result["attempts"])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")

    print("\nRetention brief generation completed.")
    print("Total briefs:", len(results))
    print("Output file:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
