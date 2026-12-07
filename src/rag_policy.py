import pandas as pd
import sys
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_client import call_llm


ROOT = Path(__file__).resolve().parent.parent
POLICY_DIR = ROOT / "data" / "policies"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60


def load_policy_documents():
    """Load all policy text files."""
    documents = []

    for file_path in POLICY_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        documents.append({
            "name": file_path.name,
            "text": text
        })

    return documents


def split_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping character chunks."""
    chunks = []
    start = 0

    while start + overlap < len(text):
        chunk = text[start:start + chunk_size].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def build_policy_collection():
    """Create a ChromaDB collection containing policy chunks."""
    documents = load_policy_documents()

    embedding_function = (
        embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    client = chromadb.Client()

    try:
        client.delete_collection("tata_play_policies")
    except Exception:
        pass

    collection = client.create_collection(
        name="tata_play_policies",
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    all_chunks = []
    all_ids = []
    all_metadata = []

    for document in documents:
        chunks = split_into_chunks(
            document["text"],
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP
        )

        for index, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f'{document["name"]}_{index}')
            all_metadata.append({
                "source": document["name"]
            })

    collection.add(
        ids=all_ids,
        documents=all_chunks,
        metadatas=all_metadata
    )

    print("Policy collection created successfully.")
    print("Documents loaded:", len(documents))
    print("Total chunks:", len(all_chunks))

    return collection, embedding_function

def retrieve_policy(collection, embedding_function, question, top_k=3):
    """Retrieve the most relevant policy chunks for a question."""
    results = collection.query(
        query_texts=[question],
        n_results=top_k
    )

    retrieved_chunks = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved_chunks.append({
            "text": document,
            "source": metadata["source"],
            "distance": distance,
            "similarity": 1 - distance
        })

    return retrieved_chunks

def answer_policy_question(collection, model, question):
    """Answer a policy question using relevant retrieved policy context."""
    results = retrieve_policy(collection, model, question)

    # Reject questions when the closest policy chunk is not relevant enough.
    if not results or results[0]["similarity"] < 0.32:
        return "I don't have enough information to answer that."

    context_parts = []

    for result in results:
        context_parts.append(
            f'[{result["source"]}]\n{result["text"]}'
        )

    context = "\n\n".join(context_parts)

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. Answer the question using only "
                "the retrieved policy context. Do not invent information. "
                "If the context does not contain the answer, say: "
                "I don't have enough information to answer that."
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


def evaluate_rag(collection, embedding_function):
    """Evaluate retrieval and grounded/ungrounded answers."""
    eval_path = ROOT / "data" / "raw" / "policy_eval.csv"
    output_path = ROOT / "outputs" / "rag_eval.csv"

    questions = pd.read_csv(eval_path)
    results = []

    for _, row in questions.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = row["expected_fact"]

        retrieved = retrieve_policy(
            collection, embedding_function, question, top_k=3
        )

        top1_source = retrieved[0]["source"] if retrieved else ""
        top1_similarity = (
            retrieved[0]["similarity"] if retrieved else 0
        )

        sources = [item["source"] for item in retrieved]

        grounded_answer = answer_policy_question(
            collection, embedding_function, question
        )

        ungrounded_context = "\n\n".join(
            f'[{item["source"]}]\n{item["text"]}'
            for item in retrieved
        )

        ungrounded_messages = [
            {
                "role": "system",
                "content": (
                    "POLICY ASSISTANT. Answer the question using your "
                    "general knowledge. Do not limit your answer to "
                    "the supplied context."
                )
            },
            {
                "role": "user",
                "content": (
                    f"CONTEXT:\n{ungrounded_context}\n\n"
                    f"QUESTION:\n{question}"
                )
            }
        ]

        ungrounded_answer = call_llm(ungrounded_messages)

        if pd.isna(expected_file):
            correct = (
                "I don't have enough information"
                in grounded_answer
            )
        else:
            correct = (
                expected_file in sources
                and str(expected_fact).lower()
                in grounded_answer.lower()
            )

        results.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": round(top1_similarity, 4),
            "hit_at_3": (
                expected_file in sources
                if pd.notna(expected_file) else False
            ),
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer,
            "correct": correct
        })

        print("\nQuestion:", question)
        print("Top-1 source:", top1_source)
        print("Top-1 similarity:", round(top1_similarity, 4))
        print("Grounded answer:", grounded_answer)
        print("Ungrounded answer:", ungrounded_answer)

    results_df = pd.DataFrame(results)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    print("\nRAG Evaluation Summary")
    print("Total questions:", len(results_df))
    print("Correct grounded answers:", results_df["correct"].sum())
    print("Hit@3:", results_df["hit_at_3"].sum())
    print("Results saved to:", output_path)

    

def compare_chunk_sizes():
    """Compare retrieval and answer performance for different chunk sizes."""

    global CHUNK_SIZE, CHUNK_OVERLAP

    configurations = [
        (200, 30),
        (400, 60)
    ]

    eval_path = ROOT / "data" / "raw" / "policy_eval.csv"
    questions = pd.read_csv(eval_path)

    # Keep only questions that have an expected policy document.
    answerable = questions.dropna(subset=["expected_file"])

    comparison = []

    for chunk_size, overlap in configurations:
        CHUNK_SIZE = chunk_size
        CHUNK_OVERLAP = overlap

        print(f"\nTesting chunk size {chunk_size}, overlap {overlap}")

        collection, model = build_policy_collection()

        total_chunks = collection.count()
        hit_at_3 = 0
        grounded_correct = 0

        for _, row in answerable.iterrows():
            question = row["question"]
            expected_file = row["expected_file"]
            expected_fact = str(row["expected_fact"]).lower()

            retrieved = retrieve_policy(collection, model, question)
            sources = [item["source"] for item in retrieved]

            # Check whether the correct policy appears in the top 3.
            if expected_file in sources:
                hit_at_3 += 1

            answer = answer_policy_question(
                collection, model, question
            )

            # Check whether the answer contains the expected fact
            # and the correct policy was retrieved.
            if (
                expected_file in sources
                and expected_fact in answer.lower()
            ):
                grounded_correct += 1

        total_questions = len(answerable)

        comparison.append({
            "chunk_size": chunk_size,
            "overlap": overlap,
            "total_chunks": total_chunks,
            "answerable_questions": total_questions,
            "hit_at_3": hit_at_3,
            "hit_at_3_percent": round(
                hit_at_3 / total_questions * 100, 2
            ),
            "grounded_correct": grounded_correct,
            "grounded_accuracy_percent": round(
                grounded_correct / total_questions * 100, 2
            )
        })

    comparison_df = pd.DataFrame(comparison)

    output_path = ROOT / "outputs" / "chunk_size_comparison.csv"
    comparison_df.to_csv(output_path, index=False)

    print("\nChunk Size Comparison")
    print(comparison_df.to_string(index=False))
    print("\nSaved to:", output_path)


if __name__ == "__main__":
    compare_chunk_sizes()