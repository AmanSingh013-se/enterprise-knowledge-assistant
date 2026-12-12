# uv add qdrant-client sentence-transformers python-dotenv groq

# ============================================================
# PART 1 — IMPORTS AND ENVIRONMENT
# ============================================================

import os
import json
import uuid

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType
)
from sentence_transformers import SentenceTransformer
from groq import Groq


load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not all([QDRANT_URL, QDRANT_API_KEY, GROQ_API_KEY]):
    raise ValueError("Missing API keys in .env file")


# ============================================================
# PART 2 — LOAD EMBEDDING MODEL
# ============================================================

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

EMBEDDING_SIZE = model.get_embedding_dimension()

print("Embedding model ready!")
print(f"Embedding dimensions: {EMBEDDING_SIZE}")


# ============================================================
# PART 3 — CONNECT TO QDRANT
# ============================================================

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

print("Connected to Qdrant Cloud!")


# ============================================================
# PART 4 — CREATE QDRANT COLLECTION
# ============================================================

COLLECTION_NAME = "knowledge_filter"

if not client.collection_exists(COLLECTION_NAME):

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_SIZE,
            distance=Distance.COSINE
        )
    )

    print(f"Created collection: {COLLECTION_NAME}")

else:
    print(f"Collection already exists: {COLLECTION_NAME}")

    collection_info = client.get_collection(COLLECTION_NAME)

    existing_size = collection_info.config.params.vectors.size

    if existing_size != EMBEDDING_SIZE:
        raise ValueError(
            f"Vector dimension mismatch! "
            f"Collection: {existing_size}, "
            f"Model: {EMBEDDING_SIZE}"
        )


# ============================================================
# PART 5 — CREATE PAYLOAD INDEXES
# ============================================================

client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="category",
    field_schema=PayloadSchemaType.KEYWORD,
    wait=True
)

client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="is_active",
    field_schema=PayloadSchemaType.BOOL,
    wait=True
)

print("Payload indexes ready!")


# ============================================================
# PART 6 — LOAD KNOWLEDGE BASE
# ============================================================

with open("knowledge.json", "r", encoding="utf-8") as f:
    documents = json.load(f)

if not isinstance(documents, list) or not documents:
    raise ValueError("Knowledge base must be a non-empty JSON list")

for document in documents:

    if not isinstance(document, dict):
        raise ValueError("Each document must be a JSON object")

    if not all(key in document for key in ["text", "category", "is_active"]):
        raise ValueError("Document is missing required fields")

    if not isinstance(document["text"], str) or not document["text"].strip():
        raise ValueError("Document text cannot be empty")

    if not isinstance(document["category"], str):
        raise ValueError("Document category must be a string")

    if not isinstance(document["is_active"], bool):
        raise ValueError("is_active must be a boolean")

print(f"Loaded {len(documents)} documents")


# ============================================================
# PART 7 — CREATE EMBEDDINGS
# ============================================================

texts = [
    document["text"]
    for document in documents
]

embeddings = model.encode(texts)

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding size: {embeddings.shape[1]}")


# ============================================================
# PART 8 — CREATE QDRANT POINTS
# ============================================================

points = []

for i, document in enumerate(documents):

    # Generate a deterministic ID from document content
    point_id = str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"{document['category']}:{document['text']}"
        )
    )

    point = PointStruct(
        id=point_id,
        vector=embeddings[i].tolist(),
        payload=document
    )

    points.append(point)


# ============================================================
# PART 9 — UPLOAD DOCUMENTS TO QDRANT
# ============================================================

client.upsert(
    collection_name=COLLECTION_NAME,
    points=points,
    wait=True
)

print(f"Uploaded {len(points)} documents to Qdrant!")


# ============================================================
# PART 10 — SEARCH QDRANT
# ============================================================

def search(query, top_k=3):

    query_vector = model.encode(query).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True
    ).points

    return results


# ============================================================
# PART 11 — FILTERED SEARCH
# ============================================================

def search_with_filter(query, query_filter=None, top_k=3):

    query_vector = model.encode(query).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        query_filter=query_filter
    ).points

    return results


# ============================================================
# PART 12 — CREATE METADATA FILTERS
# ============================================================

reimbursement_filter = Filter(
    must=[
        FieldCondition(
            key="category",
            match=MatchValue(value="reimbursement")
        ),
        FieldCondition(
            key="is_active",
            match=MatchValue(value=True)
        )
    ]
)


leave_filter = Filter(
    must=[
        FieldCondition(
            key="category",
            match=MatchValue(value="leave")
        ),
        FieldCondition(
            key="is_active",
            match=MatchValue(value=True)
        )
    ]
)


# ============================================================
# PART 13 — TEST FILTERED SEARCH
# ============================================================

query = "How much money can I claim for gym?"

results = search_with_filter(
    query,
    reimbursement_filter,
    top_k=3
)

print("\nReimbursement Search Results:")

for result in results:

    print(f"Score: {result.score:.3f}")
    print(f"Category: {result.payload['category']}")
    print(f"Text: {result.payload['text']}")
    print()


# ============================================================
# PART 14 — CONNECT TO GROQ
# ============================================================

groq_client = Groq(
    api_key=GROQ_API_KEY
)


# ============================================================
# PART 15 — ASK THE LLM
# ============================================================

def ask_llm(question, context):

    prompt = f"""
You are an enterprise knowledge assistant.

Answer the question using ONLY the information
provided in the context.

Context:
{context}

Question:
{question}

Instructions:
1. Do not use outside knowledge.
2. Do not invent information.
3. If the answer is not present in the context,
   say: "I don't know based on the provided information."
4. Keep the answer clear and concise.
"""

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content


# ============================================================
# PART 16 — COMPLETE RAG PIPELINE
# ============================================================

question = "How many vacation days do I get?"

# Retrieve only active leave documents
results = search_with_filter(
    question,
    leave_filter,
    top_k=3
)


# Display retrieved documents
print("\nRAG Retrieved Documents:")

for result in results:

    print(f"Score: {result.score:.3f}")
    print(f"Category: {result.payload['category']}")
    print(f"Text: {result.payload['text']}")
    print()


# Extract context
context = "\n".join(
    result.payload["text"]
    for result in results
)


# Generate answer only when context exists
if not context:

    print("No relevant documents found.")
    print("Final Answer: I don't know based on the provided information.")

else:

    answer = ask_llm(question, context)

    print("\nFinal Answer:")
    print(answer)


# ============================================================
# PART 17 — CLOSE CONNECTION
# ============================================================

client.close()