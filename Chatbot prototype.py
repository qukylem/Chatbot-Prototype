# Imported libraries
from google import genai
from sentence_transformers import SentenceTransformer
import chromadb
import numpy as np

# Load embedding model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Create persistent ChromaDB client
chroma_client = chromadb.PersistentClient(path="./chroma_db")

# Create or load collection
collection = chroma_client.get_or_create_collection(name="info1")

# Load and chunk data
with open('information.txt', 'r') as f:
    docs = [line.strip() for line in f if line.strip()]

# Create embeddings
embeddings = embedding_model.encode(
    docs,
    convert_to_numpy=True
)

# Add documents only if collection is empty
if collection.count() == 0:
    collection.add(
        documents=docs,
        embeddings=embeddings.tolist(),
        ids=[str(i) for i in range(len(docs))]
    )

print("Database ready:", embeddings.shape)

# User input
user_input = input("Enter your message: ")

# Embed user question
query_embedding = embedding_model.encode(user_input).tolist()

# Retrieve relevant documents
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)

# Combine retrieved context
context = "\n".join(results["documents"][0])

# Gemini API client
gemini_client = genai.Client(
    api_key="INSERT_YOUR_API_KEY_HERE"
)

# Generate response
response = gemini_client.models.generate_content(
    model="gemini-2.5-flash",
    contents=f"""
You only answer school/college related questions.

Use the context below to answer the question.
Do not make up information.

Context:
<<<
{context}
>>>

User Question:
{user_input}
"""
)

# Print response
print(response.text)