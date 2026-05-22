from google import genai
import numpy as np
import sentence_transformers as st
import chromadb

model = st.SentenceTransformer('all-MiniLM-L6-v2')
 
embeddings = model.encode(docs)
print(embeddings.shape)


user_input = input("Enter your message: ")

client = genai.Client(api_key="AIzaSyA2QmfT3LhbB2hhoCJyy4oxegee1gL6NJM")




response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=f"""
You only answer geography-related questions.

User question:
{user_input}
"""
)

print(response.text)