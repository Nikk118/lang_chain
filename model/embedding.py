from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

embedding=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

text = [
    "Mumbai is known as the financial capital of India.",
    "Artificial intelligence is transforming modern technology.",
    "The Taj Mahal is one of the most famous monuments in the world.",
    "Learning to code requires consistency and practice.",
    "Cricket is one of the most popular sports in India."
]

query="what is taj mahal"

embed_data=embedding.embed_documents(text)
embed_query=embedding.embed_query(query)

score=cosine_similarity([embed_query],embed_data)[0]

index,score=sorted(list(enumerate(score)),key=lambda x:x[1])[-1]

print(query)
print(text[index])
print("similarity score is",score)

