import ollama
from datetime import datetime

language_model = "llama3.2:latest"
embedding_model = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
conversation_history_file = "llm-conversations.txt"
dataset = []
with open("my-fact.txt", "r", encoding="utf-8") as f:
    dataset = f.readlines()
    # print(f"Loaded {len(dataset)} personal facts from my-fact.txt")
VECTOR_DB = []
def add_chunk_to_vector_db(chunk):
    embedding = ollama.embed(embedding_model, input=chunk)['embeddings'][0]
    VECTOR_DB.append((chunk, embedding))
for i, chunk in enumerate(dataset):
    add_chunk_to_vector_db(chunk)
    # print(f"Added chunk {i+1}/{len(dataset)} to vector database.")
def cosine_similarity(vec1, vec2):
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = sum(a * a for a in vec1) ** 0.5
    norm2 = sum(b * b for b in vec2) ** 0.5
    if norm1 == 0 or norm2 == 0:
        return 0
    return dot_product / (norm1 * norm2)
def retriever(query, top_k=3):
    query_embedding = ollama.embed(embedding_model, input=query)['embeddings'][0]
    similarities = []
    for chunk, embedding in VECTOR_DB:
        similarity = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, similarity))
    similarities.sort(key=lambda x: x[1], reverse=True)
    return [chunk for chunk, _ in similarities[:top_k]]
instruction_prompt = "You are a helpful assistant that answers questions based on the provided context. Use the retrieved chunks to formulate your answer. If the information is not sufficient, say you don't know."
while True:
    query = input("Whats Your Query about Me? (type 'quit' to exit) ")
    if query.strip().lower() in {"quit", "exit"}:
        print("Goodbye!")
        break

    results = retriever(query)
    stream = ollama.chat(
      model=language_model,
      messages=[
        {'role': 'system', 'content': instruction_prompt},
        {'role': 'user', 'content': f"Context:\n{''.join(results)}\n\nQuestion:\n{query}"},
      ],
      stream=True,
    )
    print('Chatbot response:')
    response_parts = []
    for chunk in stream:
      content = chunk['message'].get('content', '')
      response_parts.append(content)
      print(content, end='', flush=True)
    print()
    response = ''.join(response_parts).strip()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(conversation_history_file, "a", encoding="utf-8") as history:
      history.write(f"[{timestamp}] You: {query}\n")
      history.write(f"[{timestamp}] Assistant: {response}\n\n")
