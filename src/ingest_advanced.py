import chromadb
from chromadb.utils import embedding_functions
import requests
import uuid

db = chromadb.PersistentClient(path="db_advanced")
embedder = embedding_functions.OllamaEmbeddingFunction(
    model_name="nomic-embed-text",
    url="http://localhost:11434/api/embeddings"
)
book = db.get_or_create_collection(name="frankenstein", embedding_function=embedder)

download = requests.get("https://www.gutenberg.org/cache/epub/84/pg84.txt")
text = download.text

paragraphs = []
for part in text.replace("\r", "").split("\n\n"):
    if len(part) > 50:
        paragraphs.append(part)

for start in range(0, len(paragraphs), 50):
    group = paragraphs[start:start + 50]
    numbers = []
    for paragraph in group:
        numbers.append(str(uuid.uuid4()))
    book.add(documents=group, ids=numbers)
    print("Saved", start + len(group), "of", len(paragraphs))
