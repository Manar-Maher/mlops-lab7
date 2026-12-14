import chromadb
from chromadb.utils import embedding_functions

db = chromadb.PersistentClient(path="db_simple")
embedder = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
policy = db.get_or_create_collection(name="policy", embedding_function=embedder)

file = open("docs/company_policy.txt", "r")
lines = file.readlines()
file.close()

facts = []
numbers = []
for line in lines:
    line = line.strip()
    if line != "":
        numbers.append("fact" + str(len(facts)))
        facts.append(line)

policy.add(documents=facts, ids=numbers)

print("Saved", len(facts), "facts")
