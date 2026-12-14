import gradio as gr
import requests
import chromadb
from chromadb.utils import embedding_functions

db = chromadb.PersistentClient(path="db_simple")
embedder = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
policy = db.get_collection(name="policy", embedding_function=embedder)


def ask_policy(question):
    found = policy.query(query_texts=[question], n_results=1)
    best_fact = found["documents"][0][0]

    prompt = "Answer the question using this information.\n"
    prompt = prompt + "Information: " + best_fact + "\n"
    prompt = prompt + "Question: " + question

    data = {"model": "qwen3:4b-instruct", "prompt": prompt, "stream": False}
    reply = requests.post("http://localhost:11434/api/generate", json=data)
    answer = reply.json().get("response", "Error")

    return answer, best_fact


page = gr.Interface(
    fn=ask_policy,
    inputs=gr.Textbox(label="Your question"),
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Context Used")],
    title="Simple RAG"
)
page.launch(server_port=8000)
