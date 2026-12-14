import gradio as gr
import requests
import chromadb
from chromadb.utils import embedding_functions

db = chromadb.PersistentClient(path="db_advanced")
embedder = embedding_functions.OllamaEmbeddingFunction(
    model_name="nomic-embed-text",
    url="http://localhost:11434/api/embeddings"
)
book = db.get_collection(name="frankenstein", embedding_function=embedder)


def ask_book(question):
    found = book.query(query_texts=[question], n_results=3)

    context = ""
    for paragraph in found["documents"][0]:
        context = context + paragraph + "\n\n"

    prompt = "Use ONLY the text below to answer.\n\n"
    prompt = prompt + context
    prompt = prompt + "Question: " + question

    data = {"model": "qwen3:4b-instruct", "prompt": prompt, "stream": False}
    reply = requests.post("http://localhost:11434/api/generate", json=data)
    answer = reply.json().get("response", "Error")

    return answer, context


page = gr.Interface(
    fn=ask_book,
    inputs=gr.Textbox(label="Your question"),
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Context Used", lines=25)],
    title="Frankenstein RAG"
)
page.launch(server_port=8001)
