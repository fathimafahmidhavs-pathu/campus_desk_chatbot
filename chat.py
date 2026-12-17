from functools import lru_cache
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings


BASE_DIR = Path(__file__).resolve().parent

PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful college assistant.
Answer ONLY using the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}
"""
)


@lru_cache(maxsize=1)
def get_chat_components() -> tuple[Any, Any]:
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma(
        persist_directory=str(BASE_DIR / "chroma_db"),
        embedding_function=embeddings,
    )
    retriever = db.as_retriever(search_kwargs={"k": 4})
    llm = ChatOllama(model="llama3.2", temperature=0)
    chain = PROMPT | llm | StrOutputParser()
    return retriever, chain


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.post("/api/chat")
    def chat() -> tuple[Any, int] | Any:
        if not request.is_json:
            return jsonify(error="Send a JSON body with a message."), 415

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="The request body must be a JSON object."), 400

        message = payload.get("message")
        if not isinstance(message, str) or not message.strip():
            return jsonify(error="Please enter a message before sending."), 400
        if len(message) > 2000:
            return jsonify(error="Messages must be 2,000 characters or fewer."), 400

        question = message.strip()
        retriever, chain = get_chat_components()
        documents = retriever.invoke(question)
        context = "\n\n".join(document.page_content for document in documents)
        answer = chain.invoke({"context": context, "question": question})

        sources = []
        seen_sources: set[tuple[str, Any]] = set()
        for document in documents:
            source = document.metadata.get("source", "Unknown source")
            page = document.metadata.get("page")
            source_key = (source, page)
            if source_key not in seen_sources:
                sources.append({"source": source, "page": page})
                seen_sources.add(source_key)

        return jsonify(answer=answer, sources=sources)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=False)
