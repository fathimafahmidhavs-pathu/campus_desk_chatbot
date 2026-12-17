import os, time
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

start = time.time()

# STEP 1: Read every page of every PDF
docs = []
for file in os.listdir("pdfs"):
    if file.endswith(".pdf"):
        for i, page in enumerate(PdfReader(f"pdfs/{file}").pages):
            docs.append(Document(page_content=page.extract_text() or "",
                                 metadata={"source": file, "page": i + 1}))
print("Pages loaded:", len(docs))

# STEP 2: Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
print("Chunks:", len(chunks))

# STEP 3: Embed and save in small batches
embeddings = OllamaEmbeddings(model="nomic-embed-text")
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

batch_size = 50
for i in range(0, len(chunks), batch_size):
    db.add_documents(chunks[i:i + batch_size])
    print(f"Saved {min(i + batch_size, len(chunks))} / {len(chunks)} chunks")

print(f"Done in {time.time() - start:.0f} seconds")



