from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.schema import Document
from langchain_core.prompts import ChatPromptTemplate
import tempfile
import os
import re
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

# Allow Next.js to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Vector store path
VECTOR_STORE_PATH = "./vectorstore"

# Embeddings model — reused across routes
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


# ── INGEST ROUTE ──
@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    try:
        # 1. Save uploaded PDF to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        # 2. Load and extract text
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()

        # 3. Clean up whitespace
        for doc in docs:
            doc.page_content = re.sub(r'\s+', ' ', doc.page_content).strip()

        # 3. Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        chunks = splitter.split_documents(docs)

        # 4. Embed and store in Chroma (in-process)
        vectorstore = Chroma.from_documents(
            chunks,
            embeddings,
            persist_directory=VECTOR_STORE_PATH,
        )

        # Cleanup temp file
        os.unlink(tmp_path)

        return {
            "success": True,
            "message": f"Processed {len(chunks)} chunks from your PDF"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── QUERY ROUTE ──
@app.post("/query")
async def query(payload: dict):
    try:
        question = payload.get("question")
        if not question:
            raise HTTPException(status_code=400, detail="No question provided")

        # 1. Load vector store from disk
        vectorstore = Chroma(
            persist_directory=VECTOR_STORE_PATH,
            embedding_function=embeddings,
        )

        # 2. Find top 3 most relevant chunks
        relevant_docs = vectorstore.similarity_search(question, k=6)

        # 3. Build context
        context = "\n\n".join([
            f"[Chunk {i+1}]:\n{doc.page_content}"
            for i, doc in enumerate(relevant_docs)
        ])

        # 4. Build prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant that answers questions 
based strictly on the provided document context. 
If the answer is not in the context, say 
'I could not find that in the document.'

Context:
{context}"""),
            ("human", "{question}"),
        ])

        # 5. Stream response
        llm = ChatOpenAI(model="gpt-4o-mini", streaming=True)
        chain = prompt | llm

        def stream_response():
            for chunk in chain.stream({
                "context": context,
                "question": question
            }):
                yield chunk.content

        return StreamingResponse(
            stream_response(),
            media_type="text/plain"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── HEALTH CHECK ──
@app.get("/health")
async def health():
    return {"status": "ok"}