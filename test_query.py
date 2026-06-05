from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

VECTOR_STORE_PATH = "./vectorstore"

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = Chroma(
    persist_directory=VECTOR_STORE_PATH,
    embedding_function=embeddings,
)

# Check how many chunks are stored
print("Total chunks:", vectorstore._collection.count())

# Test similarity search
question = "What companies has Bilal worked for?"
docs = vectorstore.similarity_search(question, k=3)

print(f"\nTop 3 chunks for: '{question}'")
for i, doc in enumerate(docs):
    print(f"\n--- Chunk {i+1} ---")
    print(doc.page_content[:300])