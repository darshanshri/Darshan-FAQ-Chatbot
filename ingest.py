from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer

PDF_PATH = "data/Faq.pdf"
INDEX_DIR = "faiss_index"

# Load the PDF
loader = PyPDFLoader(PDF_PATH)
pages = loader.load()

# Split into chunks
splitter = CharacterTextSplitter(chunk_size=700, chunk_overlap=100)
chunks = splitter.split_documents(pages)

# HuggingFace embedding model
embed_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

class HFEmbeddings:
    def __init__(self, model):
        self.model = model

    def embed_documents(self, texts):
        return [v.tolist() for v in self.model.encode(texts, show_progress_bar=True)]

    def embed_query(self, text):
        return self.model.encode([text])[0].tolist()

    def __call__(self, text):
        return self.embed_query(text)

hf = HFEmbeddings(embed_model)

# Save FAISS index
db = FAISS.from_texts([c.page_content for c in chunks], hf, metadatas=[c.metadata for c in chunks])
db.save_local(INDEX_DIR)
print("✅ Index saved to", INDEX_DIR)
