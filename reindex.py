import asyncio
from pathlib import Path
from backend.utils.pdf_processor import extract_chunks
from backend.models.vector_store import VectorStore
from backend.config import get_settings

async def reindex():
    vs = VectorStore()
    cfg = get_settings()
    for pdf_path in cfg.uploads_dir.glob("*.pdf"):
        print(f"Re-indexing {pdf_path.name}...")
        doc_info = extract_chunks(str(pdf_path))
        doc_info.filename = pdf_path.name
        n = vs.add_document(doc_info)
        print(f"Indexed {n} chunks.")

if __name__ == "__main__":
    asyncio.run(reindex())
