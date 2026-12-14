import os
import re
import asyncio
from typing import Sequence
from pathlib import Path
from bs4 import BeautifulSoup
from langchain_community.document_loaders import AsyncHtmlLoader
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llm_factory import get_embeddings_model, load_env

ENV = load_env()

# Elementi che non contengono testo utile: codice, stili, media e "cornice" della pagina.
_NOISE_TAGS = ["script", "style", "noscript", "template", "iframe", "svg", "img",
               "link", "meta", "nav", "header", "footer", "aside", "form"]
# Parti di MediaWiki/WikiVoyage che non sono contenuto: link [modifica], note, box di navigazione, sommario.
_NOISE_SELECTORS = [".mw-editsection", ".reference", ".references", ".navbox", ".noprint",
                    ".mw-jump-link", "#toc", ".toc", ".catlinks", ".printfooter"]
# Elementi dopo i quali andare a capo nel testo estratto.
_BLOCK_TAGS = ["p", "div", "section", "li", "dt", "dd", "tr", "br", "table",
               "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre"]


def html_to_text(html: str) -> str:
    """Turn a WikiVoyage HTML page into plain text: no tags, JavaScript, CSS or site menus."""
    soup = BeautifulSoup(html, "lxml")
    # Se c'è, partiamo dal corpo dell'articolo (#mw-content-text) e ignoriamo il resto della pagina.
    root = soup.select_one("#mw-content-text") or soup.body or soup
    for tag in root.find_all(_NOISE_TAGS):
        tag.decompose()
    for node in root.select(", ".join(_NOISE_SELECTORS)):
        node.decompose()
    # A capo solo dopo i blocchi (paragrafi, titoli, voci di elenco), così i link dentro una
    # frase non la spezzano; poi togliamo spazi e righe vuote in eccesso.
    for block in root.find_all(_BLOCK_TAGS):
        block.append("\n")
    text = root.get_text()
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)

def get_vectorstore_path() -> str:
    """Return the path to the persistent vector store for the embedding provider."""
    # We use a path inside ch11 directory
    base_dir = Path(__file__).parent / "vectorstore_db"
    provider_dir = base_dir / ENV.embedding_provider
    return str(provider_dir)

async def build_vectorstore(destinations: Sequence[str]) -> Chroma:
    """Download WikiVoyage pages and create a persistent Chroma vector store."""
    persist_dir = get_vectorstore_path()
    
    # Check if we already have it
    if os.path.exists(persist_dir) and any(os.scandir(persist_dir)):
        print(f"✅ Loading existing vector store from {persist_dir}")
        return Chroma(
            persist_directory=persist_dir, 
            embedding_function=get_embeddings_model()
        )

    print(f"📂 Vector store not found at {persist_dir}. Building new one...")
    urls = [f"https://en.wikivoyage.org/wiki/{slug}" for slug in destinations]
    loader = AsyncHtmlLoader(urls)
    print("🌐 Downloading destination pages ...")
    docs = await loader.aload()

    # Pulizia: dall'HTML grezzo teniamo solo il testo dell'articolo, prima del chunking.
    # Così negli embedding non finiscono tag, JavaScript, CSS e menu del sito.
    for doc in docs:
        doc.page_content = html_to_text(doc.page_content)
    docs = [d for d in docs if d.page_content]  # scarta le pagine rimaste vuote

    splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=128)
    chunks = sum([splitter.split_documents([d]) for d in docs], [])

    print(f"📐 Embedding {len(chunks)} chunks ...")
    from tqdm import tqdm
    
    batch_size = 100
    # Initialize the vector store with the first batch
    vectordb_client = Chroma.from_documents(
        chunks[:batch_size], 
        embedding=get_embeddings_model(),
        persist_directory=persist_dir
    )
    
    # Add the remaining batches with a progress bar
    if len(chunks) > batch_size:
        for i in tqdm(range(batch_size, len(chunks), batch_size), desc="Saving to Chroma"):
            batch = chunks[i : i + batch_size]
            vectordb_client.add_documents(batch)
    
    print("💾 Vector store saved to disk.")
    print("Vector store ready.\n")
    return vectordb_client

# Singleton pattern (build once per session)
_ti_vectorstore_client: Chroma | None = None

def get_travel_info_vectorstore(destinations: Sequence[str]) -> Chroma:
    """Trigger the creation of the vectorstore or load it if it already exists."""
    global _ti_vectorstore_client
    if _ti_vectorstore_client is None:
        _ti_vectorstore_client = asyncio.run(build_vectorstore(destinations))
    return _ti_vectorstore_client
