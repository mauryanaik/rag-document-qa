from pathlib import Path
from pypdf import PdfReader


def load_file(path):
    """Read one .pdf, .txt or .md file and return {"doc_id": filename, "text": text}, or None."""
    path = Path(path)
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            reader = PdfReader(path)
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        elif suffix in (".txt", ".md"):
            text = path.read_text(encoding="utf-8", errors="ignore")
        else:
            print(f"WARNING: unsupported file format for {path.name}")
            return None
    except Exception as e:
        print(f"WARNING: could not read {path.name}: {e}")
        return None

    if text.strip():
        return {"doc_id": path.name, "text": text}
    else:
        print(f"WARNING: no text found in {path.name} (scanned PDF?)")
        return None


def load_documents(data_dir="data"):
    """Read every PDF/txt/md file in data_dir and return a list of documents."""
    docs = []
    for path in sorted(Path(data_dir).iterdir()):
        suffix = path.suffix.lower()
        if suffix not in (".pdf", ".txt", ".md"):
            continue  # skip anything else (like .DS_Store)

        doc = load_file(path)
        if doc is not None:
            docs.append(doc)
    return docs
