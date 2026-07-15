import os
import time
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

DATA_DIR = "./data"
VECTORS_DIR = "./vectors"
EMBEDDING_MODEL = "nomic-embed-text"

def build_vector_store(chunks, embeddings, path, batch_size=25, sleep_time=0.5):
    db = None
    total_chunks = len(chunks)
    num_batches = (total_chunks + batch_size - 1) // batch_size
    for i in range(0, total_chunks, batch_size):
        batch_chunks = chunks[i : i + batch_size]
        print(f"    -> Processing batch {(i // batch_size) + 1} of {num_batches} ({len(batch_chunks)} chunks)...")
        if db is None:
            db = FAISS.from_documents(batch_chunks, embeddings)
        else:
            db.add_documents(batch_chunks)
        time.sleep(sleep_time)
    if db is not None:
        db.save_local(path)

def run_pipeline():
    # Initialize your local embedding engine
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    
    # Ensure root directories exist
    os.makedirs(VECTORS_DIR, exist_ok=True)
    
    # List out all contents inside the data folder
    all_files = os.listdir(DATA_DIR)
    print(f"[*] Found {len(all_files)} files in '{DATA_DIR}'. Starting multi-layer compilation...\n")

    # -------------------------------------------------------------------------
    # LAYER 1: CAD ELECTRICAL SCHEMATICS & WIRING LAYOUTS
    # -------------------------------------------------------------------------
    print("[*] Compiling LAYER 1: CAD Electrical Diagrams...")
    cad_files = [f for f in all_files if f.startswith("1_") and f.endswith(".pdf")]
    cad_docs = []
    for f in cad_files:
        path = os.path.join(DATA_DIR, f)
        loader = PyMuPDFLoader(path)
        loaded = loader.load()
        for d in loaded:
            d.metadata["source_file"] = f
            d.metadata["page_number"] = d.metadata.get("page", 0) + 1
        cad_docs.extend(loaded)
        
    if cad_docs:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = splitter.split_documents(cad_docs)
        print(f"[*] Total Layer 1 chunks generated: {len(chunks)}. Initializing batched embedding loop...")
        build_vector_store(chunks, embeddings, os.path.join(VECTORS_DIR, "cad_schematics"))
        print(f"[+] SUCCESS: Layer 1 indexed ({len(chunks)} chunks from {len(cad_files)} files).\n")

    # -------------------------------------------------------------------------
    # LAYER 2: PLC LADDER LOGIC & INTEGRATED CODE SOFTWARE LAYERS (BATCHED)
    # -------------------------------------------------------------------------
    print("\n[*] Compiling LAYER 2: PLC Software & Memory Layers...")
    ladder_files = [f for f in all_files if f.startswith("2_") and f.endswith(".pdf")]
    ladder_docs = []
    for f in ladder_files:
        path = os.path.join(DATA_DIR, f)
        loader = PyMuPDFLoader(path)
        loaded = loader.load()
        for d in loaded:
            d.metadata["source_file"] = f
            d.metadata["page_number"] = d.metadata.get("page", 0) + 1
        ladder_docs.extend(loaded)
        
    if ladder_docs:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150, separators=["\n\n", "Rung", "RUNG", "\n"])
        chunks = splitter.split_documents(ladder_docs)
        
        print(f"[*] Total Layer 2 chunks generated: {len(chunks)}. Initializing batched embedding loop...")
        build_vector_store(chunks, embeddings, os.path.join(VECTORS_DIR, "plc_ladder"))
        print(f"[+] SUCCESS: Layer 2 fully indexed safely via batched pipelines.\n")
        
    # -------------------------------------------------------------------------
    # LAYER 3: PLC EXCEL ELEMENT CROSS-REFERENCE MAP
    # -------------------------------------------------------------------------
    print("[*] Compiling LAYER 3: PLC Excel Device Map Cross-References...")
    xref_file = "3_plc_cross_reference.xlsx"
    path = os.path.join(DATA_DIR, xref_file)
    if os.path.exists(path):
        df = pd.read_excel(path)
        documents = []
        for index, row in df.iterrows():
            # Join row contents into clean, explicit textual sentences
            row_content = ", ".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)])
            doc = Document(
                page_content=row_content,
                metadata={"source_file": xref_file, "layer": "plc_cross_reference", "page_number": index + 1}
            )
            documents.append(doc)
            
        if documents:
            print(f"[*] Total Layer 3 dense row objects generated: {len(documents)}. Initializing batched embedding loop...")
            build_vector_store(documents, embeddings, os.path.join(VECTORS_DIR, "plc_cross_reference"))
            print(f"[+] SUCCESS: Layer 3 indexed ({len(documents)} dense row objects).\n")

    # -------------------------------------------------------------------------
    # LAYER 4: HMI GOT OPERATION SCREENS & TEXT ALARMS
    # -------------------------------------------------------------------------
    print("[*] Compiling LAYER 4: HMI Operator Screen Visual Layouts...")
    hmi_files = [f for f in all_files if f.startswith("4_") and f.endswith(".pdf")]
    hmi_docs = []
    for f in hmi_files:
        path = os.path.join(DATA_DIR, f)
        loader = PyMuPDFLoader(path)
        loaded = loader.load()
        for d in loaded:
            d.metadata["source_file"] = f
            d.metadata["page_number"] = d.metadata.get("page", 0) + 1
        hmi_docs.extend(loaded)
        
    if hmi_docs:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = splitter.split_documents(hmi_docs)
        print(f"[*] Total Layer 4 chunks generated: {len(chunks)}. Initializing batched embedding loop...")
        build_vector_store(chunks, embeddings, os.path.join(VECTORS_DIR, "hmi_got_screens"))
        print(f"[+] SUCCESS: Layer 4 indexed ({len(chunks)} chunks from {len(hmi_files)} files).\n")

    # -------------------------------------------------------------------------
    # LAYER 5: SERVO AMPLIFIER DRIVE TUNING CONSTANTS
    # -------------------------------------------------------------------------
    print("[*] Compiling LAYER 5: Servo Amplifier Configuration Profiles...")
    servo_files = [f for f in all_files if f.startswith("5_") and f.endswith(".pdf")]
    servo_docs = []
    for f in servo_files:
        path = os.path.join(DATA_DIR, f)
        loader = PyMuPDFLoader(path)
        loaded = loader.load()
        for d in loaded:
            d.metadata["source_file"] = f
            d.metadata["page_number"] = d.metadata.get("page", 0) + 1
        servo_docs.extend(loaded)
        
    if servo_docs:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = splitter.split_documents(servo_docs)
        print(f"[*] Total Layer 5 chunks generated: {len(chunks)}. Initializing batched embedding loop...")
        build_vector_store(chunks, embeddings, os.path.join(VECTORS_DIR, "servo_parameters"))
        print(f"[+] SUCCESS: Layer 5 indexed ({len(chunks)} chunks from {len(servo_files)} files).\n")

    print("[==>] MASTER PIPELINE COMPLETION COMPLETE: All 5 namespaces generated successfully!")

if __name__ == "__main__":
    # Temporarily comment out layers that are finished or complex to run them in isolated sets
    run_pipeline()