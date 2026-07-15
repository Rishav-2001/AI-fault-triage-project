import os
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

# System Configurations
VECTOR_DB_DIR = "./vectors"
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen2.5:7b-instruct"

def run_diagnostic_query(user_query):
    # 1. Initialize local model layers
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    llm = OllamaLLM(model=LLM_MODEL, temperature=0.1)  # Low temp for deterministic logic
    
    # 2. Load the compiled local FAISS vector space
    if not os.path.exists(VECTOR_DB_DIR):
        print("[!] Local vector database index missing. Run ingestion first.")
        return
    
    db = FAISS.load_local(VECTOR_DB_DIR, embeddings, allow_dangerous_deserialization=True)
    retriever = db.as_retriever(search_kwargs={"k": 12}) # Pulls top 5 relevant context blocks
    
    # 3. Establish strict context constraints for engineering triage
    system_prompt = (
        "You are an expert industrial automation diagnostic assistant specializing in PLC control systems.\n"
        "Use the provided schematic and manual context snippets below to answer the user's technical query.\n"
        "If the solution cannot be definitively derived from the context, state exactly what information is missing.\n"
        "Focus heavily on specific Mitsubishi PLC I/O mapping references (X/Y addresses), terminal strips, and structural components.\n\n"
        "Context:\n{context}\n\n"
        "Human Query: {input}\n\n"
        "Diagnostic Assistant Response:"
    )
    
    prompt_template = ChatPromptTemplate.from_template(system_prompt)
    
    print(f"\n[*] Processing operational triage for query: '{user_query}'...")
    
    # 4. Retrieve relevant snippets from the local vector database
    retrieved_docs = retriever.invoke(user_query)
    
    # Format the pulled blocks into a clean cohesive string block
    context_string = "\n---\n".join([doc.page_content for doc in retrieved_docs])
    
    # 5. Format prompt message manually and pass to local model
    formatted_prompt = prompt_template.format(input=user_query, context=context_string)
    response = llm.invoke(formatted_prompt)
    
    print("\n=================== LOCAL DIAGNOSTIC REPORT ===================")
    print(response)
    print("===============================================================")

if __name__ == "__main__":
    # Test case matching the symmetrical mechanical components criteria
    test_query = "List all Mitsubishi PLC input (X) and output (Y) addresses associated with the LH and RH Ejector Cylinders."
    run_diagnostic_query(test_query)