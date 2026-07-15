import os
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

# Configurations matching your ingestion settings
VECTORS_DIR = "./vectors"
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen2.5:7b-instruct"

st.set_page_config(page_title="AI Fault Triage Playbook", page_icon="⚙️", layout="wide")
st.title("⚙️ Interactive Industrial Fault Triage Playbook")
st.markdown("### Multi-Namespace Diagnostic System |   Punching Machine")
st.divider()

# Maintain distinct state history for conversation tracking
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "running_context" not in st.session_state:
    st.session_state.running_context = ""

# Status Panel UI
st.sidebar.header("Active Namespaces")
st.sidebar.success("✓ Layer 1: CAD Wiring\n\n✓ Layer 2: PLC Ladder\n\n✓ Layer 3: Cross-Ref (.XLSX)\n\n✓ Layer 4: HMI Displays\n\n✓ Layer 5: Servo Parameters")

if st.sidebar.button("Reset Diagnostic Session"):
    st.session_state.chat_history = []
    st.session_state.running_context = ""
    st.rerun()

# Caching loading routines to keep the UI snappy
@st.cache_resource
def load_all_five_namespaces():
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    
    # Explicitly pull each isolated index from its respective folder layer
    cad = FAISS.load_local(os.path.join(VECTORS_DIR, "cad_schematics"), embeddings, allow_dangerous_deserialization=True)
    ladder = FAISS.load_local(os.path.join(VECTORS_DIR, "plc_ladder"), embeddings, allow_dangerous_deserialization=True)
    xref = FAISS.load_local(os.path.join(VECTORS_DIR, "plc_cross_reference"), embeddings, allow_dangerous_deserialization=True)
    got = FAISS.load_local(os.path.join(VECTORS_DIR, "hmi_got_screens"), embeddings, allow_dangerous_deserialization=True)
    servo = FAISS.load_local(os.path.join(VECTORS_DIR, "servo_parameters"), embeddings, allow_dangerous_deserialization=True)
    
    llm = OllamaLLM(model=LLM_MODEL, temperature=0.1)
    return cad, ladder, xref, got, servo, llm

# Initialize the full system
cad_db, ladder_db, xref_db, got_db, servo_db, llm = load_all_five_namespaces()

# Render previous dialogue strings
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User Interaction Processing Loop
if technician_input := st.chat_input("Describe the machine fault indicator or current field symptom..."):
    with st.chat_message("user"):
        st.markdown(technician_input)
    st.session_state.chat_history.append({"role": "user", "content": technician_input})
    
    with st.spinner("Executing parallel multi-namespace cross-referencing..."):
        try:
            # Query every vector compartment concurrently
            cad_docs = cad_db.as_retriever(search_kwargs={"k": 3}).invoke(technician_input)
            ladder_docs = ladder_db.as_retriever(search_kwargs={"k": 3}).invoke(technician_input)
            xref_docs = xref_db.as_retriever(search_kwargs={"k": 4}).invoke(technician_input)
            got_docs = got_db.as_retriever(search_kwargs={"k": 3}).invoke(technician_input)
            servo_docs = servo_db.as_retriever(search_kwargs={"k": 3}).invoke(technician_input)
            
            # Formulate clear boundaries for context streams
            fresh_context = ""
            for d in cad_docs:
                fresh_context += f"[CAD WIRING - Page {d.metadata.get('page_number')}]: {d.page_content}\n"
            for d in ladder_docs:
                fresh_context += f"[LADDER LOGIC - Page {d.metadata.get('page_number')}]: {d.page_content}\n"
            for d in xref_docs:
                fresh_context += f"[XLS CROSS-REF]: {d.page_content}\n"
            for d in got_docs:
                fresh_context += f"[HMI SCREEN - Page {d.metadata.get('page_number')}]: {d.page_content}\n"
            for d in servo_docs:
                fresh_context += f"[SERVO PARAMETER - Page {d.metadata.get('page_number')}]: {d.page_content}\n"
                
            st.session_state.running_context += "\n\n" + fresh_context
            
            system_prompt = (
                "You are a deterministic, high-precision industrial fault triage expert middleware application "
                "for the   Punching Machine.\n\n"
                "CRITICAL INSTRUCTIONS:\n"
                "1. STRICT TRUTH ONLY: Base your troubleshooting steps EXCLUSIVELY on the literal addresses, bits, "
                "registers, and text provided in the 5-Layer Knowledge Base context below.\n"
                "2. NO EXTERNAL INFERENCES: Do not assume, guess, or extrapolate any hardware brands (e.g., SMC), "
                "operating manuals, or physical layout pages unless explicitly listed in the text chunk.\n"
                "3. ABSOLUTE BAN ON PAGE HALLUCINATIONS: Do not mention any documentation page numbers (e.g., 'page 56', "
                "'page 111') unless that exact page number is explicitly stated inside the source metadata brackets.\n"
                "4. ARCHITECTURAL SANITY: Remember that in the Mitsubishi MELSEC architecture, 'X' prefixes represent "
                "strictly physical inputs (sensors/switches) and 'Y' prefixes represent strictly physical outputs (solenoids).\n\n"
                "THE 5-LAYER INTEGRATION KNOWLEDGE BASE CONTEXT:\n{kb_context}\n\n"
                "CONVERSATION RUNTIME TIMELINE:\n{history}\n\n"
                "Technician Input/Fault Query: {input}\n\n"
                "Expert System Actionable Directive (List physical inputs to check, software bits involved, and outputs to monitor):"
            )
            
            hist_str = ""
            for m in st.session_state.chat_history[:-1]:
                hist_str += f"{m['role'].upper()}: {m['content']}\n"
                
            prompt_template = ChatPromptTemplate.from_template(system_prompt)
            formatted_prompt = prompt_template.format(
                kb_context=st.session_state.running_context,
                history=hist_str,
                input=technician_input
            )
            
            response = llm.invoke(formatted_prompt)
            
            with st.chat_message("assistant"):
                st.markdown(response)
            st.session_state.chat_history.append({"role": "assistant", "content": response})
            
        except Exception as e:
            st.error(f"Operational system fault: {e}")