"""
NexaTel Enterprise VoIP RAG Chatbot (Streamlit + FAISS + OpenAI Embeddings + DeepSeek)

Designed to run both locally (with .env) and on Streamlit Community Cloud (with st.secrets).
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from dotenv import load_dotenv
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(override=False)

# ==============================================================================
# HARDCODED 3-PAGE TELECOM / VOIP DOCUMENT
# ==============================================================================
VOIP_DOCUMENT_TITLE = "NexaTel Enterprise VoIP & SIP Trunking Operations Manual (v4.2)"

VOIP_DOCUMENT_PAGES = [
    {
        "page": 1,
        "title": "Page 1: VoIP Architecture, SIP Signaling & Media Codecs",
        "content": """NEXATEL ENTERPRISE VOIP & SIP TRUNKING OPERATIONS MANUAL (v4.2)
PAGE 1 OF 3 — ARCHITECTURE, SIP SIGNALING & MEDIA CODECS

1.1 Core Topology & Session Border Controllers (SBCs)
NexaTel operates a dual-region geo-redundant VoIP core anchored by two active-active Session Border Controllers: sbc-east.nexatel.internal (Ashburn, VA) and sbc-west.nexatel.internal (San Jose, CA). All branch offices and remote softphones register exclusively through these SBCs; direct peer-to-peer signaling bypassing the SBC is prohibited by security policy.

1.2 SIP Signaling & Call Setup Flow
Session Initiation Protocol (SIP) signaling MUST use SIP over TLS (SIPS) on TCP port 5061 for all enterprise endpoints and carrier trunks. Legacy unencrypted UDP/TCP port 5060 is restricted to isolated lab environments and legacy analog paging gateways.
A standard outbound VoIP call follows this SIP handshake:
  1. Caller sends INVITE (containing SDP media capabilities) to the SBC.
  2. SBC responds with 100 Trying to halt retransmissions.
  3. Terminating endpoint alerts the user and sends 180 Ringing.
  4. When answered, the endpoint sends 200 OK with final negotiated SDP.
  5. Caller confirms with ACK, establishing the two-way RTP audio stream.
  6. Either party terminates the call with BYE, confirmed by 200 OK.
Endpoint SIP registration intervals are fixed at 300 seconds, paired with SIP OPTIONS keepalive probes every 30 seconds to detect dead NAT bindings.

1.3 Media Transport & Supported Audio Codecs
Voice media is transported over Secure Real-time Transport Protocol (SRTP) using UDP ports 16384 to 32767. Key exchange uses DTLS-SRTP for WebRTC clients and SDES over TLS for desk phones.
Approved codecs and bandwidth budgets (including IP/UDP/RTP headers):
  - G.711 u-law / A-law: 64 kbps payload (~87.2 kbps on wire), 20 ms packetization, baseline MOS 4.4. Required for PSTN/carrier interconnect and fax/DTMF RFC 2833 fallback.
  - G.729A: 8 kbps payload (~31.2 kbps on wire), 20 ms packetization, baseline MOS 3.9. Approved only for constrained WAN links under 2 Mbps.
  - Opus: Adaptive bitrate 6 to 510 kbps (configured to 32 kbps wideband for voice), preferred codec for NexaTel desktop and mobile WebRTC softphones.""",
    },
    {
        "page": 2,
        "title": "Page 2: QoS, Network Requirements, VLANs & Redundancy",
        "content": """NEXATEL ENTERPRISE VOIP & SIP TRUNKING OPERATIONS MANUAL (v4.2)
PAGE 2 OF 3 — QOS, NETWORK REQUIREMENTS, VLANS & REDUNDANCY

2.1 Quality of Service (QoS) & DSCP Markings
To prevent voice degradation during network congestion, all enterprise switches, routers, and SD-WAN appliances must honor and preserve Differentiated Services Code Point (DSCP) markings:
  - RTP/SRTP Voice Media: EF (Expedited Forwarding, DSCP 46), placed in the strict-priority Low Latency Queue (LLQ) capped at 30% of link bandwidth.
  - SIP Signaling (TCP 5061 / UDP 5060): AF31 (DSCP 26) or CS3 (DSCP 24).
  - Best-effort data traffic must never share the EF queue.

2.2 Voice Quality SLA Targets
Network Operations monitors call quality continuously using RTCP-XR telemetry. Production VoIP links must meet these thresholds:
  - One-way latency: < 150 ms target (warning alert at 120 ms).
  - Jitter: < 30 ms (adaptive jitter buffer is tuned to 20–60 ms, hard ceiling 120 ms).
  - Packet loss: < 1.0% target (critical incident triggered at >= 1.5% sustained over 60 seconds).
  - Mean Opinion Score (MOS): >= 4.0 for G.711/Opus calls; MOS < 3.5 triggers an automated P2 ticket.

2.3 Branch Switching, Voice VLAN & Power
All IP desk phones must reside on dedicated Voice VLAN 120, separated from corporate Data VLAN 10. Switches must advertise VLAN 120 via LLDP-MED so phones auto-configure on boot. Access ports must supply PoE+ (IEEE 802.3at, up to 30W) to support color-screen executive phones and expansion modules.

2.4 Trunk Redundancy & E911 Emergency Routing
NexaTel maintains active-active SIP trunks with two Tier-1 carriers (Carrier A primary, Carrier B secondary). DNS SRV records fail over signaling to the surviving SBC or carrier within 3 seconds.
For E911 emergency calls (dialing 911 or 933 test):
  - Calls must NEVER fail over to distant central hubs without location preservation.
  - Each branch maps its subnet/switch port to an Emergency Location Identification Number (ELIN) and Emergency Response Location (ERL).
  - If the WAN is completely down, local Survivable Branch Appliances (SBAs) route 911 over a local FXO/LTE backup trunk directly to the local PSAP.""",
    },
    {
        "page": 3,
        "title": "Page 3: Troubleshooting, Security & Incident Runbook",
        "content": """NEXATEL ENTERPRISE VOIP & SIP TRUNKING OPERATIONS MANUAL (v4.2)
PAGE 3 OF 3 — TROUBLESHOOTING, SECURITY & INCIDENT RUNBOOK

3.1 Common VoIP Faults & Diagnostics
  - One-Way or No Audio: In 80% of cases, caused by asymmetric NAT or a firewall blocking RTP UDP ports 16384–32767, or by SIP ALG (Application Layer Gateway) rewriting SDP headers. Policy: SIP ALG MUST be disabled on every branch router and firewall.
  - Choppy Audio / Robotic Voice: Indicates packet loss > 1.0% or jitter exceeding the 60 ms adaptive buffer. On wireless softphones, verify Wi-Fi 802.11r fast BSS transition is enabled so roaming between APs does not drop RTP packets.
  - Acoustic Echo: Typically caused by speakerphone gain set too high on the far end or impedance mismatch on legacy analog FXO gateways; enable G.168 hardware echo cancellation on all gateways.
  - SIP Registration Failures:
      * 401 Unauthorized / 403 Forbidden: Invalid SIP digest credentials, expired certificate, or branch public IP not allowlisted on the SBC.
      * 408 Request Timeout: TCP 5061 (or UDP 5060) blocked upstream, or DNS SRV resolution failure.
      * 503 Service Unavailable: Trunk channel capacity exhausted or carrier maintenance; verify failover to secondary trunk.

3.2 VoIP Security & Toll-Fraud Prevention
  - Encryption: TLS 1.3 is mandatory for SIP signaling; SRTP is mandatory for media. Unencrypted calls are rejected with 488 Not Acceptable Here.
  - Rate Limiting & Anti-DoS: SBCs enforce a rate limit of 20 new INVITE requests per second per branch trunk and automatically block offending IPs via fail2ban for 15 minutes after 5 consecutive authentication failures.
  - Toll-Fraud Controls: International dialing is disabled by default on all user profiles. Maximum concurrent calls are capped at 120 per branch site unless NetOps approves a capacity waiver.

3.3 Incident Severity & Escalation SLAs
  - P1 (Critical): Complete site voice outage or E911 routing failure — 15-minute response SLA, 2-hour resolution target.
  - P2 (Major): Degraded call quality (MOS < 3.5) or single-carrier trunk loss — 1-hour response SLA, 4-hour resolution target.
  - P3 (Minor): Single-user phone provisioning or voicemail PIN reset — 4-hour response SLA, 1-business-day resolution target.""",
    },
]

SAMPLE_QUESTIONS = [
    "What ports and protocols are required for SIP signaling and SRTP media?",
    "How do we troubleshoot one-way audio, and what is the policy on SIP ALG?",
    "What are the QoS DSCP markings and SLA thresholds for latency, jitter, and packet loss?",
    "How are E911 emergency calls handled if a branch WAN link goes down?",
    "What is NexaTel's policy on international calling and concurrent call limits?",
    "What is the Wi-Fi password for the guest network?",  # Out-of-scope test question!
]


def get_secret(key: str) -> str:
    """Resolve API key from Streamlit secrets (Cloud) or environment/.env (local)."""
    raw = ""
    try:
        if key in st.secrets:
            raw = str(st.secrets[key])
    except Exception:
        pass
    if not raw:
        raw = os.getenv(key, "")
    return raw.strip().strip('"').strip("'")


@st.cache_resource(show_spinner="Indexing 3-page VoIP manual into FAISS...")
def build_vector_store(openai_api_key: str):
    """Chunk the hardcoded 3-page VoIP document and index it in FAISS."""
    raw_docs = [
        Document(
            page_content=p["content"],
            metadata={"source": VOIP_DOCUMENT_TITLE, "page": p["page"], "title": p["title"]},
        )
        for p in VOIP_DOCUMENT_PAGES
    ]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=openai_api_key,
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, chunks


def answer_question(vectorstore: FAISS, deepseek_api_key: str, question: str, top_k: int):
    """Retrieve top-k chunks from FAISS and generate a strictly grounded answer with DeepSeek."""
    results_with_scores = vectorstore.similarity_search_with_score(question, k=top_k)

    context_blocks = []
    for idx, (doc, _score) in enumerate(results_with_scores, start=1):
        page_num = doc.metadata.get("page", "?")
        context_blocks.append(f"[Chunk {idx} | Page {page_num}]\n{doc.page_content}")
    formatted_context = "\n\n---\n\n".join(context_blocks)

    prompt = ChatPromptTemplate.from_template(
        """You are a Telecom & VoIP Operations Assistant for NexaTel.
Answer the user's question ONLY using the provided context from the VoIP Operations Manual.

Rules:
1. Base every claim strictly on the context below. Do NOT use outside knowledge or guess.
2. Cite the page number(s) in brackets (e.g., [Page 1], [Page 2]) for the facts you state.
3. If the answer is not present in the context, reply exactly:
   "I cannot find this information in the provided VoIP Operations Manual."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""
    )

    llm = ChatDeepSeek(
        model="deepseek-chat",
        temperature=0.0,
        max_tokens=700,
        api_key=deepseek_api_key,
    )
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": formatted_context, "question": question})
    return answer, results_with_scores


def main():
    st.set_page_config(
        page_title="NexaTel VoIP RAG Assistant",
        page_icon="📞",
        layout="wide",
    )

    st.title("📞 NexaTel Telecom / VoIP RAG Chatbot")
    st.caption(
        "Powered by OpenAI `text-embedding-3-small` + `FAISS` + DeepSeek `deepseek-chat` | "
        "Grounded in a 3-page Enterprise VoIP Operations Manual"
    )

    openai_key = get_secret("OPENAI_API_KEY")
    deepseek_key = get_secret("DEEPSEEK_API_KEY")

    # Sidebar configuration & status
    with st.sidebar:
        st.header("⚙️ Configuration")
        st.markdown("**Domain:** Telecom → VoIP")
        st.markdown("**Embeddings:** `text-embedding-3-small`")
        st.markdown("**LLM:** `deepseek-chat`")
        st.markdown("**Vector DB:** `FAISS` (in-memory)")

        st.divider()
        st.subheader("🔑 API Key Status")
        st.write("OpenAI Key:", "✅ Loaded" if openai_key else "❌ Missing")
        st.write("DeepSeek Key:", "✅ Loaded" if deepseek_key else "❌ Missing")

        with st.expander("Override API keys (optional)"):
            oai_override = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
            ds_override = st.text_input("DeepSeek API Key", type="password", placeholder="sk-...")
            if oai_override.strip():
                openai_key = oai_override.strip()
            if ds_override.strip():
                deepseek_key = ds_override.strip()

        if not openai_key or not deepseek_key:
            st.error(
                "Missing API keys! Add `OPENAI_API_KEY` and `DEEPSEEK_API_KEY` "
                "to `.env` (local) or Streamlit Cloud **App Settings → Secrets**."
            )
            st.stop()

        st.divider()
        top_k = st.slider("Retrieved Chunks (k)", min_value=1, max_value=8, value=4)

        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Build/load cached FAISS index with clear error reporting
    try:
        vectorstore, chunks = build_vector_store(openai_key)
    except Exception as exc:
        st.error(
            f"Failed to build FAISS index with OpenAI `text-embedding-3-small`: "
            f"**{type(exc).__name__}**: {exc}\n\n"
            "Check that `OPENAI_API_KEY` in Streamlit Cloud **App Settings → Secrets** "
            "is valid, has no extra spaces/quotes, and has active billing/quota."
        )
        st.stop()

    with st.sidebar:
        st.divider()
        st.subheader("📚 Index Stats")
        st.write(f"Pages indexed: **{len(VOIP_DOCUMENT_PAGES)}**")
        st.write(f"Total chunks: **{len(chunks)}**")

    tab_chat, tab_doc = st.tabs(["💬 VoIP RAG Chatbot", "📄 Document Viewer (Verify Grounding)"])

    # --------------------------------------------------------------------------
    # TAB 1: CHATBOT
    # --------------------------------------------------------------------------
    with tab_chat:
        if "messages" not in st.session_state:
            st.session_state.messages = []

        with st.expander("💡 Try sample VoIP questions (click to ask)", expanded=len(st.session_state.messages) == 0):
            cols = st.columns(2)
            for idx, q in enumerate(SAMPLE_QUESTIONS):
                if cols[idx % 2].button(q, key=f"sample_{idx}", use_container_width=True):
                    st.session_state.pending_question = q

        # Render existing chat history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    with st.expander("🔍 Verify Grounding: Retrieved Chunks"):
                        for src in msg["sources"]:
                            st.markdown(
                                f"**Page {src['page']}** (FAISS L2 distance: `{src['score']:.4f}`)"
                            )
                            st.code(src["text"], language="text")

        # Accept input from either chat box or sample button
        user_input = st.chat_input("Ask a question about NexaTel VoIP architecture, QoS, or troubleshooting...")
        prompt_text = st.session_state.pop("pending_question", None) or user_input

        if prompt_text:
            st.session_state.messages.append({"role": "user", "content": prompt_text})
            with st.chat_message("user"):
                st.markdown(prompt_text)

            with st.chat_message("assistant"):
                with st.spinner("Searching FAISS index and querying deepseek-chat..."):
                    answer, results_with_scores = answer_question(
                        vectorstore=vectorstore,
                        deepseek_api_key=deepseek_key,
                        question=prompt_text,
                        top_k=top_k,
                    )
                st.markdown(answer)

                sources_payload = []
                with st.expander("🔍 Verify Grounding: Retrieved Chunks"):
                    for doc, score in results_with_scores:
                        page_num = doc.metadata.get("page", "?")
                        st.markdown(f"**Page {page_num}** (FAISS L2 distance: `{score:.4f}`)")
                        st.code(doc.page_content, language="text")
                        sources_payload.append(
                            {"page": page_num, "score": float(score), "text": doc.page_content}
                        )

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources_payload}
            )

    # --------------------------------------------------------------------------
    # TAB 2: DOCUMENT VIEWER
    # --------------------------------------------------------------------------
    with tab_doc:
        st.subheader(VOIP_DOCUMENT_TITLE)
        st.info(
            "Use this viewer to inspect the exact 3-page source document indexed in FAISS "
            "and verify that every chatbot answer is strictly grounded in the text."
        )

        col_filter, col_search = st.columns([1, 2])
        with col_filter:
            page_choice = st.selectbox(
                "Select Page",
                ["All Pages", "Page 1", "Page 2", "Page 3"],
            )
        with col_search:
            search_term = st.text_input("Filter/Search keyword in document", placeholder="e.g. 5061, DSCP, SIP ALG, E911")

        for p in VOIP_DOCUMENT_PAGES:
            label = f"Page {p['page']}"
            if page_choice != "All Pages" and page_choice != label:
                continue
            if search_term.strip() and search_term.lower() not in p["content"].lower():
                continue

            with st.container(border=True):
                st.markdown(f"### {p['title']}")
                st.text(p["content"])


if __name__ == "__main__":
    main()
