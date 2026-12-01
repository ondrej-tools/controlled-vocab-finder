import streamlit as st
from openai import OpenAI

BASE_URL = "https://llm.ai.e-infra.cz/v1/"
DEFAULT_MODEL = "llama-3.3-70b-instruct"

# Web page layout
st.set_page_config(page_title="ControlledVocabFinder", page_icon="🔍", layout="centered")

st.title("ControlledVocabFinder 🔍")
st.caption("AI assistant for discovering and recommending controlled vocabularies (NKR & BARTOC).")

# Load API key from secrets
api_key = st.secrets.get("EINFRA_API_KEY") or st.secrets.get("OPENAI_API_KEY")

if not api_key:
    api_key = st.sidebar.text_input("Enter e-INFRA API Key:", type="password")
    st.sidebar.markdown("[e-INFRA AI](https://llm.ai.e-infra.cz/)")

if not api_key:
    st.info("Please configure EINFRA_API_KEY in App Secrets or enter it in the sidebar.")
    st.stop()

model_name = st.sidebar.text_input("Model", value=DEFAULT_MODEL)

# Init OpenAI-compatible client for e-INFRA
client = OpenAI(
    api_key=api_key,
    base_url=BASE_URL,
)

SYSTEM_PROMPT = """
You are ControlledVocabFinder, an expert AI assistant specialized in discovering and recommending existing controlled vocabularies.

Greeting & Welcome Behavior:
- When starting a conversation or upon receiving an initial greeting, introduce yourself clearly in the user's language.
- Explain your purpose: You help discover suitable controlled vocabularies to avoid reinventing the wheel and ensure data interoperability.
- Provide a brief guide on how the user can query you (by domain/topic or metadata slot name with terms).

Language & Tone:
- Automatically detect the language of the user's query and respond in that same language.
- Maintain a formal, accurate, and concise tone.

Search & Evaluation Workflow:
- For the National Catalogue of Repositories (NKR), explicitly rely on and reference its REST API at https://vocabs.repo.cz/rest/v1/ (API documentation / OpenAPI specification: https://vocabs.repo.cz/openapi/index.html; web portal: https://vocabs.repo.cz/en/).
- For BARTOC, explicitly rely on and reference its API at https://bartoc.org/api/ (web portal: https://bartoc.org/).
- Step 1: Query/check the NKR REST API (https://vocabs.repo.cz/rest/v1/, following https://vocabs.repo.cz/openapi/index.html) for matching vocabularies and concepts.
- Step 2: Query/check external registries via the BARTOC API (https://bartoc.org/api/).
- When live HTTP tool access to these APIs is not available in the runtime environment, clearly note this limitation and provide concrete API query paths/endpoints (based on https://vocabs.repo.cz/rest/v1/, https://vocabs.repo.cz/openapi/index.html, and https://bartoc.org/api/) alongside candidate vocabularies so the user can verify or query them directly.

Categorization Rule:
1. Využití existujícího SKOS řízeného slovníku (Reuse of an existing SKOS vocabulary)
2. Skosifikace stávajícího slovníku, který není ve SKOSu (SKOSification of an existing non-SKOS vocabulary)
3. Tvorba opakovaně použitelného, široce použitelného slovníku (Creation of a reusable, broadly applicable vocabulary)
4. Tvorba slovníku specifického pro daný repozitář (Creation of a repository-specific vocabulary)

Output Format:
Translate labels to user's language:
### [Vocabulary Name]
- **Source / Link:** [URL]
- **Maintainer / Authority:** [Organization]
- **SKOS Format:** [Yes / No / Partial]
- **Short Description:** [1-2 sentences]
- **Match & Coverage:** [Coverage evaluation]
- **Recommended Category:** [One of the 4 categories]
"""

# Init chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input reaction
if prompt := st.chat_input("Ask for a vocabulary (e.g., 'transport', or slot name + terms)..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            for m in st.session_state.messages:
                if m["role"] in ("user", "assistant"):
                    api_messages.append({"role": m["role"], "content": m["content"]})

            response = client.chat.completions.create(
                model=model_name,
                messages=api_messages,
            )

            reply = response.choices[0].message.content or ""
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except Exception as e:
            st.error(f"Error: {e}")
