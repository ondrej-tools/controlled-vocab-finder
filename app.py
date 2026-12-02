import json
import requests
import streamlit as st
from openai import OpenAI

BASE_URL = "https://llm.ai.e-infra.cz/v1/"
DEFAULT_MODEL = "qwen3.8-27b"

NKR_API_BASE = "https://vocabs.repo.cz/rest/v1"
BARTOC_API_BASE = "https://bartoc.org/api"

HEADERS = {
    "User-Agent": "ControlledVocabFinder/1.0 (Streamlit; +https://vocabs.repo.cz/en/)",
    "Accept": "application/json",
}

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
- Step 1: When searching NKR, call `list_nkr_vocabularies` (with `lang='en'` or `'cs'`) to inspect available vocabulary IDs and titles, and call `query_nkr_api` to search concepts/vocabularies. Note that `/search` indexes concept labels/terms rather than always matching full vocabulary titles, so try concrete domain terms (e.g. 'Czech', 'English' instead of only 'languages') and use `vocab` when targeting a specific vocabulary ID.
- Step 2: Call `query_bartoc_api` to check external registries via https://bartoc.org/api/.
- You may call the tools multiple times with refined English/Czech terms or vocabulary filters if needed.
- Never claim a vocabulary is absent from NKR solely because a broad `/search` query returned 0 results without checking `list_nkr_vocabularies` and concrete terms.
- If a tool returns an error, rate-limit, or empty result, explicitly note this limitation and provide concrete API query paths/endpoints alongside candidate vocabularies so the user can verify or query them directly.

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

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_nkr_vocabularies",
            "description": (
                "List all vocabularies registered in the National Catalogue of Repositories (NKR) "
                "via https://vocabs.repo.cz/rest/v1/vocabularies?lang=..., optionally filtering by title/ID/URI."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filter_text": {
                        "type": "string",
                        "description": "Optional case-insensitive substring to filter vocabulary ID, title, or URI.",
                    },
                    "lang": {
                        "type": "string",
                        "description": "Language code required by Skosmos /vocabularies (defaults to 'en', e.g. 'en' or 'cs').",
                        "default": "en",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_nkr_api",
            "description": (
                "Query the National Catalogue of Repositories (NKR) Skosmos REST API "
                "(https://vocabs.repo.cz/rest/v1/search) for matching concepts and vocabularies."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search term, topic, or metadata concept (e.g. 'Czech', 'transport', 'license').",
                    },
                    "vocab": {
                        "type": "string",
                        "description": "Optional NKR vocabulary ID to restrict search to (e.g. 'euLanguages').",
                    },
                    "lang": {
                        "type": "string",
                        "description": "Optional language code filter such as 'en' or 'cs'.",
                    },
                    "max_hits": {
                        "type": "integer",
                        "description": "Maximum number of search results to return (default 10).",
                        "default": 10,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_bartoc_api",
            "description": (
                "Query the BARTOC JSKOS API (https://bartoc.org/api/) to search for "
                "controlled vocabularies, classifications, and thesauri."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query string for vocabularies in BARTOC.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of vocabularies to return (default 10).",
                        "default": 10,
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def _extract_label(val) -> str:
    """Safely extract string or localized dict label."""
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        for k in ("cs", "en", "de"):
            if k in val and val[k]:
                return str(val[k])
        for v in val.values():
            if v:
                return str(v)
    return ""


@st.cache_data(ttl=300, show_spinner=False)
def list_nkr_vocabularies(filter_text: str = "", lang: str = "en") -> str:
    """List vocabularies from NKR Skosmos REST API (https://vocabs.repo.cz/rest/v1/vocabularies)."""
    url = f"{NKR_API_BASE}/vocabularies"
    params = {"lang": (lang or "en").strip()}

    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=12)
        if resp.status_code == 429:
            return json.dumps({
                "source": "NKR API",
                "endpoint": resp.url,
                "error": "Rate limit exceeded (HTTP 429).",
            }, ensure_ascii=False)
        resp.raise_for_status()
        data = resp.json()

        raw_vocs = data.get("vocabularies", []) if isinstance(data, dict) else []
        needle = filter_text.strip().lower()
        vocs = []

        for v in raw_vocs:
            if not isinstance(v, dict):
                continue
            vocab_id = str(v.get("id") or "")
            title = _extract_label(v.get("title"))
            uri = str(v.get("uri") or "")
            haystack = f"{vocab_id} {title} {uri}".lower()
            if needle and needle not in haystack:
                continue
            vocs.append({
                "id": vocab_id,
                "title": title,
                "uri": uri,
                "languages": v.get("languages"),
            })

        return json.dumps({
            "source": "NKR API",
            "endpoint": resp.url,
            "total_vocabularies": len(vocs),
            "vocabularies": vocs,
        }, ensure_ascii=False)
    except requests.RequestException as exc:
        return json.dumps({
            "source": "NKR API",
            "endpoint": url,
            "error": str(exc),
        }, ensure_ascii=False)
    except ValueError:
        return json.dumps({
            "source": "NKR API",
            "endpoint": url,
            "error": "Invalid JSON response from NKR API.",
        }, ensure_ascii=False)


@st.cache_data(ttl=300, show_spinner=False)
def query_nkr_api(query: str, vocab: str = "", lang: str = "", max_hits: int = 10) -> str:
    """Query NKR Skosmos REST API (https://vocabs.repo.cz/rest/v1/search)."""
    url = f"{NKR_API_BASE}/search"
    params = {
        "query": query,
        "maxhits": max(1, min(int(max_hits), 25)),
    }
    if vocab:
        params["vocab"] = vocab
    if lang:
        params["lang"] = lang

    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=12)
        if resp.status_code == 429:
            return json.dumps({
                "source": "NKR API",
                "endpoint": resp.url,
                "error": "Rate limit exceeded (HTTP 429).",
            }, ensure_ascii=False)
        resp.raise_for_status()
        data = resp.json()

        results = []
        for item in data.get("results", [])[: params["maxhits"]]:
            results.append({
                "vocab": item.get("vocab"),
                "vocab_label": item.get("vocabLabel"),
                "pref_label": item.get("prefLabel"),
                "alt_label": item.get("altLabel"),
                "uri": item.get("uri"),
                "type": item.get("type"),
                "lang": item.get("lang"),
            })

        return json.dumps({
            "source": "NKR API",
            "endpoint": resp.url,
            "total_results": len(results),
            "results": results,
        }, ensure_ascii=False)
    except requests.RequestException as exc:
        return json.dumps({
            "source": "NKR API",
            "endpoint": url,
            "error": str(exc),
        }, ensure_ascii=False)
    except ValueError:
        return json.dumps({
            "source": "NKR API",
            "endpoint": url,
            "error": "Invalid JSON response from NKR API.",
        }, ensure_ascii=False)


@st.cache_data(ttl=300, show_spinner=False)
def query_bartoc_api(query: str, limit: int = 10) -> str:
    """Query BARTOC JSKOS API (https://bartoc.org/api/voc)."""
    url = f"{BARTOC_API_BASE}/voc"
    params = {
        "search": query,
        "limit": max(1, min(int(limit), 25)),
    }

    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=12)
        if resp.status_code == 429:
            return json.dumps({
                "source": "BARTOC API",
                "endpoint": resp.url,
                "error": "Rate limit exceeded (HTTP 429).",
            }, ensure_ascii=False)
        resp.raise_for_status()
        data = resp.json()

        items = data if isinstance(data, list) else data.get("results", [])
        vocabularies = []
        for voc in items[: params["limit"]]:
            if not isinstance(voc, dict):
                continue
            title = _extract_label(voc.get("title") or voc.get("prefLabel"))
            note = _extract_label(voc.get("scopeNote") or voc.get("definition"))
            vocabularies.append({
                "uri": voc.get("uri"),
                "bartoc_url": voc.get("url") or voc.get("uri"),
                "title": title,
                "notation": voc.get("notation"),
                "description": note[:300] if note else "",
                "languages": voc.get("languages"),
                "formats": [f.get("uri") for f in voc.get("formats", []) if isinstance(f, dict)],
            })

        return json.dumps({
            "source": "BARTOC API",
            "endpoint": resp.url,
            "total_results": len(vocabularies),
            "vocabularies": vocabularies,
        }, ensure_ascii=False)
    except requests.RequestException as exc:
        return json.dumps({
            "source": "BARTOC API",
            "endpoint": url,
            "error": str(exc),
        }, ensure_ascii=False)
    except ValueError:
        return json.dumps({
            "source": "BARTOC API",
            "endpoint": url,
            "error": "Invalid JSON response from BARTOC API.",
        }, ensure_ascii=False)


def execute_tool_call(tool_name: str, arguments_raw: str) -> str:
    """Parse tool call arguments and execute the corresponding API helper."""
    try:
        args = json.loads(arguments_raw) if arguments_raw else {}
    except json.JSONDecodeError:
        args = {}

    if tool_name == "list_nkr_vocabularies":
        return list_nkr_vocabularies(
            filter_text=str(args.get("filter_text", "")),
            lang=str(args.get("lang", "en") or "en"),
        )
    if tool_name == "query_nkr_api":
        return query_nkr_api(
            query=str(args.get("query", "")),
            vocab=str(args.get("vocab", "")),
            lang=str(args.get("lang", "")),
            max_hits=int(args.get("max_hits", 10) or 10),
        )
    if tool_name == "query_bartoc_api":
        return query_bartoc_api(
            query=str(args.get("query", "")),
            limit=int(args.get("limit", 10) or 10),
        )
    return json.dumps({"error": f"Unknown tool: {tool_name}"}, ensure_ascii=False)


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
                    api_messages.append({"role": "user" if m["role"] == "user" else "assistant", "content": m["content"]})

            max_tool_rounds = 5
            reply = ""

            for _ in range(max_tool_rounds):
                response = client.chat.completions.create(
                    model=model_name,
                    messages=api_messages,
                    tools=TOOLS,
                    tool_choice="auto",
                )

                message = response.choices[0].message
                tool_calls = getattr(message, "tool_calls", None) or []

                if not tool_calls:
                    reply = message.content or ""
                    break

                # Append assistant tool-call message
                assistant_tool_msg = {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
                api_messages.append(assistant_tool_msg)

                # Execute each tool call and append result with role="tool"
                for tc in tool_calls:
                    with st.status(f"Calling `{tc.function.name}`...", expanded=False):
                        tool_result = execute_tool_call(tc.function.name, tc.function.arguments)
                        st.code(tool_result[:1500], language="json")

                    api_messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_result,
                    })
            else:
                # Fallback if max_tool_rounds reached without final text
                final_resp = client.chat.completions.create(
                    model=model_name,
                    messages=api_messages,
                )
                reply = final_resp.choices[0].message.content or ""

            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except Exception as e:
            st.error(f"Error: {e}")
