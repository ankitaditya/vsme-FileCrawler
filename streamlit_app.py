import streamlit as st
import json
from pathlib import Path
import graphviz
from streamlit_chat import message as st_message

# --- Your imports (adapt as per your actual code base!) ---
from vsme_file_crawler.local_crawler import LocalCrawler
from vsme_file_crawler.local_indexer import CosmosIndexer
from vsme_file_crawler.azure_foundry_embedding import azure_foundry_embedding_function
from vsme_file_crawler.prompt_engine import Prompt

# --------------------
# App configuration
# --------------------
st.set_page_config("VSME Suite", layout="wide")
st.sidebar.title("VSME Navigation")
page = st.sidebar.radio("Go to", ["Crawler", "Indexer", "Chat"])

# --------------------
# Helper utilities (do not change imports above)
# --------------------
import hashlib
import html
import os
from typing import List, Dict, Any, Optional

def safe_hash(s: str) -> str:
    return hashlib.md5((s or "").encode("utf-8")).hexdigest()[:8]

def build_context(results: List[Dict[str,Any]], conversation_memory: List[Dict[str,str]]) -> str:
    results_section = "\n".join([
        f"level: {r.get('level')}\ntext: {r.get('text_content')}\npath: {r.get('path')}\nrange: {json.dumps(r.get('range'))}"
        for r in results
    ])
    memory_section = "\n".join([f"USER: {m['user']}\nBOT: {m['bot']}" for m in conversation_memory])
    return f"{results_section}\n\nConversationHistory:\n{memory_section}"

def render_media_with_seek(file_path: str, rng: Dict[str,Any]):
    """
    Produces an HTML snippet rendering the media and seeking to `rng` where possible.
    Supports local relative paths, absolute paths, or URLs.
    """
    if not file_path:
        return None

    file_url = html.escape(file_path)
    lower = file_path.lower()
    # Video
    if lower.endswith((".mp4", ".mov", ".m4v", ".webm", ".ogg", ".mkv")):
        start = float(rng.get("start", 0) or 0)
        vid_id = f"vid_{safe_hash(file_path)}"
        html_snippet = f"""
            <div style="max-width:100%;">
              <video id="{vid_id}" width="100%" controls style="border-radius:8px;box-shadow:0 6px 18px rgba(0,0,0,0.08);">
                <source src="{file_url}" type="video/mp4">
                Your browser does not support the video tag.
              </video>
            </div>
            <script>
              const v = document.getElementById("{vid_id}");
              if (v) {{
                v.onloadedmetadata = function() {{
                    try {{ v.currentTime = {start}; }} catch(e) {{ console.log("video seek failed", e); }}
                }};
              }}
            </script>
        """
        return html_snippet

    # Audio
    if lower.endswith((".mp3", ".wav", ".aac", ".m4a", ".ogg")):
        start = float(rng.get("start", 0) or 0)
        aud_id = f"aud_{safe_hash(file_path)}"
        html_snippet = f"""
            <div style="padding:8px 0;">
              <audio id="{aud_id}" controls style="width:100%;">
                <source src="{file_url}" type="audio/mpeg">
                Your browser does not support the audio element.
              </audio>
            </div>
            <script>
              const a = document.getElementById("{aud_id}");
              if (a) {{
                a.onloadedmetadata = function() {{
                    try {{ a.currentTime = {start}; }} catch(e) {{ console.log("audio seek failed", e); }}
                }};
              }}
            </script>
        """
        return html_snippet

    # PDF
    if lower.endswith(".pdf"):
        page = rng.get("page")
        iframe_src = f"{file_url}#page={int(page)}" if page else file_url
        html_snippet = f"""
            <div style="width:100%;height:720px;border-radius:8px;overflow:hidden;box-shadow:0 6px 18px rgba(0,0,0,0.06);">
              <iframe src="{iframe_src}" width="100%" height="100%"></iframe>
            </div>
        """
        return html_snippet

    # Images
    if lower.endswith((".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp")):
        return f'<div style="text-align:center;"><img src="{file_url}" style="max-width:100%;border-radius:8px;box-shadow:0 6px 18px rgba(0,0,0,0.06)"></div>'

    # Unknown fallback
    return None

# --------------------
# PAGE 1: CRAWLER (unchanged logic but kept here for completeness)
# --------------------
if page == "Crawler":
    st.header("VSME File System Crawler")
    default_config = {
        "root_dir": "data/input",
        "include_extensions": [".pdf", ".txt", ".docx", ".mp4", ".mp3", ".jpg", ".png", ".md", ".wav"],
        "exclude_dirs": ["node_modules", "__pycache__"],
        "text_parser": True,
        "pdf_parser": True,
        "audio_parser": True,
        "video_parser": True,
        "image_parser": True,
        "max_chunk_level": 3,
        "chunk_size": 1000,
        "overlap_size": 100,
        "storage_backend": "local",
        "storage_root": "data/storage",
        "registry_file": "data/file_registry.json",
        "enable_embeddings": True,
        "embedding_model": "development",
        "vector_store": "cosmosdb",
        "log_level": "INFO",
        "save_raw": True,
        "app_environment": "development",
        "azure_openai_key": "",
        "azure_openai_api_base": "",
        "azure_openai_service_id": "",
        "azure_openai_deployment": "",
        "azure_openai_endpoint": "",
        "azure_embedding_deployment": "",
        "topic": None,
        "sub_topic": None,
        "level": 0,
        "file_name": None,
        "file_type": None,
        "file_size": None,
    }
    config_file = "vsme_crawler_config.json"
    if Path(config_file).exists():
        with open(config_file) as f:
            config = json.load(f)
    else:
        config = default_config
    with st.form("config_form"):
        root_dir = st.text_input("Input root directory", config.get("root_dir", "data/input"))
        include_extensions = st.text_input("Include extensions (comma separated)",
            ",".join(config.get("include_extensions", [])))
        exclude_dirs = st.text_input("Exclude dirs (comma)", ",".join(config.get("exclude_dirs", [])))
        text_parser = st.checkbox("Text parser", config.get("text_parser",True))
        pdf_parser = st.checkbox("PDF parser", config.get("pdf_parser",True))
        audio_parser = st.checkbox("Audio parser", config.get("audio_parser",True))
        video_parser = st.checkbox("Video parser", config.get("video_parser",True))
        image_parser = st.checkbox("Image parser", config.get("image_parser",True))
        max_chunk_level = st.number_input("Max chunk level", min_value=1, max_value=5, value=int(config.get("max_chunk_level",3)))
        chunk_size = st.number_input("Chunk size", min_value=100, max_value=4000, value=int(config.get("chunk_size",1000)), step=100)
        overlap_size = st.number_input("Overlap size", min_value=0, max_value=1000, value=int(config.get("overlap_size",100)), step=10)
        storage_backend = st.selectbox("Storage backend", ["local"], index=0)
        storage_root = st.text_input("Storage root", config.get("storage_root","data/storage"))
        registry_file = st.text_input("Registry file", config.get("registry_file","data/file_registry.json"))
        enable_embeddings = st.checkbox("Enable embeddings", config.get("enable_embeddings",True))
        embedding_model = st.text_input("Embedding model", config.get("embedding_model","development"))
        vector_store = st.text_input("Vector store", config.get("vector_store","cosmosdb"))
        log_level = st.selectbox("Log level", ["INFO", "DEBUG", "WARN", "ERROR"], index=0)
        save_raw = st.checkbox("Save raw chunks", config.get("save_raw",True))
        app_environment = st.selectbox("Environment", ["development", "production"], index=0)
        azure_openai_key = st.text_input("Azure OpenAI Key", config.get("azure_openai_key", ""), type="password")
        azure_openai_api_base = st.text_input("Azure OpenAI api_base", config.get("azure_openai_api_base", ""))
        azure_openai_service_id = st.text_input("Azure Service ID", config.get("azure_openai_service_id", ""))
        azure_openai_deployment = st.text_input("Azure deployment", config.get("azure_openai_deployment", ""))
        azure_openai_endpoint = st.text_input("Azure endpoint", config.get("azure_openai_endpoint", ""))
        azure_embedding_deployment = st.text_input("Azure embedding deployment", config.get("azure_embedding_deployment", ""))
        st.markdown("Press [Save] to save config. [Start Crawl] runs LocalCrawler.")
        save = st.form_submit_button("Save Config")
        crawl = st.form_submit_button("Start Crawl")
    if save:
        config = {
            "root_dir": root_dir,
            "include_extensions": [x.strip() for x in include_extensions.split(",") if x.strip()],
            "exclude_dirs": [x.strip() for x in exclude_dirs.split(",") if x.strip()],
            "text_parser": text_parser,
            "pdf_parser": pdf_parser,
            "audio_parser": audio_parser,
            "video_parser": video_parser,
            "image_parser": image_parser,
            "max_chunk_level": int(max_chunk_level),
            "chunk_size": int(chunk_size),
            "overlap_size": int(overlap_size),
            "storage_backend": storage_backend,
            "storage_root": storage_root,
            "registry_file": registry_file,
            "enable_embeddings": enable_embeddings,
            "embedding_model": embedding_model,
            "vector_store": vector_store,
            "log_level": log_level,
            "save_raw": save_raw,
            "app_environment": app_environment,
            "azure_openai_key": azure_openai_key,
            "azure_openai_api_base": azure_openai_api_base,
            "azure_openai_service_id": azure_openai_service_id,
            "azure_openai_deployment": azure_openai_deployment,
            "azure_openai_endpoint": azure_openai_endpoint,
            "azure_embedding_deployment": azure_embedding_deployment,
            "topic": None, "sub_topic": None, "level": 0, "file_name": None, "file_type": None, "file_size": None
        }
        with open(config_file, "w") as f:
            json.dump(config, f, indent=2)
        st.success("Config saved.")
    if crawl:
        with open(config_file) as f:
            config = json.load(f)
        st.info("Starting crawl - see logs in terminal and refresh registry file for results.")
        crawler = LocalCrawler(config)
        crawler.crawl()
        crawler.export_registry()
        st.success("Crawl complete.")

# --------------------
# PAGE 2: INDEXER (unchanged)
# --------------------
elif page == "Indexer":
    st.header("VSME Indexer")
    storage_root = st.text_input("Storage root (chunks)", "data/storage")
    output_dir = st.text_input("Vector index output dir", "local")
    st.text(f"Chunks will be loaded from: {storage_root}")
    st.text(f"Index will be saved to: {output_dir}/faiss.index")
    st.text(f"Chunk meta will be saved to: {output_dir}/chunks.jsonl")
    if st.button("Run Indexer"):
        chunk_files = list(Path(storage_root).rglob("*.json"))
        all_chunks = []
        for jf in chunk_files:
            with open(jf, encoding="utf-8") as f:
                lines = f.readlines()
                for line in lines:
                    if line.strip():
                        all_chunks.append(json.loads(line))
        embedder = azure_foundry_embedding_function()
        idx = CosmosIndexer(
            embedding_func=embedder,
            embedding_dim=3072,
        )
        # Only index things with a "range"
        count = idx.index_chunks([c for c in all_chunks if c.get("range")])
        st.success(f"Indexed {count} chunks!")

# --------------------
# PAGE 3: CHAT (FULLY PREMIUM UI)
# --------------------
elif page == "Chat":
    # --- Top sticky toolbar (simulated with markdown + CSS) ---
    st.markdown(
        """
        <style>
        .top-toolbar{
            position: sticky;
            top: 0;
            z-index: 999;
            background: linear-gradient(90deg, rgba(255,255,255,0.98), rgba(250,250,250,0.98));
            border-bottom: 1px solid #eee;
            padding: 12px 16px;
            display:flex;
            align-items:center;
            gap:12px;
        }
        .toolbar-title{font-weight:600;font-size:20px;}
        .session-select{margin-left:auto;}
        .chat-area{height:calc(100vh - 140px); overflow:auto;}
        .media-thumb{width:120px;height:70px;object-fit:cover;border-radius:6px;border:1px solid #e6e6e6;}
        </style>
        <div class="top-toolbar">
          <div class="toolbar-title">VSME Semantic Chat — Dashboard</div>
          <div style="color:#666">Single LLM call per user query • Media seek & PDF page jump</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar: sessions + chat history
    st.sidebar.header("Chat Sessions")
    if "sessions" not in st.session_state:
        st.session_state.sessions = {"default": []}  # session_name -> list of turns
        st.session_state.selected_session = "default"

    session_names = list(st.session_state.sessions.keys())
    selected_session = st.sidebar.selectbox("Select session", session_names, index=session_names.index(st.session_state.selected_session))
    st.session_state.selected_session = selected_session

    # Session management
    new_session_name = st.sidebar.text_input("New session name", "")
    if st.sidebar.button("Create session") and new_session_name:
        if new_session_name in st.session_state.sessions:
            st.sidebar.warning("Session exists.")
        else:
            st.session_state.sessions[new_session_name] = []
            st.session_state.selected_session = new_session_name
            st.sidebar.success(f"Created session: {new_session_name}")

    if st.sidebar.button("Clear session"):
        st.session_state.sessions[st.session_state.selected_session] = []
        st.sidebar.info("Cleared session history.")

    # Sidebar: list of turns (compact)
    st.sidebar.markdown("**Turns**")
    turns_list = st.session_state.sessions.get(st.session_state.selected_session, [])
    for i, t in enumerate(reversed(turns_list[-50:])):  # show up to last 50 turns
        display_text = (t["user"][:50] + "...") if len(t["user"]) > 50 else t["user"]
        if st.sidebar.button(f"{len(turns_list)-i-1}: {display_text}", key=f"jump_{i}"):
            # Scroll / Focus not trivial - so we put selected index into session_state for later highlight
            st.session_state.focus_turn = len(turns_list)-i-1

    st.sidebar.write("---")
    st.sidebar.markdown("**Debug / Meta**")
    st.sidebar.write(f"Sessions: {len(st.session_state.sessions)}")
    st.sidebar.write(f"Selected: {st.session_state.selected_session}")
    st.sidebar.write(f"Turn count: {len(st.session_state.sessions.get(st.session_state.selected_session, []))}")

    # Main layout: two columns (chat area | inspector)
    col_chat, col_inspect = st.columns([3, 1.2], gap="large")

    # Chat configuration pane (inside chat column)
    with col_chat:
        st.markdown("## Conversational Interface")
        st.write("Ask questions about your indexed corpus. The UI will show where the model is citing sources and will render the referenced media at the correct time/page.")

        # Controls row
        c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1])
        with c1:
            storage_root = st.text_input("Storage root (chunks)", "data/storage", key="ui_storage_root")
        with c2:
            index_file = st.text_input("FAISS index path", "local/faiss.index", key="ui_index_file")
        with c3:
            meta_file = st.text_input("Chunks metadata path", "local/chunks.jsonl", key="ui_meta_file")
        with c4:
            top_k = st.slider("Top-K", 1, 10, 3, key="ui_topk")

        # Language & safety
        c5, c6 = st.columns([1,1])
        with c5:
            language = st.selectbox("Language", ["English", "Spanish", "German"], index=0, key="ui_language")
        with c6:
            apply_safety = st.checkbox("Apply Safety Instructions (single prompt)", True, key="ui_apply_safety")

        # Load indexer + chunks with caching (respect original patterns)
        if (
            "indexer_obj" not in st.session_state
            or st.session_state.get("index_path") != index_file
            or st.session_state.get("meta_path") != meta_file
        ):
            embedder = azure_foundry_embedding_function()
            st.session_state.indexer_obj = CosmosIndexer(
                embedding_func=embedder,
                embedding_dim=3072,
            )
            st.session_state.index_path = index_file
            st.session_state.meta_path = meta_file

            st.session_state.chunks = []
            try:
                for jf in Path(storage_root).rglob("*.json"):
                    with open(jf, encoding="utf-8") as f:
                        for line in f:
                            if line.strip():
                                st.session_state.chunks.append(json.loads(line))
            except Exception:
                # not fatal; indexer should be authoritative
                pass

        # Chat input area (floating style)
        st.write("---")
        if "focus_turn" in st.session_state:
            st.info(f"Focused turn: {st.session_state.focus_turn}")

        user_input = st.chat_input("Ask your question...")

        # Ensure chat history structure exists for the selected session
        if st.session_state.selected_session not in st.session_state.sessions:
            st.session_state.sessions[st.session_state.selected_session] = []

        # Single-call LLM chain (no chaining .next() calls)
        def run_prompt_chain_for_query(user_query, conversation_memory, language, indexer, top_k=3, apply_safety=True):
            results = indexer.search(user_query, top_k=top_k)
            context_text = build_context(results, conversation_memory)

            safety_text = ""
            if apply_safety:
                safety_text = (
                    "\n## SAFETY & CONTENT INSTRUCTIONS:\n"
                    "- Do not hallucinate. If the context is insufficient, reply: \"I don't know\".\n"
                    "- Avoid disallowed content.\n"
                )

            prompt_text = (
                "##SYSTEM\n"
                "You are a Virtual Subject Matter Expert (vSME) assistant. Use only the provided CONTEXT to answer.\n"
                "Reply only with step-by-step instructions.\n\n"
                + context_text +
                f"\n##CONSTRAINTS\n"
                "- Provide detailed and comprehensive answers with step by step instructions.\n"
                "- Always cite the source (range, page, timestamps, etc.).\n"
                f"- Always answer in {language}."
                + safety_text
                + "\n\nNow respond to the user's query.\n"
            )

            # Single LLM invocation using Prompt wrapper
            p = Prompt(prompt_text)
            resp = p(user_query)
            # Normalize response extraction
            try:
                resp_text = resp.to_dict()['raw']['choices'][0]['message']['content']
            except Exception:
                resp_text = getattr(resp, "text", str(resp))

            return dict(
                prompts=[prompt_text],
                responses=[resp_text],
                final_answer=resp_text,
                results=results,
                context=context_text,
            )

        # Execute query and append to session
        if user_input:
            memory = [{"user": t["user"], "bot": t["final_answer"]} for t in st.session_state.sessions[st.session_state.selected_session]]

            output = run_prompt_chain_for_query(
                user_query=user_input,
                conversation_memory=memory,
                language=language,
                indexer=st.session_state.indexer_obj,
                top_k=top_k,
                apply_safety=apply_safety
            )

            turn_obj = dict(
                user=user_input,
                prompt_list=output["prompts"],
                response_list=output["responses"],
                final_answer=output["final_answer"],
                results=output["results"],
                context=output["context"],
            )
            st.session_state.sessions[st.session_state.selected_session].append(turn_obj)

        # Render chat container: list turns with media carousel + prompt inspector
        chat_container = st.container()
        with chat_container:
            st.markdown("### Conversation")
            turns = st.session_state.sessions.get(st.session_state.selected_session, [])
            # two-column per turn: left messages, right media/cards
            for idx, turn in enumerate(turns):
                is_focused = ("focus_turn" in st.session_state and st.session_state.focus_turn == idx)
                turn_cols = st.columns([2, 1])
                with turn_cols[0]:
                    # User
                    st_message(turn["user"], is_user=True, key=f"user_{st.session_state.selected_session}_{idx}")
                    # Assistant intermediate responses (list all in inspector, show final here)
                    st_message(turn["final_answer"], is_user=False, key=f"assistant_{st.session_state.selected_session}_{idx}")
                    # Citation badges
                    if turn.get("results"):
                        badges = []
                        for r in turn["results"]:
                            rk = r.get("range", {})
                            source = os.path.basename(r.get("path","")) or "unknown"
                            if "start" in rk:
                                badges.append(f"{source}@{rk.get('start'):.1f}s")
                            elif "page" in rk:
                                badges.append(f"{source}#p{rk.get('page')}")
                            else:
                                badges.append(source)
                        st.markdown("**Cites:** " + ", ".join(badges))
                    # Final answer expandable with JSON view
                    with st.expander("Show final answer & context JSON", expanded=False):
                        st.write("**Answer (final):**")
                        st.code(turn["final_answer"])
                        st.write("**Context (assembled):**")
                        st.text_area("Context text", turn.get("context",""), height=120)
                with turn_cols[1]:
                    # Media carousel / thumbnails - build list of thumbnail urls (for images) or derive file icons
                    media_results = turn.get("results", []) or []
                    if media_results:
                        # carousel thumbnails
                        st.markdown("**Referenced media**")
                        thumbs_cols = st.columns(min(2, len(media_results)))
                        for i, r in enumerate(media_results):
                            fp = r.get("path","")
                            rng = r.get("range",{}) or {}
                            thumb_html = None
                            # Use image if image file; for video/audio/pdf show a small card with icon + text
                            if fp.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                                thumb_html = f'<img src="{html.escape(fp)}" class="media-thumb" />'
                            else:
                                # create small card
                                label = html.escape(os.path.basename(fp) or fp)
                                info = ""
                                if rng.get("start"):
                                    info = f"{rng.get('start'):.1f}s"
                                elif rng.get("page"):
                                    info = f"page {rng.get('page')}"
                                thumb_html = f'<div style="border:1px solid #eee;padding:8px;border-radius:6px;background:#fff"><div style="font-size:12px;font-weight:600">{label}</div><div style="font-size:11px;color:#666">{info}</div></div>'

                            # Display clickable thumbnail that mounts the full media block below when clicked
                            st.markdown(thumb_html, unsafe_allow_html=True)

                        # full media area (render the first referenced media by default)
                        selected_media_index = 0
                        # if focus on this turn, prefer to render all media stacked
                        if is_focused:
                            st.markdown("**Media (full render)**")
                            for r in media_results:
                                fp = r.get("path","")
                                rng = r.get("range",{}) or {}
                                snippet_html = render_media_with_seek(fp, rng)
                                if snippet_html:
                                    st.markdown(snippet_html, unsafe_allow_html=True)
                                else:
                                    st.code(json.dumps(r, indent=2)[:1500])
                        else:
                            # single media preview
                            r = media_results[selected_media_index]
                            fp = r.get("path","")
                            rng = r.get("range",{}) or {}
                            snippet_html = render_media_with_seek(fp, rng)
                            if snippet_html:
                                st.markdown(snippet_html, unsafe_allow_html=True)
                            else:
                                st.code(json.dumps(r, indent=2)[:1500])
                    else:
                        st.info("No media referenced in this turn")

                st.write("---")

    # Inspector column: prompt-chain inspector, JSON viewer, graph
    with col_inspect:
        st.markdown("### Inspector")
        # Prompt chain inspector (collapsible)
        with st.expander("Prompt / Response Inspector", expanded=True):
            session_turns = st.session_state.sessions.get(st.session_state.selected_session, [])
            idx_choice = st.number_input("Select turn index", min_value=0, max_value=max(0, len(session_turns)-1), value=max(0, len(session_turns)-1), step=1)
            if session_turns:
                selected_turn = session_turns[idx_choice]
                st.markdown("**Prompts**")
                for i, p in enumerate(selected_turn.get("prompt_list", [])):
                    with st.expander(f"Prompt {i}", expanded=False):
                        st.code(p)
                st.markdown("**Responses**")
                for i, r in enumerate(selected_turn.get("response_list", [])):
                    with st.expander(f"Response {i}", expanded=False):
                        st.code(r)
                st.markdown("**Final Answer**")
                st.code(selected_turn.get("final_answer",""))
            else:
                st.info("No turns to inspect")

        # Dynamic JSON viewer for selected turn's results
        with st.expander("Selected Turn: Results JSON", expanded=False):
            if session_turns:
                st.json(session_turns[idx_choice].get("results", []))
            else:
                st.info("No results to show")

        # Prompt flow graph (Graphviz) - enhanced styling
        st.markdown("### Conversation Graph")
        dot = graphviz.Digraph(format="svg")
        dot.attr(rankdir="LR", bgcolor="white")
        # nodes & edges
        all_turns = st.session_state.sessions.get(st.session_state.selected_session, [])
        for i, t in enumerate(all_turns):
            u_label = f"U{i}\\n{(t['user'][:40]+'...') if len(t['user'])>40 else t['user']}"
            a_label = f"A{i}\\n{(t['final_answer'][:40]+'...') if len(t['final_answer'])>40 else t['final_answer']}"
            dot.node(f"user_{i}", u_label, shape="box", style="filled", fillcolor="#f8fafc", fontsize="10")
            dot.node(f"ai_{i}", a_label, shape="oval", style="filled", fillcolor="#eef2ff", fontsize="10")
            dot.edge(f"user_{i}", f"ai_{i}", color="#4b5563")
            if i > 0:
                dot.edge(f"ai_{i-1}", f"user_{i}", style="dashed", color="#9ca3af")

            # link AI node to sources
            for r in t.get("results", []):
                src = os.path.basename(r.get("path","")) or "source"
                src_id = f"src_{safe_hash(r.get('path','')+str(i))}"
                dot.node(src_id, src, shape="note", style="filled", fillcolor="#fef3c7", fontsize="9")
                dot.edge(f"ai_{i}", src_id, color="#b91c1c", arrowhead="vee")

        st.graphviz_chart(dot)

    # Footer area: quick actions
    st.markdown("---")
    f1, f2, f3 = st.columns([1,1,1])
    with f1:
        if st.button("Export Session JSON"):
            sess = st.session_state.sessions.get(st.session_state.selected_session, [])
            fname = f"session_{st.session_state.selected_session}.json"
            with open(fname, "w", encoding="utf-8") as fh:
                json.dump(sess, fh, indent=2)
            st.success(f"Session exported to {fname}")
    with f2:
        if st.button("Download Index Metadata (meta_file)"):
            if Path(meta_file).exists():
                with open(meta_file, "rb") as fh:
                    data_bytes = fh.read()
                st.download_button("Download chunks.jsonl", data=data_bytes, file_name=os.path.basename(meta_file))
            else:
                st.warning("meta_file not found")
    with f3:
        if st.button("Clear all sessions"):
            st.session_state.sessions = {"default": []}
            st.session_state.selected_session = "default"
            st.success("Cleared all sessions")


from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Query
from pydantic import BaseModel
from typing import List
import os
import shutil
from fastapi.responses import FileResponse
import zipfile
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from fastapi import HTTPException
from pathlib import Path
from typing import Optional

# add cors, all origins
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Base upload directory
BASE_DIR = os.path.curdir
if not os.path.exists(BASE_DIR):
    os.makedirs(BASE_DIR)

# Pydantic Model for folder creation
class CreateFolderRequest(BaseModel):
    name: str
    parentId: str | None = None  # Optional parent folder

# 📁 Create a Folder
@app.post("/folder")
def create_folder(request: CreateFolderRequest):
    """
    Create a folder using JSON payload.
    """
    # Resolve folder path
    parent_path = request.parentId or ""
    folder_path = os.path.join(BASE_DIR, parent_path, request.name)

    # Check if folder already exists
    if os.path.exists(folder_path):
        raise HTTPException(status_code=400, detail="Folder already exists")

    # Create folder
    try:
        os.makedirs(folder_path, exist_ok=True)
        return {"message": f"Folder '{request.name}' created successfully", "path": folder_path}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class FileSystemItem(BaseModel):
    name: str
    isDirectory: bool
    path: str
    size: int = None
    mimeType: str = None


# Utility: List files/folders
import os

def list_items(base_path: str) -> List[dict]:
    """
    List files and directories under the given base path.
    Appends '/' at the start of paths and generates preview URLs.
    """
    items = []
    for root, dirs, files in os.walk(base_path):
        for name in dirs + files:
            # Full path and relative path
            full_path = os.path.join(root, name)
            relative_path = os.path.relpath(full_path, BASE_DIR)

            # Add '/' at the start of the path
            formatted_path = f"/{relative_path.replace(os.path.sep, '/')}"  

            # Generate file preview URL if it's a file
            preview_url = None
            if os.path.isfile(full_path):  # Skip unsupported files
                preview_url = "/preview"+formatted_path

            # Append file/folder details to the list
            items.append({
                "name": name,
                "isDirectory": os.path.isdir(full_path),
                "path": formatted_path,  # Path starts with '/'
                "size": os.path.getsize(full_path) if os.path.isfile(full_path) else None,
                "filePreviewPath": preview_url  # Optional preview URL for supported files
            })
    return items


@app.get("/preview/{file_path:path}")
def preview_file(file_path: str):
    """
    Provides file previews by serving the file from disk.
    - `file_path` is the relative path to the file within BASE_DIR.
    """
    # Resolve the absolute file path
    absolute_path = BASE_DIR / file_path

    # Check if the file exists and is a file
    if not absolute_path.exists() or not absolute_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    # Optionally: Prevent serving unsupported file types
    unsupported_extensions = [".js"]
    if absolute_path.suffix in unsupported_extensions:
        raise HTTPException(status_code=400, detail="File type not supported for preview")

    # Serve the file
    return FileResponse(absolute_path, filename=absolute_path.name)

# 📂 Get All Files/Folders
@app.get("/")
def get_items(path: str = ""):
    directory = os.path.join(BASE_DIR, path)
    if not os.path.exists(directory):
        raise HTTPException(status_code=404, detail="Path not found")
    return list_items(directory)


# ⬆️ Upload a File

@app.post("/upload")
def upload_file(file: UploadFile = File(...), target_path: Optional[str] = Form("")):
    """
    Upload a file to the specified target directory.
    - `file`: The file being uploaded.
    - `target_path`: The relative path where the file should be uploaded.
    """
    # Resolve target directory
    upload_dir = BASE_DIR / target_path
    upload_dir.mkdir(parents=True, exist_ok=True)  # Create directory if it doesn't exist

    # Save the uploaded file
    file_location = upload_dir / file.filename
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {"message": f"File '{file.filename}' uploaded successfully", "path": str(file_location)}

# 📋 Copy File(s) or Folder(s)
@app.post("/copy")
def copy_item(source: str = Form(...), destination: str = Form(...)):
    src = BASE_DIR / source
    dest = BASE_DIR / destination / src.name
    if not src.exists():
        raise HTTPException(status_code=404, detail="Source not found")
    if dest.exists():
        raise HTTPException(status_code=400, detail="Destination already exists")
    if src.is_dir():
        shutil.copytree(src, dest)
    else:
        shutil.copy2(src, dest)
    return {"message": "Item copied successfully", "destination": str(dest)}


# 📤 Move File(s) or Folder(s)
@app.put("/move")
def move_item(source: str = Form(...), destination: str = Form(...)):
    src = BASE_DIR / source
    dest = BASE_DIR / destination / src.name
    if not src.exists():
        raise HTTPException(status_code=404, detail="Source not found")
    shutil.move(src, dest)
    return {"message": "Item moved successfully", "destination": str(dest)}


# ✏️ Rename a File or Folder
@app.patch("/rename")
def rename_item(source: str = Form(...), new_name: str = Form(...)):
    src = BASE_DIR / source
    new_path = src.parent / new_name
    if not src.exists():
        raise HTTPException(status_code=404, detail="Source not found")
    src.rename(new_path)
    return {"message": "Item renamed successfully", "new_path": str(new_path)}


# 🗑️ Delete File(s) or Folder(s)
@app.delete("/")
def delete_item(paths: List[str]):
    for path in paths:
        target = BASE_DIR / path
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Path '{path}' not found")
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    return {"message": "Item(s) deleted successfully"}


# ⬇️ Download File(s) or Folder(s)
@app.get("/download/{path:path}")
def download_file(path: str):
    target = os.path.join(BASE_DIR, path.lstrip("/"))
    if not os.path.exists(target):
        raise HTTPException(status_code=404, detail="File/Folder not found")
    if os.path.isfile(target):
        return FileResponse(target, filename=target)
    # If it's a folder, zip it and send
    # Assuming target is a string representing the path
    zip_path = target + ".zip"
    with zipfile.ZipFile(zip_path, "w") as zipf:
        for root, _, files in os.walk(target):
            for file in files:
                full_path = os.path.join(root, file)
                arcname = os.path.relpath(full_path, os.path.dirname(target))
                zipf.write(full_path, arcname=arcname)
    return FileResponse(zip_path, filename=os.path.basename(zip_path))