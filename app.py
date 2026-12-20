import uuid

import streamlit as st
from langchain_core.messages import AIMessage

from main import graph

st.set_page_config(
    page_title="Reflexion Research Agent", page_icon="🔍", layout="centered"
)
st.title("🔍 Reflexion Research Agent")
st.caption(
    "Drafts an answer, critiques itself, searches the web via Tavily, and revises with citations."
)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Session")
    if st.button("New Chat", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()
    st.caption(f"Thread ID: `{st.session_state.thread_id[:8]}...`")


def render_answer(answer: str, references: list[str]) -> None:
    """Render the final answer and its numbered references."""
    st.markdown(answer)
    if references:
        st.markdown("**References**")
        for i, ref in enumerate(references, start=1):
            st.markdown(f"[{i}] {ref}")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_answer(msg["content"], msg.get("references", []))

with st._bottom:
    mode_label = st.segmented_control(
        "Answer Layer",
        options=["⚡ Straight Answer", "🔍 Revise (Reflexion)"],
        default="⚡ Straight Answer",
        label_visibility="collapsed",
    )

selected_mode = "straight" if mode_label != "🔍 Revise (Reflexion)" else "revise"

if prompt := st.chat_input("Ask a research question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        final_answer = None
        final_references = []

        with st.status("Running Reflexion Agent...", expanded=True) as status:
            for update in graph.stream(
                {
                    "messages": [{"role": "user", "content": prompt}],
                    "mode": selected_mode,
                },
                config={"configurable": {"thread_id": st.session_state.thread_id}},
                stream_mode="updates",
            ):
                for node_name, node_output in update.items():
                    messages = node_output.get("messages", [])
                    if not messages:
                        continue
                    last_msg = messages[-1]

                    if (
                        node_name in ("draft", "revise")
                        and isinstance(last_msg, AIMessage)
                        and last_msg.tool_calls
                    ):
                        args = last_msg.tool_calls[0]["args"]
                        label = (
                            "📝 Initial Draft"
                            if node_name == "draft"
                            else "✏️ Revised Draft"
                        )
                        st.write(f"**{label}**")
                        with st.expander("View reflection & search queries"):
                            st.markdown(
                                f"**Missing:** {args.get('reflection', {}).get('missing', '')}"
                            )
                            st.markdown(
                                f"**Superfluous:** {args.get('reflection', {}).get('superfluous', '')}"
                            )
                            st.markdown("**Search Queries:**")
                            for q in args.get("search_queries", []):
                                st.markdown(f"- `{q}`")

                        final_answer = args.get("answer")
                        final_references = args.get("references", [])

                    elif node_name == "execute_tools":
                        st.write("🌐 **Web Search Completed** (Tavily)")

                    elif (
                        node_name == "straight"
                        and isinstance(last_msg, AIMessage)
                        and last_msg.tool_calls
                    ):
                        args = last_msg.tool_calls[0]["args"]
                        st.write("⚡ **Straight Answer Generated**")
                        final_answer = args.get("answer")
                        final_references = []

            status.update(label="Research complete!", state="complete", expanded=False)

        if final_answer:
            render_answer(final_answer, final_references)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": final_answer,
                    "references": final_references,
                }
            )
