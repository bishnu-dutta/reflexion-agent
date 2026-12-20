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


def render_step(step: dict) -> None:
    """Render a single agent execution step inside a status container."""
    step_type = step.get("type")
    if step_type in ("draft", "revise"):
        st.write(f"**{step['label']}**")
        with st.expander("View reflection & search queries"):
            st.markdown(f"**Missing:** {step.get('missing', '')}")
            st.markdown(f"**Superfluous:** {step.get('superfluous', '')}")
            st.markdown("**Search Queries:**")
            for q in step.get("search_queries", []):
                st.markdown(f"- `{q}`")
    elif step_type == "search":
        st.write("🌐 **Web Search Completed** (Tavily)")
    elif step_type == "straight":
        st.write("⚡ **Straight Answer Generated**")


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
            if msg.get("steps"):
                with st.status(
                    msg.get("status_label", "Research complete!"),
                    state="complete",
                    expanded=False,
                ):
                    for step in msg["steps"]:
                        render_step(step)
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
        steps = []
        status_label = (
            "Search complete!"
            if selected_mode == "straight"
            else "Research complete!"
        )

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
                        step = {
                            "type": node_name,
                            "label": (
                                "📝 Initial Draft"
                                if node_name == "draft"
                                else "✏️ Revised Draft"
                            ),
                            "missing": args.get("reflection", {}).get("missing", ""),
                            "superfluous": args.get("reflection", {}).get(
                                "superfluous", ""
                            ),
                            "search_queries": args.get("search_queries", []),
                        }
                        steps.append(step)
                        render_step(step)

                        final_answer = args.get("answer")
                        final_references = args.get("references", [])

                    elif node_name == "execute_tools":
                        step = {"type": "search"}
                        steps.append(step)
                        render_step(step)

                    elif (
                        node_name == "straight"
                        and isinstance(last_msg, AIMessage)
                        and last_msg.tool_calls
                    ):
                        args = last_msg.tool_calls[0]["args"]
                        step = {"type": "straight"}
                        steps.append(step)
                        render_step(step)
                        final_answer = args.get("answer")
                        final_references = []

            status.update(label=status_label, state="complete", expanded=False)

        if final_answer:
            render_answer(final_answer, final_references)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": final_answer,
                    "references": final_references,
                    "steps": steps,
                    "status_label": status_label,
                }
            )
