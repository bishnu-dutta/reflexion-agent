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

query = st.text_area(
    "Ask a research question:",
    placeholder="e.g., Write about AI-Powered SOC startups that raised capital",
    height=100,
)

if st.button("Research", type="primary", disabled=not query.strip()):
    final_answer = None
    final_references = []

    with st.status("Running Reflexion Agent...", expanded=True) as status:
        for update in graph.stream(
            {"messages": [{"role": "user", "content": query.strip()}]},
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

        status.update(label="Research complete!", state="complete", expanded=False)

    if final_answer:
        st.subheader("Final Answer")
        st.markdown(final_answer)

        if final_references:
            st.subheader("References")
            for i, ref in enumerate(final_references, start=1):
                st.markdown(f"[{i}] {ref}")
