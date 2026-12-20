from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from chains import first_responder, revisor, straight_responder
from tool_executor import execute_tools

MAX_ITERATIONS = 2


class AgentState(MessagesState):
    mode: Literal["revise", "straight"]


def straight_node(state: AgentState):
    """Return a direct answer without tool calls or revision."""
    response = straight_responder.invoke({"messages": state["messages"]})
    return {"messages": [response]}


def route_mode(state: AgentState) -> Literal["draft", "straight"]:
    """Route from START to either the straight layer or the revise loop."""
    if state.get("mode") == "straight":
        return "straight"
    return "draft"


def draft_node(state: AgentState):
    """Draft the initial response."""
    response = first_responder.invoke({"messages": state["messages"]})
    return {"messages": [response]}


def revise_node(state: AgentState):
    """Revise the answer based on tool results."""
    response = revisor.invoke({"messages": state["messages"]})
    return {"messages": [response]}


def event_loop(state: AgentState) -> Literal["execute_tools", END]:
    """Decide whether to continue or END based on current-turn iteration count."""
    count_tool_visits = 0
    for item in reversed(state["messages"]):
        if isinstance(item, HumanMessage):
            break
        if isinstance(item, ToolMessage):
            count_tool_visits += 1
    if count_tool_visits > MAX_ITERATIONS:
        return END
    return "execute_tools"


builder = StateGraph(AgentState)

builder.add_node("draft", draft_node)
builder.add_node("execute_tools", execute_tools)
builder.add_node("revise", revise_node)
builder.add_node("straight", straight_node)

builder.add_conditional_edges(START, route_mode, ["draft", "straight"])
builder.add_edge("draft", "execute_tools")
builder.add_edge("execute_tools", "revise")

builder.add_conditional_edges("revise", event_loop, ["execute_tools", END])
builder.add_edge("straight", END)

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

if __name__ == "__main__":
    graph.get_graph().draw_mermaid_png(output_file_path="graph.png")

    res = graph.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Write about AI-Powered SOC/autonomous soc problem domain, list startups that do that and raised capital",
                }
            ]
        },
        config={"configurable": {"thread_id": "cli-session"}},
    )

    last_message = res["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        print(last_message.tool_calls[0]["args"]["answer"])
    print(res)
