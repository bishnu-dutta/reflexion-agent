import datetime

from dotenv import load_dotenv
from langchain_core.output_parsers.openai_tools import (
    JsonOutputToolsParser,
    PydanticToolsParser,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

from schemas import AnswerQuestion, ReviseAnswer, StraightAnswer

load_dotenv()


# initializing chat model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite", thinking_level="minimal", timeout=30
)

parser = JsonOutputToolsParser(return_id=True)
parser_pydantic = PydanticToolsParser(tools=[AnswerQuestion])


# first instruction
actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """ 
            You are expert researcher
            current time: {time}
            1. {first_instruction}
            2. Reflect and critque your answer. Be severe to maximize improvements.
            3. Recommend search queries to research information and improve your answer.
        """,
        ),
        MessagesPlaceholder(variable_name="messages"),
        ("system", "Answer the user's question above using the required format."),
    ]
).partial(
    time=lambda: datetime.datetime.now().isoformat(),
)

first_responder_prompt_template = actor_prompt_template.partial(
    # simple pushing {first_instruction} in actor_prompt_template
    first_instruction="Provide a detailed ~250 words answer."
)

# creating the LCEL chain to invoke the first responder in a structured format i.e AnswerQuestion
first_responder = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestion], tool_choice="AnswerQuestion"
)

# revisor instruction
revise_instructions = """
Revise your previous answer using the new information.
- You should use the previous critique to add important information to your answer.
- You MUST include numerical citations in your revised answer to ensure it can be verified.
- Add a "References" section to the bottom of your answer (Which does not count towards the word limit). In form of:
    - [1] https://example.com
    - [2] https://example.com
- You should use the previous critique to remove superfluous information from your answer and make SURE it is not more than 250 words
"""

revisor = actor_prompt_template.partial(
    # Using actor_prompt_template to avoid repetitive code. And using revise_instructions -> {first_instructions}
    first_instruction=revise_instructions
) | llm.bind_tools(tools=[ReviseAnswer], tool_choice="ReviseAnswer")


# Separate LLM for the straight layer (e.g. a different Gemini model or provider)
straight_llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash", thinking_level="low", timeout=30
)

# not using actor_prompt_template as it has critique & reflection as instructions. We want straight answer here.
straight_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """ 
            current time: {time}
            1. {first_instruction}
            2. You are a helpful, accurate assistant. Current time: {time}. 
            3. Answer the user's question directly using the required format.,
            """,
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
).partial(
    time=lambda: datetime.datetime.now().isoformat(),
)

first_straight_prompt_template = straight_prompt_template.partial(
    # simple pushing {first_instruction} in straight_prompt_template
    first_instruction="Provide a detailed ~250 words answer."
)

# keeping the same format. Structured output -> StraightAnswer
straight_responder = first_straight_prompt_template | straight_llm.bind_tools(
    tools=[StraightAnswer], tool_choice="StraightAnswer"
)


# if __name__ == "__main__":
#     human_message = HumanMessage(
#         content="Write about AI-Powered SOC/autonomous soc problem domain, "
#         "list startups that do that and raised capital"
#     )
#     chain = (
#         first_responder_prompt_template
#         | llm.bind_tools(tools=[AnswerQuestion], tool_choice="AnswerQuestion")
#         | parser_pydantic
#     )

#     res = chain.invoke(input={"messages": [human_message]})
#     print(res)
