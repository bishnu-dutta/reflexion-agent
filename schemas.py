from pydantic import BaseModel, Field


class Reflection(BaseModel):
    missing: str = Field(description="Critique of what is missing")
    superfluous: str = Field(description="Critique of what is superfluos")


class AnswerQuestion(BaseModel):
    """Answer the question."""

    answer: str = Field(description="~250 words detailed answer to the question")
    reflection: Reflection = Field(description="Your reflection on the inital answer")
    search_queries: list[str] = Field(
        description="1-2 concise search queries for researching improvements to address the critique of your current answer.",
    )


class ReviseAnswer(AnswerQuestion):
    """Revise your original answer to your question"""

    references: list[str] = Field(
        description="citations motivating your updated answer."
    )


class StraightAnswer(BaseModel):
    """Answer the question directly without reflection or search."""

    answer: str = Field(description="Direct, clear answer to the question")
