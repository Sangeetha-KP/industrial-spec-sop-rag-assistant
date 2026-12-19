
"""
LLM Client

Connects our grounded prompt template to the Groq API.

The client sends retrieved evidence and the user's question
to an LLM, then returns the generated answer.
"""

import os

from dotenv import load_dotenv
from groq import (
    Groq,
    AuthenticationError,
    RateLimitError,
    APIConnectionError,
    APIStatusError,
)

from src.generation.prompt_template import build_grounded_prompt


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

DEFAULT_MODEL = "llama-3.3-70b-versatile"

NO_EVIDENCE_ANSWER = (
    "I cannot determine this from the available documents. "
    "No relevant evidence was retrieved."
)


# --------------------------------------------------
# 2. Define the LLM Client
# --------------------------------------------------

class LLMClient:
    """
    Generates grounded answers using the Groq API.
    """

    def __init__(self):
        """
        Load the API key and initialize the Groq client.
        """

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. "
                "Add your Groq API key to the project .env file."
            )

        self.model_name = os.getenv(
            "GROQ_MODEL",
            DEFAULT_MODEL,
        )

        self.client = Groq(
            api_key=api_key,
            timeout=60.0,
            max_retries=2,
        )

        print("Groq LLM client initialized successfully!")
        print(f"Selected model: {self.model_name}")

    # --------------------------------------------------
    # 3. Generate an answer from retrieved evidence
    # --------------------------------------------------

    def generate_answer(
        self,
        query: str,
        retrieved_documents: list[dict],
    ) -> str:
        """
        Generate an answer using retrieved documents.

        Args:
            query: User's question.
            retrieved_documents: Results from Hybrid Search.

        Returns:
            Generated answer as a string.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "User query cannot be empty."
            )

        if not retrieved_documents:
            print("No evidence retrieved. Skipping LLM call.")
            return NO_EVIDENCE_ANSWER

        # Remove documents without usable text
        usable_documents = [
            document
            for document in retrieved_documents
            if (
                isinstance(document, dict)
                and isinstance(document.get("text"), str)
                and document["text"].strip()
            )
        ]

        if not usable_documents:
            print("No usable evidence found. Skipping LLM call.")
            return NO_EVIDENCE_ANSWER

        # Build the prompt using our existing prompt template
        grounded_prompt = build_grounded_prompt(
            query,
            usable_documents,
        )

        try:
            # Send the grounded prompt to Groq
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Follow the complete instructions in the "
                            "user message. Use only its supplied evidence. "
                            "Do not invent facts or citations."
                        ),
                    },
                    {
                        "role": "user",
                        "content": grounded_prompt,
                    },
                ],
                temperature=0.1,
                max_completion_tokens=500,
            )

            # Extract the generated answer
            answer = response.choices[0].message.content

            if not answer or not answer.strip():
                raise RuntimeError(
                    "The LLM returned an empty response."
                )

            return answer.strip()

        except AuthenticationError as error:
            raise RuntimeError(
                "Groq authentication failed. Check your GROQ_API_KEY "
                "in the .env file."
            ) from error

        except RateLimitError as error:
            raise RuntimeError(
                "Groq rate limit reached. Check your account limits "
                "and try again later."
            ) from error

        except APIConnectionError as error:
            raise RuntimeError(
                "Could not connect to Groq. Check your internet connection."
            ) from error

        except APIStatusError as error:
            raise RuntimeError(
                f"Groq API returned an error. HTTP status: {error.status_code}"
            ) from error