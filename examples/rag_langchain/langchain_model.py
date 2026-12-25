"""
LangChain step 2: call the same model as ask() through LangChain's ChatOpenAI
and look at what comes back: a message object with content and token usage.
"""

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from ai_qa.llm import DEFAULT_MODEL, REASONING_EFFORT

load_dotenv()

model = ChatOpenAI(model=DEFAULT_MODEL, reasoning_effort=REASONING_EFFORT)
reply = model.invoke("What is the capital of Sweden? Answer in one word.")
print("type:   ", type(reply).__name__)
print("content:", reply.content)
print("tokens: ", reply.usage_metadata)