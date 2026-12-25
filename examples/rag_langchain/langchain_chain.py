"""
LangChain step 4: a chain joins the prompt template, the model and an output parser,
so one invoke builds the prompt, asks the model and returns plain text.
"""
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from ai_qa.llm import DEFAULT_MODEL, REASONING_EFFORT

load_dotenv()

template = ChatPromptTemplate.from_messages([
    ("system", "Answer the question using ONLY the context. If the answer is not in the context, say \"I don't know.\""),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])
model = ChatOpenAI(model=DEFAULT_MODEL, reasoning_effort=REASONING_EFFORT)
parser = StrOutputParser()

chain = template | model | parser

CONTEXTS = {
    "refund chunk": "1. Refunds are possible within 14 days if the product is unused.",
    "keys chunk": "1. Can I get my keys back from the front desk?",
}

for name, context in CONTEXTS.items():
    reply = chain.invoke({"context": context, "question": "Can I get my money back?"})
    print(f"{name}: {reply}")