"""
LangChain step 3: a prompt template with the grounding rules in a system message
and {context} / {question} placeholders, filled in without calling the model.
"""
from langchain_core.prompts import ChatPromptTemplate

template = ChatPromptTemplate.from_messages([
    ("system", "Answer the question using ONLY the context. If the answer is not in the context, say \"I don't know.\""),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

prompt = template.invoke({
    "context": "1. Refunds are possible within 14 days if the product is unused.",
    "question": "Can I get my money back?",
})

for message in prompt.to_messages():
    print(f"--- {message.type} ---")
    print(message.content)