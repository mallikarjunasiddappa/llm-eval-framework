from dotenv import load_dotenv
from openai import OpenAI
from ai_qa.llm import DEFAULT_MODEL

load_dotenv()
client = OpenAI()

response = client.responses.create(
    model=DEFAULT_MODEL,
    input="Describe Stockholm in one sentence.",
    
)

print(response.output_text)
answer = response.output_text
assert "stockholm" in answer.lower()