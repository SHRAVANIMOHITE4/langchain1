from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os

load_dotenv

llm = HuggingFaceEndpoint(
    repo_id = 'meta-llama/Llama-3.2-3B-Instruct',
    task = "text-generation",
    max_new_tokens = 200,
    huggingfacehub_api_tokens=os.getenv("HuggingFaceHub_API_TOKEN"),
)

model = ChatHuggingFace(llm=llm)

result = model.invoke('what is the capital of Germany')

print(result.content)