from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain.tools import tool


from rich import print

#Creating a tool
@tool
def get_text_length(text:str)->int:
    """Return the number of charecter in a given text""" #docs string
    return len(text)


model=ChatGroq(model="openai/gpt-oss-120b")

#2 Tool Binding
llm_with_tool = model.bind_tools([get_text_length])

result = model.invoke("Hello")
result2 = llm_with_tool.invoke("hello")
print(result)
print()
print()
print()
print()
print(result2)