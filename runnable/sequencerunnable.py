from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
# from langchain.chains import LLMChains

# 1. Model
model = ChatGroq(model="openai/gpt-oss-120b")

#2 . Prompt
promt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple word"
)

# 3. Output
parser = StrOutputParser()

#  4 . Fromat Runnable squencee

chain = promt | model |  parser

result = chain.invoke("Machine Learning")

print(result)