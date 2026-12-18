from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
# from langchain.chains import LLMChains
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough
# 1. Model
model = ChatGroq(model="openai/gpt-oss-120b")

#2 . Prompt
code_promt = ChatPromptTemplate.from_messages([
    ("system","You are a code generator"),
    ("human","{topic}")

])


explain_promt = ChatPromptTemplate.from_messages([
    ("system","You are a helpfull assistent who explain code in simple term "),
    ("human","Expalin the following code in simple word:\n{code} ")
])

# 3. Output
parser = StrOutputParser()

#  4 . Input
topic = "Machine Learning"

# rannable Passthrough
seq = code_promt | model | parser

seq2 = RunnableParallel({
    "code": RunnablePassthrough(),
    "explaination": explain_promt | model | parser
})

chain = seq | seq2

res=chain.invoke({"topic":"Write a code for palindrome number"})

print(res['code'])
print(res['explaination'])

