from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
# from langchain.chains import LLMChains
from langchain_core.runnables import RunnableParallel, RunnableLambda
# 1. Model
model = ChatGroq(model="openai/gpt-oss-120b")

#2 . Prompt
short_promt = ChatPromptTemplate.from_template(
    "Explain {topic} in 1-2 lines"
)

detail_promt = ChatPromptTemplate.from_template(
    "Explain {topic} in details"
)

# 3. Output
parser = StrOutputParser()

#  4 . Input
topic = "Machine Learning"

# Parallel Sequence

chain = RunnableParallel(
    {
    # 1 st pipe line
    "short" :RunnableLambda(lambda x: x["short"])| short_promt | model | parser,
    # 2nd pipeline
    "details" :RunnableLambda(lambda x: x["details"])|detail_promt | model |  parser
}
)



res=chain.invoke({
    "short":{"topic":"Machine Learning"},
    "details":{"topic":"Deep Learning"}
})

# print(res)

print(res["short"])
print(res["details"])