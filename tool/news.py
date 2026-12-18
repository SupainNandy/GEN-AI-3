from dotenv import load_dotenv
load_dotenv()

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

model = ChatGroq(model="openai/gpt-oss-120b")


search_tool = TavilySearchResults(max_result=5)

promt= ChatPromptTemplate.from_template("""
    You are helpfull assistant

    summerize the following news into clear bullet points
    {news}
""")


chain = promt | model | StrOutputParser()

news_res=search_tool.run("Latest ai news of 2026")

result  = chain.invoke({"news":news_res})

print(result)

