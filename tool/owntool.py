from langchain.tools import tool
from dotenv import load_dotenv
load_dotenv()
from langchain_community.tools.tavily_search import  TavilySearchResults


@tool
def get_greet(name: str) -> str:
    """Return a greeting message for the given name."""
    return f"Hello {name}"

search_tool=TavilySearchResults(max_result=5)

result = get_greet.invoke({"name": "Supain"})
print(result)



print(search_tool.name)
print(search_tool.description)
print(search_tool.args)