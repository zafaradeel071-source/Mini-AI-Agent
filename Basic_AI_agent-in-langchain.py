from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import requests
from langchain_classic.agents import create_react_agent, AgentExecutor




load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

search_tool = DuckDuckGoSearchRun()


@tool
def get_weather_data(city: str) -> str:
    """This function fetches current weather data for a given city."""

    url = f'https://api.weatherstack.com/current?access_key=&query={city}'

    response = requests.get(url)

    return response.json()



# Step 2: Pull the ReAct prompt from LangChain Hub
# prompt = hub.pull("hwchase17/react")  # pulls the standard ReAct agent prompt


prompt = PromptTemplate(
    input_variables=["input", "tools", "tool_names", "agent_scratchpad"],
    template="""
You are an AI assistant that reasons step by step and uses tools.

Tools available:
{tools}

Format:
Question: {input}
Thought: reasoning
Action: one of [{tool_names}]
Action Input: input
Observation: result
Thought: ...
Final Answer: answer

Begin!

Question: {input}
Thought: {agent_scratchpad}
"""
)


# Step 3: Create the ReAct agent manually with the pulled prompt
agent = create_react_agent(
    llm=model,
    tools=[search_tool,get_weather_data],
    prompt=prompt
)



# Step 4: Wrap it with AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_tool,get_weather_data],
    verbose=True
)

# Step 5: invoke the agent executor
response = agent_executor.invoke({"input":"Find the capital of Islamabad ,then find it's current weather"})
print (response)