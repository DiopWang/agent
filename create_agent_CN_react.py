import re
from typing import List, Union
from langchain_classic.tools import Tool
from langchain_openai import ChatOpenAI
from langchain.tools import Tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.agents import AgentAction, AgentFinish
from langchain.agents import AgentExecutor
from langchain.agents.output_parsers import AgentOutputParser
from langchain_community.tools.tavily_search import TavilySearchResults

def create_chinese_react_agent():
    # 1) 定义工具（名字务必与提示中使用的一致）
    tavily = TavilySearchResults(max_results=3)
    tools = [
        Tool(
            name="Tavily搜索",                 # ← 跟提示与模型输出一字不差
            description="基于 Tavily 的网页搜索。",
            func=lambda q: "\n".join([r["content"] for r in tavily.invoke({"query": q})])  # 简化版
        ),
    ]

    # 2) 组装 Prompt → LLM(stop=中文观察) → 中文解析器
    prompt = ChatPromptTemplate.from_template(REACT_ZH_PROMPT)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind(stop=["\n观察:", "\n观察："])
    agent_runnable = prompt | llm | ChineseReActOutputParser()

    # 3) 建立执行器（重要：用我们自己的 agent_runnable，而不是 create_react_agent）
    agent_executor = AgentExecutor(
        agent=agent_runnable,
        tools=tools,
        max_iterations=3,
        handle_parsing_errors=True,
        verbose=False,
    )
    return agent_executor
