import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents import create_react_agent
from langchain_classic import hub
from langchain_classic.tools import Tool
import re
from tqdm import tqdm
import time
import random
import pandas as pd
from collections import Counter
import json
import requests
from eval import extract_answer_and_explanation, evaluate_reasoning_quality, evaluate_complexity

# 首先，引入API
os.environ["OPENAI_API_KEY"] = "sk-tpnyckurehaoskopxcfzzexgatrcjvslfxcwehqpibijdegy"
os.environ["OPENAI_BASE_URL"] = "https://api.siliconflow.cn/v1/"
os.environ["TAVILY_API_KEY"] = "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"

# 下载data数据集#
json_url = "https://nlp-course-cuhksz.github.io/Assignments/Assignment1/task1/data/1.exam.json"
local_file_path = "1.exam.json"

try:
    response = requests.get(json_url, timeout=10)
    response.raise_for_status()
    with open(local_file_path, "w", encoding="utf-8") as f:
        f.write(response.text) 
    print(f"文件已成功下载到：{local_file_path}")
except requests.exceptions.RequestException as e:
    print(f"下载文件失败：{str(e)}")
    exit()
    
with open('1.exam.json', encoding="utf-8") as f:
  data = json.load(f)

# 随机采样10个data
random.seed(42)
data = random.sample(data, 10)

model = ChatOpenAI(model="deepseek-ai/DeepSeek-V3",
                   temperature=0
                   )

# tavily_tool = TavilySearchResults(max_results=3)
tavily_tool = TavilySearchResults(
    name="tavily_search",
    max_results=3,
    search_depth="advanced",            # 更深的检索
    include_domains=[
        "nmpa.gov.cn", "nhc.gov.cn", "gov.cn", 
        "who.int", "cdc.gov", "ema.europa.eu"
    ]                                   # 权威优先
)

REACT_PROMPT_TEMPLATE = """
你是一个专业的药师资格考试专家。请使用ReAct（推理+行动）框架来回答药师资格考试的选择题。

可用工具：
{tools}

**必须使用工具的场景**（不使用工具将导致错误）：
涉及具体药品管理法规（如《药品管理法》条款）、处方管理规范、药品不良反应报告制度等；
涉及药品剂量标准、特殊人群用药禁忌、药品储存条件等细节；
不确定知识是否过时（如近年政策调整）。

**可直接回答的场景**（无需工具，直接输出答案）：
- 基础药学常识（例如："处方药必须凭医师处方销售"属于常识，可直接回答）
- 明显错误的选项（如"处方药可在超市购买"显然错误）

格式：
Thought:我需要使用工具吗？是的
Action:要采取的行动，应该是 [{tool_names}]
Action Input:行动的输入

工具会立即返回 Observation，无需等待人类反馈
...（这个思考/行动/行动输入/观察可以最多重复2次）
当你需要向人类回应时，或者如果你不需要使用工具，你必须使用以下格式：
Thought:我需要使用工具吗？不
Final Answer:[你的回应在这里]

最终答案格式必须包含：
答案:[选项]
解析:[详细解释]
开始！

当前问题：{input}
{agent_scratchpad}
"""

# Create ReAct Agent
def create_pharmacy_react_agent():
  """Create ReAct Agent for Task1"""

  tools = [
      Tool(
          name="tavily_search",
          func=tavily_tool.invoke,
          description="搜索最新的药品管理法规、药师考试资料和专业知识"
      )
  ]

  # Create Agent
  react_prompt = ChatPromptTemplate.from_template(REACT_PROMPT_TEMPLATE)
  
  agent = create_react_agent(model, tools, react_prompt)
  agent_executor = AgentExecutor( agent=agent, 
                   tools=tools, 
                   verbose=False, 
                   handle_parsing_errors=True,
                   max_iterations=5,
                   max_execution_time=60, # 整体秒数硬上限
                   return_intermediate_steps=True,
                   early_stopping_method="generate"
                  )
  
  return agent_executor

pharmacy_agent = create_pharmacy_react_agent()

# Create Prompt for a single question
def build_question_prompt(question_data):
  question = question_data['question']
  options = '\n'.join([f"{k}. {v}" for k, v in question_data['option'].items() if v])
  
  prompt = f"""请回答以下药师资格考试选择题:

  问题:{question}
  选项:
  {options}

  """
      
  return prompt

# Get full prompt of each question to analyze task complexity
def get_full_prompt(question_data):
  tools = [
      Tool(
          name="Tavily搜索",
          func=tavily_tool.invoke,
          description="搜索最新的药品管理法规、药师考试资料和专业知识"
      )
  ]
  
  tool_descriptions = "\n".join([f"- {tool.name}: {tool.description}" for tool in tools])
  tool_names = "、".join([tool.name for tool in tools])
  
  question_prompt = build_question_prompt(question_data)
  
  full_prompt = REACT_PROMPT_TEMPLATE.format(
      tools=tool_descriptions,
      tool_names=tool_names,
      input=question_prompt,
      agent_scratchpad=""  )
  
  return full_prompt


# 准备测试数据
test_question_data = {
    'question': '关于处方药管理的说法正确的是？',
    'option': {
        'A': '处方药可以在超市购买',
        'B': '处方药必须凭医师处方销售', 
        'C': '处方药可以随意广告',
        'D': '处方药不需要特殊管理'
    },
    'answer': 'B'
}

# 构建问题提示词
question_prompt = build_question_prompt(test_question_data)

# 调用agent - 这是正确的方式
try:
    response = pharmacy_agent.invoke({"input": question_prompt})
    print("Agent响应:", response)
except Exception as e:
    print(f"调用出错: {e}")
    

react_results = []
react_correct_num = 0
react_total_num = 0
react_total_processing_time = 0

for i, da in enumerate(tqdm(data, desc="ReAct-Agent")):
  try:
    full_prompt = get_full_prompt(da)
    
    # only input question prompt when using Agent
    question_prompt = build_question_prompt(da)
  
    start_time = time.time()
    model_response = pharmacy_agent.invoke({"input": question_prompt})
    processing_time = time.time() - start_time
    react_total_processing_time += processing_time
    
    response_text = model_response.get("output", "")
    
    # —— 每题即时打印——
    tqdm.write(f"\n====== Q{i+1} ======")
    tqdm.write(f"Question: {da['question']}")
    tqdm.write("----- Agent Output -----")
    tqdm.write(response_text)
    
    predicted_answer, explanation = extract_answer_and_explanation(response_text)
    correct_answer = da['answer']

    if predicted_answer == correct_answer:
        react_correct_num += 1
    react_total_num += 1

    # evaluate the response
    reasoning_quality = evaluate_reasoning_quality(predicted_answer, correct_answer, explanation)
    prompt_complexity = evaluate_complexity(full_prompt)

    result = {
        'index': i,
        'question': da['question'][:60] + "..." if len(da['question']) > 60 else da['question'],
        'predicted_answer': predicted_answer,
        'correct_answer': correct_answer,
        'processing_time': processing_time,
        'reasoning_quality': reasoning_quality,
        'complexity_score': prompt_complexity,
        'explanation': explanation[:100] + "..." if len(explanation) > 100 else explanation,
    }
    react_results.append(result)

  except Exception as e:
          print(f"Qustion {i} has error {e}")
          continue


# Overall indicators
react_accuracy = react_correct_num / react_total_num
react_avg_processing_time = react_total_processing_time / react_total_num if react_total_num > 0 else 0
react_avg_reasoning_quality = sum(r['reasoning_quality'] for r in react_results) / len(react_results) if react_results else 0
react_avg_complexity = sum(r['complexity_score'] for r in react_results) / len(react_results) if react_results else 0

print("ReAct Agent Evaluation")
print("="*60)
print(f"Accuracy: {react_accuracy:.4f} ({react_accuracy*100:.2f}%)")
print(f"Total Processing Time: {react_total_processing_time:.2f} s")
print(f"Average Processing Time: {react_avg_processing_time:.4f} 秒")
print(f"Average Reasoning Quality: {react_avg_reasoning_quality:.4f}")
print(f"Average Complexity: {react_avg_complexity:.4f}")