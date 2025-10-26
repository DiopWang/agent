import json
import time
import random
import re
import pandas as pd
from datetime import datetime
from tqdm import tqdm

def get_ans(ans):
    """get letters from answer"""
    match = re.findall(r'.*?([A-E]+(?:[、, ]+[A-E]+)*)', ans)
    if match:
        last_match = match[-1]
        return ''.join(re.split(r'[、, ，]+', last_match))
    return ''

def extract_answer_and_explanation(model_response):
    """
    get answer and explanation from model respense
    """
    answer = ""
    explanation = ""

    # get answer
    answer_match = re.search(r'答案\s*[：:]\s*([A-E](?:[,，、]\s*[A-E])*)', model_response)
    if answer_match:
        answer_text = answer_match.group(1)
        answer = ''.join(sorted(set(re.findall(r'[A-E]', answer_text))))
    # get explanation
    explanation_match = re.search(r'解析\s*[：:]\s*(.+?)(?=答案\s*[：:]|示例\s*\d+|问题\s*[：:]|$)',
                                 model_response, re.DOTALL)
    if explanation_match:
        explanation = explanation_match.group(1).strip()

    # If no answer or explanation is found
    if not answer:
        letters = re.findall(r'[A-E]', model_response)
        if letters:
            answer = ''.join(sorted(set(letters[:4])))

    if not explanation:
        # suppose the text after answer be explanation
        lines = model_response.split('\n')
        for i, line in enumerate(lines):
            if re.search(r'答案\s*[：:]\s*([A-E])', line) or re.search(r'\b([A-E])\b', line):
                if i + 1 < len(lines):
                    explanation = '\n'.join(lines[i+1:]).strip()
                break

    return answer, explanation


def evaluate_reasoning_quality(predicted_answer, correct_answer, explanation):
    """
    reasoning quality
    """
    quality_score = 0.0

    # correctness 40%
    if predicted_answer == correct_answer:
        quality_score += 0.4
    else:
        quality_score += 0.1  # a wrong answer will get basic score

    # completeness 30%
    completeness_score = evaluate_explanation_completeness(explanation)
    quality_score += completeness_score * 0.3

    # relevance 30%
    relevance_score = evaluate_explanation_relevance(explanation)
    quality_score += relevance_score * 0.3

    return min(quality_score, 1.0)

def evaluate_explanation_completeness(explanation):
    """
    completeness
    """
    if not explanation or len(explanation.strip()) < 10:
        return 0.2  # if explanation is too short

    score = 0.0

    # explanation length
    length_score = min(len(explanation) / 200, 1.0)
    score += length_score * 0.4

    # check important words
    logic_indicators = ['因为', '由于', '因此', '所以', '基于', '根据', '原因是']
    if any(indicator in explanation for indicator in logic_indicators):
        score += 0.6

    return min(score, 1.0)

def evaluate_explanation_relevance(explanation):
    if not explanation:
        return 0.0

    score = 0.0

    if any(word in explanation for word in ['选择', '选取', '确定', '认为', '因为', '由于']):
        score += 1.0

    return min(score, 1.0)

def evaluate_complexity(prompt_text):
    complexity = 0.0

    # 1. Prompt Length (60%)
    prompt_length = len(prompt_text)
    complexity += min(prompt_length / 2000, 1.0) * 0.6

    # 2. Prompt Requirement (40%)
    reasoning_indicators = [
        '步骤', '思考', '推理', '分析', '评估', '验证',
        '首先', '然后', '接着', '最后', '回溯', '修正'
    ]
    step_count = sum(1 for indicator in reasoning_indicators if indicator in prompt_text)
    complexity += min(step_count / 8, 1.0) * 0.4

    return min(complexity, 1.0)
