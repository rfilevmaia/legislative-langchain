"""
core/prompts.py — Shared ReAct prompt templates for all specialist agents.

Each agent receives the same structural format but a different system preamble
that scopes its domain, available tools, and decision rules.
The /no_think suffix is appended to suppress Qwen3's thinking mode and get
direct, fast responses — consistent with how nlp_local.py calls Ollama.
"""

from langchain_core.prompts import PromptTemplate

# ---------------------------------------------------------------------------
# Base ReAct template (Ollama / Qwen-compatible)
# ---------------------------------------------------------------------------
# The /no_think suffix on the scratchpad line disables Qwen3 chain-of-thought
# tokens, keeping responses compact and within num_predict budget.

REACT_TEMPLATE = """{role_description}

You have access to the following tools:
{tools}

Tool names (use EXACTLY these strings in Action):
{tool_names}

DECISION RULES:
{decision_rules}

Use the following format strictly:

Question: the input question or task you must complete
Thought: what you need to do next /no_think
Action: tool_name
Action Input: {{"start_date": "2024-06-01", "end_date": "2024-06-07"}}
Observation: tool result
... (repeat Thought/Action/Observation as needed)
Thought: I now have enough information to answer /no_think
Final Answer: complete, concise answer in Portuguese

Question: {input}
Thought: {agent_scratchpad}"""


def make_prompt(role_description: str, decision_rules: str) -> PromptTemplate:
    """
    Builds a PromptTemplate for a specialist agent by injecting its role and rules.

    Args:
        role_description: One-paragraph description of the agent's domain and purpose.
        decision_rules:   Numbered list of rules governing tool selection and ordering.

    Returns:
        PromptTemplate ready for create_react_agent().
    """
    filled = REACT_TEMPLATE.replace("{role_description}", role_description)
    filled = filled.replace("{decision_rules}", decision_rules)
    return PromptTemplate.from_template(filled)
