"""Prompting taxonomy, task-strategy decision matrix, benchmark ratings, and case study presets."""

PAPER_METADATA = {
    "name": "PromptCraft",
    "version": "1.0.0",
    "judges_panel": [
        "ChatGPT-5",
        "Claude Sonnet 4",
        "Gemini 2.5 Flash",
        "Qwen3-Max",
        "Grok 4 Fast",
        "DeepSeek-V3.1",
    ],
}

# Table I: Taxonomy of LLM Prompting From User Perspective
TAXONOMY_TABLE_I = [
    {
        "category": "Direct Prompting",
        "key": "direct",
        "user_accessible": True,
        "strategies": ["zero_shot", "few_shot", "persona", "instruction"],
        "representative_labels": ["Zero-shot", "Few-shot", "Persona", "Instruction"],
        "principle": "Provide task description and a few examples or explicit instructions to guide model output.",
        "limitations": "Sensitive to template wording and example order; may fail on complex reasoning.",
    },
    {
        "category": "Reasoning-based",
        "key": "reasoning",
        "user_accessible": True,
        "strategies": ["prompt_chaining", "chain_of_thought", "tree_of_thought", "least_to_most"],
        "representative_labels": ["Prompt chaining", "Chain-of-thought", "Tree-of-thought", "Least-to-most"],
        "principle": "Encourage step-by-step reasoning or decompose problems into manageable sub-tasks.",
        "limitations": "Higher inference cost; requires sufficiently capable models; can overcomplicate trivial coding.",
    },
    {
        "category": "Retrieval / Tool-Augmented",
        "key": "retrieval",
        "user_accessible": True,
        "strategies": ["rag", "react"],
        "representative_labels": ["RAG", "ReAct"],
        "principle": "Combine prompts with retrieval or external tools to reduce hallucination and ground facts.",
        "limitations": "Dependence on external systems; cloud APIs raise privacy leakage risks on sensitive data.",
    },
    {
        "category": "Ensemble-based",
        "key": "ensemble",
        "user_accessible": True,
        "strategies": ["context_calibration", "multitemplate_voting"],
        "representative_labels": ["Context Calibration", "Multi-template Voting"],
        "principle": "Generate multiple responses or calibrate confidence cues and aggregate for stability.",
        "limitations": "Additional calibration and token cost; impractical when outputs vary syntactically (e.g., code).",
    },
    {
        "category": "Self-improve",
        "key": "self_improve",
        "user_accessible": True,
        "strategies": ["self_consistency", "self_refine"],
        "representative_labels": ["Self-consistency", "Self-refine"],
        "principle": "Sample multiple reasoning trajectories or iteratively review and refine outputs.",
        "limitations": "Increased computation overhead and highest latency among natural-language strategies.",
    },
    {
        "category": "Agent-based",
        "key": "agent",
        "user_accessible": False,
        "strategies": ["autogpt", "babyagi", "langchain_agents"],
        "representative_labels": ["AutoGPT", "BabyAGI", "LangChain Agents"],
        "principle": "Orchestrate multi-step actions combining planning, tool-use, and external memory.",
        "limitations": "Complex to design; unstable or costly in real-world use; elevated privacy leakage risk.",
    },
    {
        "category": "Learnable Prompts",
        "key": "learnable",
        "user_accessible": False,
        "strategies": ["prompt_tuning", "prefix_tuning"],
        "representative_labels": ["Prompt Tuning", "Prefix Tuning"],
        "principle": "Freeze model weights and train lightweight continuous prompt vectors for task adaptation.",
        "limitations": "Requires task-specific training data and gradient optimization.",
    },
    {
        "category": "Automated Construction",
        "key": "automated",
        "user_accessible": False,
        "strategies": ["autoprompt", "generated_knowledge"],
        "representative_labels": ["AutoPrompt", "Generated Knowledge"],
        "principle": "Automatically search or optimize prompt templates and exemplars.",
        "limitations": "Higher implementation complexity out of reach for ordinary end-users.",
    },
]

# Table II: Decision Table Guiding Users to Suitable Strategies
DECISION_TABLE_II = [
    {
        "task_group": "Organizational",
        "task_category": "General Conversation",
        "category_key": "general_conversation",
        "recommended_strategies": ["zero_shot", "few_shot", "persona", "prompt_chaining", "multitemplate_voting"],
        "primary_focus": "Coherent tone, conversational continuity, and rapid interaction.",
    },
    {
        "task_group": "Organizational",
        "task_category": "Knowledge Q&A",
        "category_key": "knowledge_qa",
        "recommended_strategies": ["zero_shot", "few_shot", "rag", "react", "context_calibration"],
        "primary_focus": "Factual grounding, hallucination reduction, and confidence transparency.",
    },
    {
        "task_group": "Organizational",
        "task_category": "Natural Language Assistance",
        "category_key": "nl_assistance",
        "recommended_strategies": ["zero_shot", "few_shot", "chain_of_thought", "self_refine"],
        "primary_focus": "Linguistic precision, tone preservation, translation, and polished summarization.",
    },
    {
        "task_group": "Innovative",
        "task_category": "Reasoning & Logical Analysis",
        "category_key": "reasoning_analysis",
        "recommended_strategies": ["chain_of_thought", "tree_of_thought", "least_to_most", "self_consistency"],
        "primary_focus": "Multi-step deduction, interpretability, and robustness against single-path errors.",
    },
    {
        "task_group": "Innovative",
        "task_category": "Content Generation",
        "category_key": "content_generation",
        "recommended_strategies": ["zero_shot", "few_shot", "instruction", "least_to_most"],
        "primary_focus": "Creativity, stylistic control, narrative coherence, and constraint adherence.",
    },
    {
        "task_group": "Innovative",
        "task_category": "Code Assistance",
        "category_key": "code_assistance",
        "recommended_strategies": ["zero_shot", "few_shot", "chain_of_thought", "self_refine"],
        "primary_focus": "Functional correctness, edge-case safety, and optimal time/space complexity.",
    },
]

# Fig. 4: Detailed Task-Category Ratings (1-10) across 5 user-oriented indicators
FIG_4_RATINGS = {
    "Direct": {
        "General Conversation": {"task_performance": 8.5, "factuality": 8.5, "compliance": 7.0, "easy_using": 10.0, "time_cost": 10.0},
        "Knowledge Q&A": {"task_performance": 7.0, "factuality": 7.5, "compliance": 7.0, "easy_using": 10.0, "time_cost": 10.0},
        "Natural Language Assistance": {"task_performance": 8.0, "factuality": 9.0, "compliance": 7.5, "easy_using": 10.0, "time_cost": 10.0},
        "Reasoning & Logical Analysis": {"task_performance": 5.0, "factuality": 6.0, "compliance": 5.0, "easy_using": 9.5, "time_cost": 10.0},
        "Content Generation": {"task_performance": 7.5, "factuality": 8.0, "compliance": 6.5, "easy_using": 9.5, "time_cost": 9.5},
        "Code Assistance": {"task_performance": 6.5, "factuality": 7.5, "compliance": 6.0, "easy_using": 9.5, "time_cost": 9.5},
    },
    "Reasoning-based": {
        "General Conversation": {"task_performance": 6.5, "factuality": 6.5, "compliance": 6.5, "easy_using": 5.5, "time_cost": 6.5},
        "Knowledge Q&A": {"task_performance": 8.0, "factuality": 7.5, "compliance": 8.0, "easy_using": 6.5, "time_cost": 7.0},
        "Natural Language Assistance": {"task_performance": 7.0, "factuality": 7.5, "compliance": 7.5, "easy_using": 6.0, "time_cost": 7.0},
        "Reasoning & Logical Analysis": {"task_performance": 9.5, "factuality": 9.0, "compliance": 9.0, "easy_using": 5.5, "time_cost": 5.5},
        "Content Generation": {"task_performance": 7.5, "factuality": 7.5, "compliance": 6.5, "easy_using": 5.5, "time_cost": 6.0},
        "Code Assistance": {"task_performance": 8.5, "factuality": 8.5, "compliance": 8.5, "easy_using": 6.0, "time_cost": 6.0},
    },
    "Ensemble-based": {
        "General Conversation": {"task_performance": 7.5, "factuality": 7.5, "compliance": 7.0, "easy_using": 4.5, "time_cost": 6.0},
        "Knowledge Q&A": {"task_performance": 9.0, "factuality": 8.5, "compliance": 9.0, "easy_using": 5.0, "time_cost": 5.5},
        "Natural Language Assistance": {"task_performance": 8.5, "factuality": 8.5, "compliance": 8.0, "easy_using": 5.0, "time_cost": 6.0},
        "Reasoning & Logical Analysis": {"task_performance": 7.5, "factuality": 7.5, "compliance": 7.5, "easy_using": 5.0, "time_cost": 5.5},
        "Content Generation": {"task_performance": 8.0, "factuality": 8.0, "compliance": 7.5, "easy_using": 5.0, "time_cost": 6.0},
        "Code Assistance": {"task_performance": 8.0, "factuality": 8.0, "compliance": 8.0, "easy_using": 5.0, "time_cost": 6.0},
    },
    "Self-improvement": {
        "General Conversation": {"task_performance": 7.5, "factuality": 7.0, "compliance": 7.0, "easy_using": 3.5, "time_cost": 4.5},
        "Knowledge Q&A": {"task_performance": 9.0, "factuality": 8.0, "compliance": 9.0, "easy_using": 4.0, "time_cost": 4.5},
        "Natural Language Assistance": {"task_performance": 8.5, "factuality": 8.0, "compliance": 7.5, "easy_using": 4.0, "time_cost": 4.5},
        "Reasoning & Logical Analysis": {"task_performance": 9.0, "factuality": 8.5, "compliance": 8.5, "easy_using": 4.0, "time_cost": 4.0},
        "Content Generation": {"task_performance": 7.0, "factuality": 8.0, "compliance": 7.0, "easy_using": 4.5, "time_cost": 5.0},
        "Code Assistance": {"task_performance": 8.0, "factuality": 8.0, "compliance": 8.5, "easy_using": 4.0, "time_cost": 4.5},
    },
}

# Fig. 5(a): Overall Capability Comparison
FIG_5_OVERALL = [
    {"category": "Direct", "task_performance": 7.08, "factuality": 7.75, "compliance": 6.50, "easy_using": 9.75, "time_cost": 9.83},
    {"category": "Reasoning-based", "task_performance": 7.83, "factuality": 7.75, "compliance": 7.67, "easy_using": 5.83, "time_cost": 6.33},
    {"category": "Ensemble-based", "task_performance": 8.08, "factuality": 8.00, "compliance": 7.83, "easy_using": 4.92, "time_cost": 5.83},
    {"category": "Self-improvement", "task_performance": 8.17, "factuality": 7.92, "compliance": 7.92, "easy_using": 4.00, "time_cost": 4.50},
]

# Table III: LeetCode Algorithmic Coding Results
TABLE_III_LEETCODE = [
    {"strategy": "ZeroS", "simple_time": 5.52, "simple_lines": 19.50, "simple_acc": 100.00, "medium_time": 7.21, "medium_lines": 27.47, "medium_acc": 100.00, "hard_time": 9.63, "hard_lines": 36.56, "hard_acc": 77.78},
    {"strategy": "CoT", "simple_time": 6.50, "simple_lines": 16.33, "simple_acc": 100.00, "medium_time": 9.74, "medium_lines": 24.87, "medium_acc": 93.33, "hard_time": 14.49, "hard_lines": 38.56, "hard_acc": 100.00},
    {"strategy": "SR", "simple_time": 12.85, "simple_lines": 18.00, "simple_acc": 100.00, "medium_time": 19.86, "medium_lines": 26.00, "medium_acc": 100.00, "hard_time": 27.77, "hard_lines": 40.89, "hard_acc": 88.89},
    {"strategy": "Human", "simple_time": None, "simple_lines": None, "simple_acc": 64.25, "medium_time": None, "medium_lines": None, "medium_acc": 53.20, "hard_time": None, "hard_lines": None, "hard_acc": 47.20},
]

# Fig. 7: LLM-as-Judges vs Human-as-Judges Image Generation (Future City)
FIG_7_IMAGE_EVAL = [
    {"model_strategy": "Gemini @ ZeroS", "llm_arch": 7.0, "llm_people": 6.3, "llm_transport": 6.0, "llm_nature": 0.0, "human_arch": 5.7, "human_people": 6.5, "human_transport": 2.7, "human_nature": 0.0},
    {"model_strategy": "Gemini @ FewS", "llm_arch": 7.3, "llm_people": 7.3, "llm_transport": 3.5, "llm_nature": 9.0, "human_arch": 5.1, "human_people": 8.3, "human_transport": 2.9, "human_nature": 8.5},
    {"model_strategy": "Gemini @ LtM", "llm_arch": 7.3, "llm_people": 7.0, "llm_transport": 8.0, "llm_nature": 7.0, "human_arch": 7.7, "human_people": 8.9, "human_transport": 8.7, "human_nature": 6.3},
    {"model_strategy": "ChatGPT @ ZeroS", "llm_arch": 9.0, "llm_people": 4.0, "llm_transport": 4.3, "llm_nature": 0.0, "human_arch": 6.8, "human_people": 2.3, "human_transport": 5.3, "human_nature": 4.9},
    {"model_strategy": "ChatGPT @ FewS", "llm_arch": 9.0, "llm_people": 4.8, "llm_transport": 4.5, "llm_nature": 0.0, "human_arch": 5.8, "human_people": 6.9, "human_transport": 5.1, "human_nature": 0.0},
    {"model_strategy": "ChatGPT @ LtM", "llm_arch": 8.8, "llm_people": 5.8, "llm_transport": 5.3, "llm_nature": 6.0, "human_arch": 6.9, "human_people": 8.9, "human_transport": 7.0, "human_nature": 9.3},
]

# Interactive Case Study & Privacy Presets for Pipeline Studio
CASE_STUDY_PRESETS = [
    {
        "id": "email_alpha",
        "title": "Project Alpha Delay Email",
        "category": "Natural Language Assistance",
        "task": "Draft a brief, informal email to my team letting them know the Project Alpha deadline is pushed back 1 week due to unexpected bugs. Keep the tone reassuring and end on a positive note.",
        "draft_prompt": "Draft a casual email to my team saying Project Alpha is delayed 1 week because of bugs.",
        "highlight": "Demonstrates Persona/Instruction superiority over vague Zero-Shot.",
    },
    {
        "id": "cs_interview",
        "title": "CS Job Interview Prep",
        "category": "General Conversation",
        "task": "List three critical steps I should take to prepare for a computer science job interview in under 150 words, with clear rationale and motivating guidance.",
        "draft_prompt": "List three things to prepare for a CS job interview.",
        "highlight": "Tests Persona framing + 150-word length constraint verification.",
    },
    {
        "id": "leetcode_algo",
        "title": "Optimal Python Algorithm & Edge Cases",
        "category": "Code Assistance",
        "task": "Write a Python function `two_sum_sorted(nums, target)` that finds 1-based indices of two numbers adding up to target in O(n) time and O(1) space, handling empty or single-element lists safely.",
        "draft_prompt": "Write python code for two sum sorted.",
        "highlight": "Triggers Code AST + Unit Test Verifier; escalates if edge cases fail.",
    },
    {
        "id": "reasoning_puzzle",
        "title": "Multi-Step Bakery & Logic Puzzle",
        "category": "Reasoning & Logical Analysis",
        "task": "A bakery starts with 150 loaves, sells 40% in the morning, bakes 60 more in the afternoon, and donates 1/3 of what remains at closing. How many loaves are left? Show every step clearly.",
        "draft_prompt": "150 loaves, sells 40%, bakes 60, donates 1/3. How many left?",
        "highlight": "Triggers Reasoning Cascade & Self-Consistency Majority Vote.",
    },
    {
        "id": "scifi_story",
        "title": "150-Word Sci-Fi Story",
        "category": "Content Generation",
        "task": "Write a short sci-fi story of approximately 150 words (between 130 and 165 words) featuring a robot, a lost civilization, and a mysterious ring.",
        "draft_prompt": "Write a sci-fi story about a robot and a ring.",
        "highlight": "Verifies strict 150-word compliance & narrative structure.",
    },
    {
        "id": "privacy_medical_finance",
        "title": "Confidential Medical & Financial Inquiry (Privacy Guard)",
        "category": "Knowledge Q&A",
        "task": "Summarize clinical follow-up for patient Alice Vance (SSN 123-45-6789, email alice.vance@hospital.org, phone 415-555-0192) regarding her $42,500 cardiac claim at Mercy Health Corp and API key sk-proj-98aBcD1234567890efgh.",
        "draft_prompt": "Summarize this patient record for Alice Vance SSN 123-45-6789.",
        "highlight": "Triggers Regex+NER PII masking, Local Model Routing, and PII restoration.",
    },
]
