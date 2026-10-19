"""Prompt templates, system messages, few-shot examples, and JSON schemas for:
1. Response generation with selective citations ([0], [1], [NO_CITE]).
2. Citation verification to filter ungrounded citations.
3. Prospective Reflection: topic memory extraction and Add/Merge consolidation.
4. LongMemEval benchmark evaluation judge (RMM Appendix D.3).
"""

# ==============================================================================
# 1. Response Generation Prompts
# ==============================================================================

RESPOND_SYSTEM = """You are a helpful, empathetic, and attentive personal AI assistant.
You have access to retrieved memories from previous conversations with the user.
Follow these guidelines carefully:
1. Use relevant retrieved memories to personalize your response, recall user preferences, facts, or past events.
2. Every time you use information from a retrieved memory, you MUST cite it immediately using its bracketed index, e.g. [0] or [1, 2].
3. Only cite memories that directly support facts stated in your response. Do NOT cite memories you did not actually use.
4. If no retrieved memories are relevant to the user's message, answer naturally and do not cite anything, or use [NO_CITE].
5. Never invent or hallucinate facts that contradict the retrieved memories or user statements."""

def format_memories(memories: list[dict], max_turn_chars: int = 600) -> str:
    """Format retrieved memories into a numbered block for prompt insertion."""
    if not memories:
        return "(No past memories retrieved)"
    formatted = []
    for i, m in enumerate(memories):
        summary = m.get("summary", "").strip()
        dates = ", ".join(m.get("dates", []))
        turns = m.get("turns", [])
        turn_lines = []
        for t in turns:
            content = t.get("content", "").strip()
            if len(content) > max_turn_chars:
                content = content[:max_turn_chars] + "..."
            turn_lines.append(f"  {t.get('role', 'speaker').capitalize()}: {content}")
        block = f"[{i}] Topic: {summary}"
        if dates:
            block += f" (Dates: {dates})"
        if turn_lines:
            block += "\nRaw Context:\n" + "\n".join(turn_lines)
        formatted.append(block)
    return "\n\n".join(formatted)


def respond_user_prompt(query: str, formatted_memories: str, now: str) -> str:
    """Compose the user prompt turn with retrieved memories and current time."""
    return f"""Current date and time: {now}

--- Retrieved Memories ---
{formatted_memories}
--------------------------

User Message: {query}

Reply to the user, citing relevant memories by bracketed index (e.g. [0]) where appropriate:"""


# ==============================================================================
# 2. Citation Verification Prompts
# ==============================================================================

VERIFY_SYSTEM = """You are a strict citation verification evaluator.
Given a user query, an assistant reply, and the candidate memories that the assistant cited, determine which memories the reply ACTUALLY used or relied upon.
A memory is considered 'used' ONLY IF specific facts or context from that memory directly influenced the content of the reply.
If a citation was gratuitous, irrelevant, or not reflected in the reply, do NOT include it.
Respond with a JSON object containing a 'used' array of integer memory indices."""

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "used": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "Indices of candidate memories genuinely used in the reply",
        }
    },
    "required": ["used"],
}


def verify_user_prompt(query: str, reply: str, cited_memories: list[tuple[int, dict]]) -> str:
    """Prompt for verifying which cited memories were truly referenced."""
    mem_lines = []
    for idx, mem in cited_memories:
        summary = mem.get("summary", "").strip()
        mem_lines.append(f"[{idx}] {summary}")
    mems_text = "\n".join(mem_lines) if mem_lines else "(None)"
    return f"""User Query: {query}

Assistant Reply: {reply}

Candidate Memories Cited:
{mems_text}

Which memory indices were genuinely used in the reply? Return JSON with key "used"."""


# ==============================================================================
# 3. Prospective Reflection Prompts (Topic Extraction & Add/Merge)
# ==============================================================================

EXTRACT_SYSTEM = """You are a memory extraction specialist for a personalized AI dialogue agent.
Your task is to analyze the dialogue session and extract salient, persistent personal facts, preferences, plans, relationships, or attributes about the user.
Guidelines:
1. Focus on enduring user facts (e.g., user's job, hobbies, family, location, goals, preferences, recurring topics).
2. Do NOT extract ephemeral small-talk, greetings, or trivial conversational filler.
3. Express each memory as a concise, third-person declarative summary starting with "User", using only facts stated in this conversation.
4. Return a JSON object with a 'memories' list of extracted topic summaries."""

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "memories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Concise declarative summary of the user fact/topic",
                    }
                },
                "required": ["summary"],
            },
        }
    },
    "required": ["memories"],
}


def extract_user_prompt(session_text: str, date: str) -> str:
    """Prompt asking LLM to extract topic memories from session dialogue."""
    return f"""Dialogue Session Date: {date}

--- Conversation History ---
{session_text}
----------------------------

Extract enduring user memories from this conversation. Output JSON with key "memories"."""


ADD_MERGE_SYSTEM = """You are a memory consolidation module.
You are given a newly extracted memory summary about the user, along with existing candidate memories retrieved from the memory bank.
Decide whether to:
- "Add": The new memory is about a distinct topic or a completely new fact not covered by existing memories.
- "Merge": The new memory updates, clarifies, or extends one of the existing candidate memories.

Rules:
1. If the new memory is about an existing topic, merge them into a single coherent summary that combines both facts.
2. Do NOT merge unrelated facts. Only merge if they share the exact same entity, project, or topic.
3. Return JSON with:
   - "action": "Add" or "Merge"
   - "target_id": (required if Merge) the id of the candidate memory to merge with
   - "new_summary": (required if Merge) the updated combined summary"""

ADD_MERGE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["Add", "Merge"]},
        "target_id": {"type": "string", "description": "Candidate memory ID if merging"},
        "new_summary": {"type": "string", "description": "Consolidated summary if merging"},
    },
    "required": ["action"],
}


def add_merge_user_prompt(new_fact: str, candidates: list[dict]) -> str:
    """Prompt for deciding Add vs. Merge against existing candidates."""
    cand_lines = []
    for c in candidates:
        cid = c.get("id", "")
        summary = c.get("summary", "")
        cand_lines.append(f"- ID `{cid}`: {summary}")
    cands_text = "\n".join(cand_lines) if cand_lines else "(No existing memories)"
    return f"""New Extracted Memory:
"{new_fact}"

Existing Candidate Memories:
{cands_text}

Should this memory be added as a new entry ("Add") or merged into an existing candidate ("Merge")?
Return JSON adhering to schema."""


# ==============================================================================
# 4. LongMemEval Benchmark Judge Prompts (RMM Appendix D.3)
# ==============================================================================

JUDGE_SYSTEM = """You are an accurate and objective judge assessing the correctness of answers in a long-term memory benchmark.
You will be provided with a Question, the Ground Truth Answer, and the Model Response.
Determine whether the Model Response correctly answers the question according to the Ground Truth Answer.
Respond ONLY with "yes" if the answer is correct, or "no" if it is incorrect or missing the key information."""


def judge_user_prompt(question: str, answer: str, response: str) -> str:
    """Format the question, ground truth, and response for benchmark judging."""
    return f"""Question: {question}

Ground Truth Answer: {answer}

Model Response: {response}

Does the Model Response correctly answer the Question based on the Ground Truth Answer?
Answer "yes" or "no":"""
