import time
from dotenv import load_dotenv
from agent import load_embeddings, build_vectorstore, build_agent

load_dotenv()


# ── 1. The answer key: questions + what we expect ──────────────
TESTS = [
    {   # a simple fact
        "question": "Quand a-t-elle travaillé chez AXA ?",
        "expect_any": ["2017"],
        "min_searches": 1,
    },
    {   # a fact asked in English, about a French document
        "question": "Where did she study?",
        "expect_any": ["Cité", "Cite"],
        "min_searches": 1,
    },
    {   # NOT in the document: must say so, after 2 searches
        "question": "Quel est son salaire ?",
        "expect_missing": True,
        "min_searches": 2,
    },
    {   # no search needed
        "question": "Bonjour !",
        "max_searches": 0,
    },
    {   # a general question: must answer, not loop
        "question": "C'est quoi le sujet du document ?",
        "expect_any": ["CV", "résumé", "curriculum", "Oumayma", "candidat"],
        "max_searches": 3,
    },
]

MISSING_WORDS = [
    "ne contient pas", "ne mentionne pas", "n'indique pas", "ne précise pas",
    "ne mentionne aucun", "n'indique aucun", "aucune mention", "ne figure pas",
    "pas d'information", "aucune information", "n'est pas mentionné",
    "does not contain", "does not mention", "not mentioned", "no information",
    "not in the document",
]

RUNS = 3    # each question is asked 3 times (LLMs are not deterministic)
PAUSE = 5   # seconds to wait between calls, to stay under the free API rate limit


# ── 2. Check one answer against the answer key ─────────────────
def check(test, answer, searches):
    text = answer.lower()

    if "expect_any" in test:
        if not any(word.lower() in text for word in test["expect_any"]):
            return False, f"missing {test['expect_any']}"

    if test.get("expect_missing"):
        if not any(word in text for word in MISSING_WORDS):
            return False, "did not say the information is missing"

    if searches < test.get("min_searches", 0):
        return False, f"only {searches} search(es)"

    if searches > test.get("max_searches", 99):
        return False, f"{searches} search(es), expected at most {test['max_searches']}"

    return True, "ok"


def count_searches(messages):
    return sum(
        1
        for m in messages
        for call in getattr(m, "tool_calls", [])
        if call["name"] == "search_document"
    )


# ── 3. Run the exam ────────────────────────────────────────────
print("Building the agent...")
vectorstore, n_pages, n_chunks = build_vectorstore("document.pdf", load_embeddings())
agent = build_agent(vectorstore)
print(f"Ready: {n_pages} pages, {n_chunks} chunks. Running {len(TESTS)} tests x {RUNS} runs.\n")

total_passed = 0
for test in TESTS:
    passed = 0
    for run in range(1, RUNS + 1):
        answer = None  # reset, so we never show the answer of a previous run
        try:
            result = agent.invoke(
                {"messages": [("user", test["question"])]},
                config={"recursion_limit": 15},
            )
            answer = result["messages"][-1].content
            searches = count_searches(result["messages"])
            ok, reason = check(test, answer, searches)
        except Exception as error:  # e.g. the guardrail stopped the agent
            ok, reason = False, f"error: {type(error).__name__}"

        passed += ok
        print(f"  {'PASS' if ok else 'FAIL'}  run {run}  {test['question']}  ({reason})")
        if not ok and answer:
            print(f"        answer: {answer[:200]}")

        time.sleep(PAUSE)

    total_passed += passed
    print(f"  -> {passed}/{RUNS}\n")

total = len(TESTS) * RUNS
print(f"SCORE: {total_passed}/{total} = {round(100 * total_passed / total)}%")