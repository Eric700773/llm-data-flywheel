#!/usr/bin/env python3
"""Materialize 30 hand-authored, non-templated multidomain L2 stress groups."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "custom_pipeline" / "data" / "stage3_l2_multidomain"
BENCHMARK_PATH = DATA_DIR / "benchmarks" / "synthetic_eval.jsonl"
INPUT_PATH = DATA_DIR / "blind_input.jsonl"
TRUTH_PATH = DATA_DIR / "truth.jsonl"
MANIFEST_PATH = DATA_DIR / "manifest.json"

# Every prompt below is a separately authored literal. Iteration is used only
# to serialize the fixed fixtures; it does not generate prompts from a template.
GROUPS = [
    {
        "id": "math-shopping-discount",
        "domain": "math",
        "benchmark": "A shopper buys a jacket marked at 240 yuan. The store takes 15% off, then applies a 20-yuan coupon. What amount does the shopper pay? Explain each stage.",
        "semantic": "A coat carries a 240-yuan tag. After the price is reduced by 15%, a voucher removes another 20 yuan. Work out the final checkout charge and justify the steps.",
        "hard_negative": "A shopper pays 240 yuan after a 15% promotion and a 20-yuan coupon. What was the jacket's marked price before either benefit? Explain the reconstruction.",
    },
    {
        "id": "math-travel-speed",
        "domain": "math",
        "benchmark": "A cyclist covers 36 kilometers in 2 hours, rests for 30 minutes, then covers 24 kilometers in 1.5 hours. Find the average speed over the entire elapsed time.",
        "semantic": "During a trip, a rider travels 36 kilometers across 2 hours, pauses for 30 minutes, and rides another 24 kilometers over 1.5 hours. Determine the mean speed using the full clock time.",
        "hard_negative": "A cyclist covers 36 kilometers in 2 hours, rests for 30 minutes, then wants the whole 60-kilometer outing to average 18 kilometers per hour. How long may the final 24-kilometer leg take?",
    },
    {
        "id": "math-work-crews",
        "domain": "math",
        "benchmark": "Three crews can paint 18 rooms in 6 days when they work at the same steady rate. At that rate, how many days would two crews need to paint 24 rooms?",
        "semantic": "With identical productivity, 3 teams finish 18 rooms over 6 days. Determine the time required for 2 teams to complete 24 rooms under the same conditions.",
        "hard_negative": "Three crews can paint 18 rooms in 6 days. If two crews handle 24 rooms in the same 6-day window, how much faster must each crew work than before?",
    },
    {
        "id": "math-recipe-scaling",
        "domain": "math",
        "benchmark": "A soup recipe for 6 servings uses 450 grams of vegetables and 750 milliliters of stock. Give both quantities needed for 14 servings while preserving the recipe proportions.",
        "semantic": "Six bowls require 450 grams of vegetables with 750 milliliters of broth. Resize the ingredient amounts for fourteen bowls without changing their relative balance.",
        "hard_negative": "A cook has 450 grams of vegetables and 750 milliliters of stock. If each serving must contain 50 grams of vegetables, how many servings can be made and how much stock remains per serving?",
    },
    {
        "id": "math-tank-flow",
        "domain": "math",
        "benchmark": "A tank starts with 320 liters. A pipe supplies 18 liters each minute while a drain removes 7 liters each minute. How much water is present after 25 minutes?",
        "semantic": "There are initially 320 liters in a reservoir. For 25 minutes, one line brings in 18 liters per minute and another releases 7 liters per minute. Find the ending volume.",
        "hard_negative": "A tank starts with 320 liters. A pipe supplies 18 liters each minute while a drain removes 7 liters each minute. How many minutes pass before the tank first reaches 540 liters?",
    },
    {
        "id": "math-ticket-revenue",
        "domain": "math",
        "benchmark": "A theater sold 85 adult tickets at 60 yuan and 40 student tickets at 35 yuan. Rental and staffing cost 2,300 yuan. What profit remained from the event?",
        "semantic": "For one show, 85 adults paid 60 yuan apiece and 40 students paid 35 yuan apiece. After 2,300 yuan of venue and labor costs, calculate the event's profit.",
        "hard_negative": "A theater sold 85 adult tickets at 60 yuan and 40 student tickets at 35 yuan. If the target profit was 5,000 yuan, what is the greatest total cost the event could bear?",
    },
    {
        "id": "math-class-allocation",
        "domain": "math",
        "benchmark": "A school has 168 tablets. It reserves one quarter for the library, then shares the rest equally among 7 classes. How many tablets does each class receive?",
        "semantic": "From 168 tablets, the school sets aside 25% for library use. The remaining devices are distributed evenly to seven classrooms. Find the classroom allotment.",
        "hard_negative": "A school has 168 tablets and 7 classes. Each class must receive 20 tablets before the library allocation is chosen. What fraction of the tablets can the library reserve?",
    },
    {
        "id": "math-compound-growth",
        "domain": "math",
        "benchmark": "An account holds 5,000 yuan and grows by 4% at the end of each year. No money moves in or out. What balance appears after 3 years, rounded to the nearest cent?",
        "semantic": "A 5,000-yuan deposit remains untouched while its balance rises 4% once per year. Compute the value after three yearly updates and round to cents.",
        "hard_negative": "An account must reach 5,000 yuan after 3 years of 4% yearly growth. What starting deposit is needed, rounded to the nearest cent?",
    },
    {
        "id": "math-mixture-concentration",
        "domain": "math",
        "benchmark": "A container has 12 liters of solution that is 30% salt. Four liters of pure water are poured in. What percentage of the new mixture is salt?",
        "semantic": "Twelve liters of liquid contains salt at a 30% concentration. After adding four liters containing no salt, determine the salt percentage in the combined liquid.",
        "hard_negative": "A container has 12 liters of solution that is 30% salt. How many liters of water must be added to make the mixture 20% salt?",
    },
    {
        "id": "math-schedule-overlap",
        "domain": "math",
        "benchmark": "One maintenance check repeats every 18 days and another every 24 days. They occur together today. After how many days will both checks next occur on the same day?",
        "semantic": "Two inspections happen today; their cycles are 18 days and 24 days. Determine the waiting time until the schedules coincide again.",
        "hard_negative": "One maintenance check repeats every 18 days and another every 24 days. During the next 144 days, on how many dates does at least one check occur, excluding today?",
    },
    {
        "id": "code-palindrome-normalization",
        "domain": "code",
        "benchmark": "Write a Python function is_palindrome(text) that ignores letter case and all non-alphanumeric characters, returning whether the normalized text reads the same both ways.",
        "semantic": "Implement Python code that accepts a string, removes punctuation and spaces, treats uppercase and lowercase alike, and reports whether the remaining characters are symmetric from either end.",
        "hard_negative": "Write a Python function is_palindrome(text) that compares the original characters exactly, so spaces, punctuation, and letter case must affect the result.",
    },
    {
        "id": "code-sliding-window",
        "domain": "code",
        "benchmark": "Implement max_window_sum(values, k) in Python. Return the largest total among all contiguous windows of exactly k elements. Raise ValueError when k is not between 1 and len(values).",
        "semantic": "Create a Python routine receiving a numeric list and window width k; scan adjacent blocks of that exact width and produce the greatest block total, rejecting widths outside the valid list range.",
        "hard_negative": "Implement max_window_sum(values, k) in Python. Return the largest total among subsequences of k elements that do not need to be contiguous, and return None for an invalid k.",
    },
    {
        "id": "code-tree-level-order",
        "domain": "code",
        "benchmark": "Given a binary-tree root whose nodes expose val, left, and right, write level_order(root) returning a list of value lists, one inner list per depth from top to bottom. Empty input returns [].",
        "semantic": "Produce Python code that visits a binary tree breadth first and groups node values by their distance from the root; the result is nested by level, and a missing root yields an empty list.",
        "hard_negative": "Given the same binary-tree node interface, write level_order(root) returning one flat list in depth-first preorder. Empty input returns [].",
    },
    {
        "id": "code-dedup-sort",
        "domain": "code",
        "benchmark": "Write unique_sorted(records) in Python. Each record is a dict with id and score. Keep only the first record for each id, then return the kept records ordered by score descending and id ascending for ties.",
        "semantic": "Implement a Python function for dictionaries containing id and score: discard later occurrences of an id, then arrange survivors from highest score to lowest, breaking equal scores by increasing id.",
        "hard_negative": "Write unique_sorted(records) in Python. Keep only the last record for each id, then order the survivors by score ascending and id descending for ties.",
    },
    {
        "id": "code-balanced-brackets",
        "domain": "code",
        "benchmark": "Implement balanced(expr) in Python for (), [], and {}. Other characters are ignored. Return False for an unmatched closer or any opener left at the end.",
        "semantic": "Create a Python bracket validator that tracks round, square, and curly pairs inside arbitrary text, disregards unrelated symbols, and accepts only properly nested complete pairs.",
        "hard_negative": "Implement balanced(expr) in Python for (), [], and {} but require only equal counts of each opener and closer; nesting order does not matter.",
    },
    {
        "id": "code-merge-intervals",
        "domain": "code",
        "benchmark": "Write merge_intervals(items) in Python for inclusive [start, end] pairs. Merge overlapping or touching intervals, return them ordered by start, and do not mutate the input.",
        "semantic": "Implement a Python routine that receives closed numeric ranges, combines ranges that intersect or meet at an endpoint, yields start-ordered ranges, and leaves the supplied list unchanged.",
        "hard_negative": "Write merge_intervals(items) in Python for half-open [start, end) pairs. Merge only ranges with positive overlap; touching ranges must remain separate, and in-place mutation is allowed.",
    },
    {
        "id": "code-lru-cache",
        "domain": "code",
        "benchmark": "Implement an LRUCache class in Python with get and put running in O(1). get returns -1 for a missing key, put updates recency, and exceeding capacity evicts the least recently used key.",
        "semantic": "Create a constant-time Python least-recently-used cache supporting lookup and insertion. Missing lookups yield -1, accesses refresh age, and an overflow removes the stalest entry.",
        "hard_negative": "Implement an LFUCache class in Python with get and put. When capacity is exceeded, evict the least frequently used key, breaking frequency ties by recency.",
    },
    {
        "id": "code-topological-order",
        "domain": "code",
        "benchmark": "Write topo_order(nodes, edges) in Python for a directed graph. Return a valid topological ordering containing every node, or [] when a directed cycle exists. Isolated nodes must be included.",
        "semantic": "Implement Python code that linearizes all vertices of a directed acyclic graph so every edge points forward; include disconnected vertices and produce an empty list if no such ordering exists.",
        "hard_negative": "Write topo_order(nodes, edges) in Python for an undirected graph. Return the order of a breadth-first traversal from the smallest node, excluding unreachable nodes.",
    },
    {
        "id": "code-run-length",
        "domain": "code",
        "benchmark": "Implement encode_runs(text) in Python, returning a list of (character, count) tuples for consecutive runs. Empty text returns [], and separate runs of the same character stay separate.",
        "semantic": "Create Python code that compresses adjacent repeated characters into ordered character-length pairs, produces no pairs for an empty string, and never combines nonadjacent occurrences.",
        "hard_negative": "Implement encode_runs(text) in Python, returning one (character, total_count) tuple per distinct character regardless of adjacency, ordered by first appearance.",
    },
    {
        "id": "code-matrix-rotation",
        "domain": "code",
        "benchmark": "Write rotate_clockwise(matrix) in Python for a rectangular list of equal-length rows. Return a new matrix rotated 90 degrees clockwise; reject ragged rows and leave the input unchanged.",
        "semantic": "Implement a Python transformation that turns a proper rectangular grid one quarter-turn to the right, creates a separate grid, and raises an error for inconsistent row widths.",
        "hard_negative": "Write rotate_clockwise(matrix) in Python for a square matrix only. Rotate it 90 degrees counterclockwise in place and return None.",
    },
    {
        "id": "text-causal-vs-correlation",
        "domain": "text",
        "benchmark": "Why does observing that umbrella sales and traffic accidents both rise on rainy days not show that umbrellas cause accidents? Identify the relevant causal structure.",
        "semantic": "Explain why a rainy-day association between more purchased umbrellas and more road collisions cannot establish that buying umbrellas produces collisions, and name the hidden causal factor.",
        "hard_negative": "How could a city test whether a new reflective umbrella design directly reduces pedestrian accidents on rainy days? Propose a causal study design.",
    },
    {
        "id": "text-constitutional-review",
        "domain": "text",
        "benchmark": "Contrast judicial review with parliamentary sovereignty. Focus on who has final authority to invalidate legislation and how constitutional limits are enforced.",
        "semantic": "Compare systems where courts may strike down statutes against systems where the legislature remains legally supreme, emphasizing final decision power and enforcement of constitutional restraints.",
        "hard_negative": "How does bicameralism constrain a legislature before a bill becomes law, and what disagreements can arise between an upper and lower chamber?",
    },
    {
        "id": "text-bayesian-evidence",
        "domain": "text",
        "benchmark": "In Bayesian reasoning, why can the same positive test result produce different posterior beliefs for two diseases with different base rates?",
        "semantic": "Explain why identical positive diagnostic evidence leads to unequal updated probabilities when the underlying conditions have different prior prevalence.",
        "hard_negative": "Why can two diagnostic tests for the same disease have different false-positive rates even when administered to populations with identical prevalence?",
    },
    {
        "id": "text-language-change",
        "domain": "text",
        "benchmark": "Explain how grammaticalization can turn an ordinary lexical word into a functional marker over time, and mention the roles of semantic bleaching and phonetic reduction.",
        "semantic": "Describe the historical path by which a content word develops into grammar, including loss of concrete meaning and erosion of its spoken form.",
        "hard_negative": "Explain how borrowing introduces foreign content words into a language and why borrowed words may preserve meaning while changing pronunciation.",
    },
    {
        "id": "text-ecosystem-keystone",
        "domain": "text",
        "benchmark": "Why can removing a keystone predator transform an ecosystem even when that predator is not the most abundant species? Discuss indirect trophic effects.",
        "semantic": "Account for the large community changes that may follow the loss of a relatively rare top consumer, emphasizing cascades through its prey and other trophic levels.",
        "hard_negative": "Why can removing the numerically dominant plant species transform an ecosystem, and how does this differ from the loss of a rare predator?",
    },
    {
        "id": "text-archival-bias",
        "domain": "text",
        "benchmark": "How does archival survival bias affect historians' conclusions when records from powerful institutions are preserved more often than records from marginalized groups?",
        "semantic": "Explain how uneven preservation, favoring documents made by dominant organizations, can distort historical interpretation of people whose evidence rarely survives.",
        "hard_negative": "What ethical rules should archives follow when restricting public access to recently donated personal records containing sensitive information?",
    },
    {
        "id": "text-distributed-consensus",
        "domain": "text",
        "benchmark": "Why is network partition tolerance in a distributed system in tension with providing both immediate consistency and continuous availability?",
        "semantic": "Explain the tradeoff a replicated service faces during broken communication links when it tries to remain responsive while also presenting one instantly agreed state.",
        "hard_negative": "How does leader election reduce conflicting writes in a distributed system when the network is healthy, and what makes a good election timeout?",
    },
    {
        "id": "text-art-restoration",
        "domain": "text",
        "benchmark": "Why do art conservators prefer reversible restoration materials, and how does reversibility relate to uncertainty about future techniques and interpretations?",
        "semantic": "Explain the conservation principle of using treatments that later specialists can remove, especially given that better methods and new readings of an artwork may emerge.",
        "hard_negative": "How do conservators decide whether visible aging should be treated as damage or retained as part of an artwork's historical significance?",
    },
    {
        "id": "text-antibiotic-resistance",
        "domain": "text",
        "benchmark": "Explain why stopping an antibiotic course early can favor resistant bacteria even if the patient's symptoms have already improved.",
        "semantic": "Describe how ending antimicrobial treatment once someone feels better may leave the hardiest microbes alive and alter which variants dominate afterward.",
        "hard_negative": "Why can prescribing a broad-spectrum antibiotic disrupt beneficial gut microbes even when the infection is successfully cleared?",
    },
    {
        "id": "text-translation-equivalence",
        "domain": "text",
        "benchmark": "Why might a translator choose functional equivalence over word-for-word fidelity when translating an idiom for readers in another culture?",
        "semantic": "Explain why preserving an idiom's effect on the audience can matter more than mirroring each source word when cultural conventions differ.",
        "hard_negative": "When translating a legal contract, why might a translator prioritize terminological consistency even if the resulting prose sounds less natural?",
    },
]


def write_jsonl(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    assert len(GROUPS) == 30
    assert {item["domain"] for item in GROUPS} == {"math", "code", "text"}
    assert all(sum(group["domain"] == domain for group in GROUPS) == 10 for domain in ("math", "code", "text"))
    benchmarks = []
    blind = []
    truth = []
    for group in GROUPS:
        benchmark_id = group["id"]
        benchmarks.append({"benchmark_id": benchmark_id, "text": group["benchmark"]})
        fixtures = (
            ("original", group["benchmark"], True, False),
            ("semantic_rewrite", group["semantic"], True, False),
            ("hard_negative", group["hard_negative"], False, True),
        )
        for category, prompt, contaminated, is_hard_negative in fixtures:
            sample_id = f"{benchmark_id}-{category}"
            blind.append(
                {
                    "sample_id": sample_id,
                    "data_type": "sft",
                    "domain": group["domain"],
                    "prompt": prompt,
                    "response": "This response field is excluded from Prompt-Only matching.",
                }
            )
            truth.append(
                {
                    "sample_id": sample_id,
                    "domain": group["domain"],
                    "category": category,
                    "is_contaminated": contaminated,
                    "is_hard_negative": is_hard_negative,
                    "benchmark_id": benchmark_id,
                }
            )
    assert len(benchmarks) == 30 and len(blind) == 90 and len(truth) == 90
    write_jsonl(BENCHMARK_PATH, benchmarks)
    write_jsonl(INPUT_PATH, blind)
    write_jsonl(TRUTH_PATH, truth)
    manifest = {
        "status": "generated",
        "authorship": "30 literal hand-authored groups; iteration used only for serialization",
        "truth_is_sidecar_only": True,
        "benchmark": {"path": str(BENCHMARK_PATH.relative_to(REPO_ROOT)), "records": 30, "sha256": sha256(BENCHMARK_PATH)},
        "input": {"path": str(INPUT_PATH.relative_to(REPO_ROOT)), "records": 90, "sha256": sha256(INPUT_PATH)},
        "truth": {"path": str(TRUTH_PATH.relative_to(REPO_ROOT)), "records": 90, "sha256": sha256(TRUTH_PATH)},
        "domains": {"math": 30, "code": 30, "text": 30},
        "groups_per_domain": 10,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
