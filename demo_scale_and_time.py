"""Demo of two claims, without the 8B model (Contriever + Chroma only, runs in about a minute):

  1. Scale: retrieval still finds the right memory among 300+, latency stays small, and
     pruning holds the bank at its cap.
  2. Time: with timestamps backdated by 30/90/180 days, unused memories fade and are
     archived, while cited and pinned ones survive (the retention formula in chatbot/pruning.py).

Uses throw-away in-memory banks, so it never touches state/.

  3. Reranker: trained online on citation rewards, it moves useful memories into the Top-5.

Run:  .venv/bin/python demo_scale_and_time.py
"""
import dataclasses
import random
import statistics
import time

import numpy as np
import torch

from chatbot.config import Config
from chatbot.memory import MemoryBank, _to_meta
from chatbot.pruning import DAY, prune, retention
from chatbot.reranker import RetrospectiveReflection
from chatbot.retriever import Retriever

CITIES = "Paris Rome Lima Oslo Cairo Delhi Seoul Quito Dublin Lagos Hanoi Prague Vienna Madrid Perth Accra Tunis Riga Baku Doha".split()
FOODS = "sushi tacos lasagna biryani falafel ramen paella pierogi risotto dumplings gnocchi poutine pho kebab curry".split()
ANIMALS = "parrot gecko beagle tabby hamster rabbit ferret pony tortoise canary".split()
SKILLS = "pottery chess salsa piano welding calligraphy surfing archery knitting sailing".split()
JOBS = "nurse plumber architect pilot baker teacher chemist welder barista surveyor".split()
BOOKS = "Dune Emma Ulysses Beloved Middlemarch Hamlet Rebecca Persuasion Kim Lolita".split()
MONTHS = "January March May July September November".split()

# (statement, question). {x} is a unique made-up name, so memories stay distinct (like real ones)
# instead of being near-duplicates of each other.
TEMPLATES = [
    ("User has a {animal} called {x}.", "What do you know about my {animal} {x}?"),
    ("User is learning {skill} with a teacher called {x} in {city}.", "Who teaches me {skill}, {x}?"),
    ("User is reading {book} with a book club run by {x}.", "What is {x}'s book club reading?"),
    ("User lives in {city} and works as a {job} at {x} Ltd.", "What do I do at {x} Ltd?"),
    ("User's favourite {food} comes from a restaurant called {x} in {city}.", "Tell me about the restaurant {x}."),
    ("User plans to visit {city} in {month} to see their friend {x}.", "When am I visiting my friend {x}?"),
]
SYL = "ba ko ri tu ne sha lo vi mer dan zor pex qui fal gre hom jun kel".split()


def make_memories(n, seed=0):
    rng = random.Random(seed)
    pools = dict(city=CITIES, food=FOODS, animal=ANIMALS, skill=SKILLS, job=JOBS, book=BOOKS, month=MONTHS)
    seen, out = set(), []
    while len(out) < n:
        stmt, ques = rng.choice(TEMPLATES)
        slots = {k: rng.choice(v) for k, v in pools.items()}
        slots["x"] = "".join(rng.choice(SYL) for _ in range(3)).capitalize()
        s = stmt.format(**slots)
        if s not in seen:
            seen.add(s)
            out.append((s, ques.format(**slots)))
    return out


def add_all(bank, retriever, mems):
    vecs = retriever.embed([s for s, _ in mems])
    for (s, _), v in zip(mems, vecs):
        bank.add(s, [{"role": "user", "content": s}], "2024/01/01", v)


def part1_scale(cfg, retriever):
    print("=" * 78 + "\nPART 1 - SCALE: retrieval and the 300-memory cap\n" + "=" * 78)
    mems = make_memories(360)
    bank = MemoryBank(None, retriever.dim)
    rng = random.Random(1)
    added = 0
    for size in (50, 150, 360):
        add_all(bank, retriever, mems[added:size])
        added = size
        probes = rng.sample(mems[:size], 25)
        qv = retriever.embed([q for _, q in probes])
        times, hit5, hit20 = [], 0, 0
        for (stmt, _), v in zip(probes, qv):
            t = time.perf_counter()
            top, _ = bank.search(v, cfg.top_k)
            times.append((time.perf_counter() - t) * 1000)
            texts = [e["summary"] for e in top]
            hit5 += stmt in texts[:5]
            hit20 += stmt in texts
        print(f"bank size {len(bank):>4} | right memory in top-5: {hit5}/25, in top-20: {hit20}/25 "
              f"| search latency median {statistics.median(times):.1f} ms, max {max(times):.1f} ms")

    print(f"\nBank now holds {len(bank)} memories; cap is {cfg.prune_max_memories}. Running pruning...")
    # Give every memory a plausible usage history so the capacity rule has something to rank.
    entries = bank.entries
    now = time.time()
    for i, e in enumerate(entries):
        e["created"] = now - (i % 60) * DAY
        e["shown"], e["cited"] = (6, 3) if i % 4 == 0 else (4, 0)
        e["last_cited"] = e["created"] if e["cited"] else 0.0
        bank.col.update(ids=[e["id"]], metadatas=[_to_meta(e)])
    log = prune(bank, cfg, now)
    by_reason = {}
    for p in log:
        key = p["reason"].split(" (")[0].split(";")[0]
        by_reason[key.split(" of ")[0]] = by_reason.get(key.split(" of ")[0], 0) + 1
    print(f"Pruning archived {len(log)} memories {by_reason}")
    print(f"Active memories after pruning: {len(bank)} (cap {cfg.prune_max_memories}); "
          f"archive holds {len(bank.archived())}, restorable.")
    bank.close()


def part2_time(cfg, retriever):
    print("\n" + "=" * 78 + "\nPART 2 - TIME: backdated memories, retention formula\n" + "=" * 78)
    print("retention = (cited+1)/(shown+2) * exp(-idle_days / (halflife * (1+cited))), "
          f"halflife = {cfg.prune_halflife_days:.0f} days")
    small = dataclasses.replace(cfg, prune_max_memories=5)
    print(f"For this demo the cap is lowered to {small.prune_max_memories} so the capacity rule applies to 8 memories.\n")
    bank = MemoryBank(None, retriever.dim)
    now = time.time()
    spec = [  # (label, age_days, shown, cited, pinned)
        ("unused, 30 days old", 30, 2, 0, False),
        ("unused, 90 days old", 90, 2, 0, False),
        ("unused, 180 days old", 180, 2, 0, False),
        ("cited 5x, last used 30 days ago", 30, 6, 5, False),
        ("cited 5x, last used 90 days ago", 90, 6, 5, False),
        ("cited 5x, last used 180 days ago", 180, 6, 5, False),
        ("noise: shown 12x, never used, 30d", 30, 12, 0, False),
        ("PINNED, unused, 180 days old", 180, 2, 0, True),
    ]
    texts = [s for s, _ in make_memories(len(spec), seed=7)]
    vecs = retriever.embed(texts)
    labels = {}
    for (label, age, shown, cited, pinned), text, v in zip(spec, texts, vecs):
        e = bank.add(text, [{"role": "user", "content": text}], "2024/01/01", v)
        e.update(created=now - age * DAY, shown=shown, seen=shown, cited=cited, pinned=pinned,
                 last_cited=(now - age * DAY) if cited else 0.0)
        bank.col.update(ids=[e["id"]], metadatas=[_to_meta(e)])
        labels[e["id"]] = (label, retention(e, now, small.prune_halflife_days))

    print(f"{'memory':<38}{'retention':>10}")
    for label, r in labels.values():
        print(f"{label:<38}{r:>10.3f}")
    log = prune(bank, small, now)
    print("\nPruning decisions:")
    for p in log:
        print(f"  ARCHIVED  {labels[p['id']][0]:<38} <- {p['reason']}")
    print("\nSurvivors:")
    for e in bank.entries:
        print(f"  KEPT      {labels[e['id']][0]}")
    bank.close()


N_DISTRACT = 25
USEFUL = ["User is allergic to peanuts.", "User is vegetarian.", "User cannot eat gluten."]
TRAIN_Q = [
    "What should I cook for dinner tonight?", "Can you suggest a meal for this weekend?",
    "I need ideas for tonight's dinner.", "What should I order for lunch?",
    "Help me plan my meals for the week.", "What can I make with what's in my fridge?",
    "Recommend a recipe for a dinner party.", "What snack should I buy?",
    "I'm hungry, what should I eat?", "Suggest a restaurant for tonight.",
    "What should I bake for a friend's birthday?", "Plan a menu for Sunday brunch.",
]
TEST_Q = [
    "What would be a good dinner for me?", "Give me a recipe idea for tomorrow.",
    "What should I eat after the gym?", "Suggest something to cook for guests.",
    "Where should we eat tonight?",
]


def useful_ranks(rr, retriever, bank, cfg, query):
    """1-based ranks of the USEFUL memories among the retriever's Top-K, under the reranker's scores."""
    q = retriever.embed(query)[0]
    cand, emb = bank.search(q, cfg.top_k)
    with torch.no_grad():
        scores = rr.compute_scores(torch.from_numpy(q).float(), torch.from_numpy(emb).float()).numpy()
    order = np.argsort(-scores)
    texts = [cand[i]["summary"] for i in order]
    return {u: (texts.index(u) + 1 if u in texts else None) for u in USEFUL}, texts


def part3_reranker(cfg, retriever, rounds=10):
    print("\n" + "=" * 78 + "\nPART 3 - RERANKER: learning from citation feedback (no LLM)\n" + "=" * 78)
    bank = MemoryBank(None, retriever.dim)
    add_all(bank, retriever, make_memories(N_DISTRACT, seed=3))
    add_all(bank, retriever, [(u, "") for u in USEFUL])
    print(f"Bank: {N_DISTRACT} distractor memories (food, places, hobbies) + {len(USEFUL)} that matter for meal questions:")
    for u in USEFUL:
        print(f"   - {u}")
    rr = RetrospectiveReflection(retriever.dim, cfg.top_m, cfg.gumbel_tau, cfg.baseline, cfg.lr, cfg.rl_batch_size)

    def report(title):
        print(f"\n{title}")
        top5_hits = 0
        for q in TEST_Q:
            ranks, texts = useful_ranks(rr, retriever, bank, cfg, q)
            hits = sum(r is not None and r <= cfg.top_m for r in ranks.values())
            top5_hits += hits
            r = ", ".join(f"#{v}" if v else "-" for v in ranks.values())
            print(f"   {q:<42} ranks of the 3 useful memories: {r}")
        print(f"   -> useful memories inside the Top-{cfg.top_m} shown to the LLM: {top5_hits}/{len(TEST_Q) * len(USEFUL)}")

    report("BEFORE training (zero-initialised reranker = plain Contriever order), held-out questions:")

    # Simulated reply loop: pick Top-M with Gumbel exploration, 'cite' the useful ones (what a good
    # reply would do), and send +1/-1 rewards, exactly as the chatbot does after each reply.
    qv = retriever.embed(TRAIN_Q)
    for _ in range(rounds):
        for q in qv:
            cand, emb = bank.search(q, cfg.top_k)
            chosen = rr.select(q, emb, sample=True)
            cited = [i for i in chosen if cand[i]["summary"] in USEFUL]  # candidate positions
            rr.feedback(q, emb, chosen, cited)
    rr.update()
    print(f"\nTrained on {rr.samples} simulated replies ({rr.updates} optimizer steps). "
          f"Cited/shown during training: {rr.usefulness:.0%}.")
    print(f"Weight change: |W_q| = {rr.W_q.norm():.3f}, |W_m| = {rr.W_m.norm():.3f} (both started at 0)")
    report("AFTER training, same held-out questions (never seen in training):")
    bank.close()


if __name__ == "__main__":
    cfg = Config()
    retriever = Retriever(cfg)
    part1_scale(cfg, retriever)
    part2_time(cfg, retriever)
    part3_reranker(cfg, retriever)
