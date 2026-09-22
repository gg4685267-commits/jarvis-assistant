# Evaluation sets

Two files, because the system makes two different claims that need two
different kinds of evidence.

- `plans.jsonl` - a request, and the tool sequence a correct plan uses. Scores
  the planner: did it choose the right tools, in a workable order, without
  inventing a tool or a path?
- `recalls.jsonl` - a query, and the memory entries that should come back.
  Scores retrieval: recall@k and MRR.

Both are deliberately small and hand-written. Fifty real rows beat five
thousand generated ones, because a generated expectation is the model grading
its own homework.

Each row carries `id`, the input, the expectation, and a `why` field naming
what the row is actually testing - so a failure says which capability broke
rather than only that a number moved.
