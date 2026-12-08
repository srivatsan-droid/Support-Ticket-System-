# 1. Health
curl -s localhost:8000/health

# 2. Answerable question (expect sources → delta → final, cited_sources ["faq-002"])
curl -N -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"The reset email never arrived. What should I check?"}'

# 3. Category filter: wrong category abstains, right category answers
curl -N -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"How do I reset my password?","category":"billing"}'
curl -N -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"How do I reset my password?","category":"account"}'

# 4. Unanswerable (expect the fixed abstention, cited_sources [])
curl -N -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"Does TaskFlow have a Gantt chart view?"}'

# 5. Validation (expect 422)
curl -i -X POST localhost:8000/query -H 'Content-Type: application/json' -d '{"question":"   "}'

# 6. Ingest (expect 201), then query it
curl -i -X POST localhost:8000/ingest -H 'Content-Type: application/json' \
  -d '{"id":"demo-001","title":"Dark mode","body":"Yes, you can use dark mode. Open Settings > Appearance and choose Dark.","category":"account","last_updated":"2026-11-08"}'
curl -N -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"Can I use dark mode?"}'

# 7. Idempotency: repeat the ingest in step 6, then check that the count stays at 41
curl -s -X POST localhost:6333/collections/taskflow_support/points/count \
  -H 'Content-Type: application/json' -d '{"exact":true}'


# 1. Raw similarity: top 3 hits with scores (faq-001 ≈ 0.77 on top)
python raw_search.py

# 2. Before vs after: raw vector vs gated vs hybrid (BM25 + vector)
python retrieval_compare.py "how do I get my money back"
python retrieval_compare.py "My integration keeps throwing errors when syncing events."

# 3. Accuracy metrics on the 14-question set (9 answerable, 5 unanswerable)
python evaluate.py --label final
python evaluate.py --check; echo "exit code: $?"      # 0 = pass

# 4. Per-question scores, to explain any result
python evaluate.py --diagnose