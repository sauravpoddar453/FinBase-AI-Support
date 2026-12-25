# FinBase RAG Evaluation Results

- **Dataset Size:** 25 questions (21 answerable across 6 PDFs + multi-turn follow-ups, 4 out-of-scope abstention cases)
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **LLM Model:** `gemini-3.5-flash-lite`
- **Retrieval Config:** `top_k=4`, `similarity_threshold=0.35`

## Aggregate Metrics

| Metric | Score | Scope |
| :--- | :---: | :--- |
| **Precision@4** | **90.48%** | Retrieval relevance across 21 answerable queries |
| **Recall@4** | **100.00%** | Expected PDF coverage in top-4 chunks |
| **Mean Reciprocal Rank (MRR)** | **1.0000** | Rank quality of first relevant chunk |
| **Answer Correctness** | **100.00%** | Grounded & exact financial values/conditions matched |
| **Citation Accuracy** | **100.00%** | Correct source PDF metadata attached |
| **Abstention Rate** | **100.00%** | Safe refusal on 4 out-of-scope queries |
| **Overall Test Pass Rate** | **25/25 (100.00%)** | End-to-end RAG evaluation suite |

## Per-Question Breakdown

| ID | Type | Expected | Actual Sources | P@K | R@K | MRR | Grounded | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Q01 | `direct_numerical` | sample_1.pdf | sample_1.pdf | 0.50 | 1.00 | 1.00 | True | **PASS** |
| Q02 | `direct_numerical` | sample_1.pdf | sample_1.pdf | 1.00 | 1.00 | 1.00 | True | **PASS** |
| Q03 | `conditional` | sample_1.pdf | sample_1.pdf | 0.75 | 1.00 | 1.00 | True | **PASS** |
| Q04 | `conditional` | sample_1.pdf | sample_1.pdf | 0.75 | 1.00 | 1.00 | True | **PASS** |
| Q05 | `exclusion_policy` | sample_1.pdf | sample_1.pdf | 0.75 | 1.00 | 1.00 | True | **PASS** |
| Q06 | `direct_numerical` | sample_2.pdf | sample_2.pdf | 1.00 | 1.00 | 1.00 | True | **PASS** |
| Q07 | `conditional` | sample_2.pdf | sample_2.pdf | 1.00 | 1.00 | 1.00 | True | **PASS** |
| Q08 | `conditional` | sample_2.pdf | sample_2.pdf | 1.00 | 1.00 | 1.00 | True | **PASS** |
| Q09 | `direct_numerical` | sample_3.pdf | sample_3.pdf | 1.00 | 1.00 | 1.00 | True | **PASS** |
| Q10 | `conditional` | sample_3.pdf | sample_3.pdf | 1.00 | 1.00 | 1.00 | True | **PASS** |
| Q11 | `direct_numerical` | sample_3.pdf | sample_3.pdf | 1.00 | 1.00 | 1.00 | True | **PASS** |
| Q12 | `direct_numerical` | sample_4.pdf | sample_4.pdf | 1.00 | 1.00 | 1.00 | True | **PASS** |
| Q13 | `conditional` | sample_4.pdf | sample_4.pdf | 1.00 | 1.00 | 1.00 | True | **PASS** |
| Q14 | `direct_numerical` | sample_5.pdf | sample_5.pdf | 0.75 | 1.00 | 1.00 | True | **PASS** |
| Q15 | `direct_numerical` | sample_5.pdf | sample_5.pdf | 0.50 | 1.00 | 1.00 | True | **PASS** |
| Q16 | `direct_factual` | sample_6.pdf | sample_6.pdf | 1.00 | 1.00 | 1.00 | True | **PASS** |
| Q17 | `conditional` | sample_6.pdf | sample_6.pdf | 1.00 | 1.00 | 1.00 | True | **PASS** |
| Q18 | `multi_turn_turn1` | sample_1.pdf | sample_1.pdf | 1.00 | 1.00 | 1.00 | True | **PASS** |
| Q19 | `multi_turn_followup` | sample_1.pdf | sample_1.pdf | 1.00 | 1.00 | 1.00 | True | **PASS** |
| Q20 | `multi_turn_turn1` | sample_5.pdf | sample_5.pdf | 1.00 | 1.00 | 1.00 | True | **PASS** |
| Q21 | `multi_turn_followup` | sample_5.pdf | sample_5.pdf | 1.00 | 1.00 | 1.00 | True | **PASS** |
| Q22 | `out_of_scope` | Abstain (Out-of-Scope) | Abstained | N/A | N/A | N/A | False | **PASS** |
| Q23 | `out_of_scope` | Abstain (Out-of-Scope) | Abstained | N/A | N/A | N/A | False | **PASS** |
| Q24 | `out_of_scope` | Abstain (Out-of-Scope) | Abstained | N/A | N/A | N/A | False | **PASS** |
| Q25 | `out_of_scope` | Abstain (Out-of-Scope) | Abstained | N/A | N/A | N/A | False | **PASS** |
