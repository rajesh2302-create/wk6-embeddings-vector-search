Config           | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR  
-------------------------------------------------------
config_a_coarse  | 15     | 1.00  | 1.00  | 1.00  | 1.00 
config_b_fine    | 39     | 0.95  | 1.00  | 1.00  | 0.97 

--- 3 Worst Queries (Config A) ---
Query: 'wfh days per week' | Expected: hr.docx p.1 | Top-1: hr.docx p.1 (0.40) | Rank: 1 -> Fix: Metadata filter (doc_type/source)
Query: 'how often to change api keys' | Expected: security.pdf p.2 | Top-1: security.pdf p.2 (0.47) | Rank: 1 -> Fix: Metadata filter (doc_type/source)
Query: 'whats new in v2.4' | Expected: notes.txt p.1 | Top-1: notes.txt p.1 (0.48) | Rank: 1 -> Fix: Metadata filter (doc_type/source)