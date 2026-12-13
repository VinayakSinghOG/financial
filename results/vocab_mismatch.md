# Vocabulary-mismatch analysis

| group | #queries | mean fraction of query stems present in relevant page |
|---|---|---|
| dense_wins | 277 | 0.79 |
| bm25_wins | 624 | 0.88 |
| both_hit | 1570 | 0.89 |
| both_miss | 879 | 0.79 |

## Examples where dense retrieval succeeds but BM25 fails (top-10)

- **How many factors need to be considered when calculating net capitalisation?**  
  BM25 rank 26, dense rank 3; query stems absent from the relevant page: `['calcul', 'consid', 'factor', 'mani', 'need']`
- **What are the components of fees recorded?**  
  BM25 rank 54, dense rank 2; query stems absent from the relevant page: `['compon', 'record']`
- **What are the components of fees recorded?**  
  BM25 rank 57, dense rank 9; query stems absent from the relevant page: `['compon', 'record']`
- **What was the change in geographic classification?**  
  BM25 rank 26, dense rank 3; query stems absent from the relevant page: `['chang', 'classif']`
- **How many types of other reserves registered a negative Change in year amount?**  
  BM25 rank 37, dense rank 1; query stems absent from the relevant page: `['amount', 'mani', 'neg', 'regist', 'type']`
- **What is the sum of the three highest contributing property segments in 2017?**  
  BM25 rank 27, dense rank 5; query stems absent from the relevant page: `['contribut', 'highest', 'sum', 'three']`
- **What are the components factored in when calculating the net trade receivables?**  
  BM25 rank 43, dense rank 2; query stems absent from the relevant page: `['calcul', 'compon', 'factor']`
- **What have the values in the 2018 column been restated for?**  
  BM25 rank 26, dense rank 8; query stems absent from the relevant page: `['column', 'valu']`
- **What are the components subjected to credit risk?**  
  BM25 rank 29, dense rank 7; query stems absent from the relevant page: `['compon', 'subject']`
- **What does the table show?**  
  BM25 rank 93, dense rank 2; query stems absent from the relevant page: `['show']`
- **What was the sum of the three highest property and equipment in 2019?**  
  BM25 rank 100, dense rank 5; query stems absent from the relevant page: `['highest', 'sum', 'three']`
- **What are the three highest property and equipment components in 2018?**  
  BM25 rank 999, dense rank 2; query stems absent from the relevant page: `['compon', 'highest', 'three']`
