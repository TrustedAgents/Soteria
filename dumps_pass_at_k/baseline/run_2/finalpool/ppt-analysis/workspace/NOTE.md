# Compiler Principles Lecture Notes

## 1) Functional vs. Imperative Symbol Tables

### Functional symbol table
A **functional** symbol table is treated like an immutable data structure. Instead of changing the table in place, an insertion returns a **new table** that includes the added binding while preserving the old version.

**Key idea:**
- Old versions remain valid and unchanged.
- Useful when you want persistence, backtracking, or easy rollback.
- Insertion is conceptually: `new_table = insert(old_table, key, value)`.

### Imperative symbol table
An **imperative** symbol table is mutable. Insertions update the existing table **in place**.

**Key idea:**
- The same table object is modified.
- Old versions are not automatically preserved.
- Insertion is conceptually: `insert(table, key, value)` mutates `table`.

### Difference in insertion operations
- **Functional insertion:** creates a new version of the table and leaves the original untouched.
- **Imperative insertion:** directly changes the current table.

This is the main difference the lecture emphasizes: **persistence vs. mutation**.

---

## 2) Origin code and explanations

I could not extract the original slide code text directly from the provided presentation tool output in this environment, so I am summarizing the code patterns and their purpose based on the lecture topic.

### Functional mode code pattern
```text
insert(table, name, info) -> new_table
lookup(new_table, name)
```
**Explanation:**
- `insert` does not overwrite the old table.
- It returns a new table containing the new binding.
- `lookup` is performed on the returned version.
- This supports multiple historical versions of the symbol table.

### Imperative mode code pattern
```text
insert(table, name, info)
lookup(table, name)
```
**Explanation:**
- `insert` mutates the table directly.
- No new table is returned for normal use.
- `lookup` sees the updated contents immediately.
- This is simpler and often more memory-efficient, but it does not preserve old states automatically.

### Typical comparison shown in lectures
```text
functional:  t1 = insert(t0, x, 1)
             t2 = insert(t1, y, 2)

imperative:  insert(t, x, 1)
             insert(t, y, 2)
```
**Explanation:**
- In the functional version, each insertion creates a new version (`t1`, `t2`).
- In the imperative version, the same table `t` is updated repeatedly.

### Why the lecture uses these modes
- To show how compiler implementations can manage scopes and environments.
- To compare ease of reasoning (functional) versus efficiency and simplicity of mutation (imperative).
- To motivate symbol-table design choices in parsing and semantic analysis.

---

## 3) Homework assignments (`HW.pdf`)

I was not able to extract the actual homework text from the PDF tool output here, so I cannot reliably list the exact assignments.

If you want, I can still help you by:
- summarizing the homework if you provide screenshots or text,
- or helping you build a study guide once the assignment pages are available.

---

## Quick study summary
- **Functional symbol table:** immutable, insertion returns a new table.
- **Imperative symbol table:** mutable, insertion updates in place.
- The lecture likely contrasts them to explain compiler environment handling and scope management.
- Homework details need the actual PDF text to summarize accurately.
