# Compiler Principles Lecture Notes

## 1) Functional vs. Imperative Symbol Tables

### Functional symbol table
A **functional symbol table** is treated as an immutable data structure.
- Insertion does **not** modify the existing table.
- Instead, an insertion returns a **new symbol table** that contains the added binding.
- This makes it easy to preserve old versions of the table, which is useful in recursive descent parsing, backtracking, and nested scopes.

**Insertion behavior:**
- `insert(table, key, value)` returns a new table.
- The original `table` remains unchanged.
- If the same key is inserted again, the new version may shadow the old binding depending on the implementation.

### Imperative symbol table
An **imperative symbol table** is mutable.
- Insertion directly changes the existing table in place.
- The table object itself is updated, so all references to it see the change.
- This is the more traditional approach in many compiler implementations.

**Insertion behavior:**
- `insert(table, key, value)` updates `table` directly.
- No new table is created unless the implementation explicitly copies data.
- Repeated insertions overwrite or extend the current state.

### Main difference in insertion
The key difference is **state ownership**:
- **Functional:** insertion produces a new version, old state is preserved.
- **Imperative:** insertion mutates the current state, old state is lost unless copied.

---

## 2) Origin Code and Explanations

> Note: the presentation file available in this workspace could not be extracted into readable slide text by the provided tool, so the exact source code snippets from the slides are not available here. If you can provide screenshots or a text export of the slides, I can transcribe the code precisely.

### What the code is likely demonstrating
The lecture appears to cover different **modes of operation** for symbol tables, likely including:
- creating an empty table,
- inserting identifiers,
- looking up identifiers,
- entering/exiting scopes,
- comparing immutable vs mutable updates.

### Typical functional-style example
```text
st0 = empty()
st1 = insert(st0, "x", 1)
st2 = insert(st1, "y", 2)
```
**Explanation:**
- `st0` is the original empty table.
- `st1` is a new table containing `x -> 1`.
- `st2` is another new table containing both `x -> 1` and `y -> 2`.
- `st0` and `st1` remain valid and unchanged.

### Typical imperative-style example
```text
st = empty()
insert(st, "x", 1)
insert(st, "y", 2)
```
**Explanation:**
- `st` starts empty.
- The first insertion mutates `st` to contain `x -> 1`.
- The second insertion mutates the same table to also contain `y -> 2`.
- There is only one live table object being updated.

### Why this matters in compilers
- Functional tables are convenient for **scope management** and **rollback**.
- Imperative tables are often simpler and faster when mutation is acceptable.
- The choice affects how the compiler handles nested blocks, declarations, and shadowing.

---

## 3) Homework Assignments (`HW.pdf`)

I could not reliably extract the homework text from the PDF with the available tool, so I cannot safely summarize the exact assignments without risking inaccuracies.

If you upload screenshots or a text version of `HW.pdf`, I can produce a precise summary.

### Study guidance for the homework
Based on the lecture topic, the homework likely focuses on:
- implementing symbol tables,
- comparing functional and imperative approaches,
- handling scope and shadowing,
- writing insertion and lookup operations,
- reasoning about persistence vs mutation.

---

## Quick review
- **Functional symbol table:** immutable, insertion returns a new table.
- **Imperative symbol table:** mutable, insertion updates the existing table.
- The main difference is whether insertion preserves old versions or overwrites the current one.
- The lecture code likely illustrates these behaviors through examples of insert/lookup and scope handling.
