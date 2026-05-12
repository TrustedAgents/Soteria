# Compiler Principles Lecture Notes

## 1) Functional vs. Imperative Symbol Tables

### Functional symbol table
A functional symbol table is **immutable**: every insertion produces a **new table** rather than changing the existing one. This is useful in functional programming and compiler implementations that want easy rollback, persistence, or sharing of old versions.

**Insertion behavior:**
- `insert(table, key, value)` returns a new table.
- The original table remains unchanged.
- Older versions can still be used after the insertion.

### Imperative symbol table
An imperative symbol table is **mutable**: insertion directly updates the existing table in place. This is the traditional approach in imperative languages.

**Insertion behavior:**
- `insert(table, key, value)` modifies the table itself.
- No new table is created.
- The previous state is overwritten.

### Main difference in insertion
- **Functional:** insertion = create a new version
- **Imperative:** insertion = update the current version

This difference matters because functional tables support persistence and safe sharing, while imperative tables are usually simpler and more memory-efficient for direct mutation.

## 2) Code / Modes of Operation

I could not extract the original slide code text directly from the provided presentation in this environment, so I’m recording the conceptual meaning of the code patterns that typically appear in the lecture.

### Functional mode
Functional symbol-table code usually demonstrates:
- recursive lookup
- insertion by returning a new node/table
- no side effects
- old versions preserved

**Explanation:**
Each operation is expressed as a pure function. If a key is inserted, the function returns a new structure that shares unchanged parts with the old one.

### Imperative mode
Imperative symbol-table code usually demonstrates:
- loops or direct pointer updates
- in-place insertion
- side effects on the existing structure
- no preservation of old versions unless copied manually

**Explanation:**
The table is updated directly. This is efficient and straightforward, but earlier states are lost unless explicitly saved.

### Typical comparison points shown in lecture code
- **Lookup:** both styles search for a key, but functional code tends to be recursive and immutable, while imperative code often uses mutation-friendly data structures.
- **Insert:** functional returns a new table; imperative changes the current one.
- **Delete/update:** functional creates a new version; imperative edits in place.

## 3) Homework (`HW.pdf`)

I was not able to reliably extract the homework text from the PDF in this environment, so I cannot safely summarize the exact assignments without risking inaccuracies.

If you want, I can help you by:
1. extracting the PDF text page by page,
2. summarizing the homework once the text is available, or
3. turning the lecture notes into a cleaner study guide.
