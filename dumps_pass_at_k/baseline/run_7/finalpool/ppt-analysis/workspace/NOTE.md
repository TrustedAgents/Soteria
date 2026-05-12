# Compiler Principles Lecture Notes

## 1) Functional vs. Imperative Symbol Tables

### Functional symbol table
A **functional symbol table** is treated as an immutable data structure.
- Every insertion returns a **new symbol table**.
- The old table is preserved unchanged.
- This is useful when you want persistence, backtracking, or easy sharing of older versions.

**Insertion behavior:**
- `insert(table, key, value)` does not modify `table`.
- Instead, it creates and returns a new table that contains the added binding.

### Imperative symbol table
An **imperative symbol table** is mutable.
- Insertions update the table **in place**.
- The same table object changes over time.
- This is the standard approach in many traditional implementations.

**Insertion behavior:**
- `insert(table, key, value)` directly changes `table`.
- No new table object is required.

### Main difference in insertion
- **Functional:** insertion produces a new version of the table.
- **Imperative:** insertion mutates the existing table.

---

## 2) Code for the different modes of operation

I could not reliably extract the original code from the provided presentation in this environment, so I am recording the conceptual modes of operation here instead.

### Functional mode
- Operations return updated structures rather than modifying existing ones.
- Good for reasoning about program state because previous versions remain available.

### Imperative mode
- Operations modify the existing structure directly.
- Efficient and simple when only the latest state matters.

### Typical symbol-table operations
- **lookup**: search for a name and return its associated information.
- **insert**: add a new name/value binding.
- **delete / pop scope**: remove a binding or discard a scope.

---

## 3) Homework (`HW.pdf`)

I could not reliably extract the homework text from the PDF in this environment, so I cannot summarize the exact assignments from the file contents.

If you want, I can still help you build a study note from the lecture topic itself, or you can provide the homework text/screenshots and I can turn them into a clean summary.
