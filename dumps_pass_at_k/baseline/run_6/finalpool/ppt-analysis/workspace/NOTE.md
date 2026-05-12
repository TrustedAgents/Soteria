# Compiler Principles Lecture Notes

## 1) Functional vs. Imperative Symbol Tables

A **symbol table** maps identifiers (names) to information such as type, scope, storage location, or other attributes used by the compiler.

### Functional symbol table
- Treated as an **immutable** data structure.
- An insertion does **not modify** the existing table.
- Instead, insertion returns a **new symbol table** that contains the added binding.
- Older versions remain available, which is useful for backtracking, persistent data structures, and compiler phases that need snapshots of scope state.

### Imperative symbol table
- Treated as a **mutable** data structure.
- An insertion **updates the table in place**.
- The same table object is changed, so previous versions are not preserved unless copied explicitly.
- This is often simpler and can be more efficient in memory, but it is less naturally persistent.

### Difference in insertion operations
- **Functional insertion:** `newTable = insert(oldTable, key, value)`
  - returns a new version
  - does not destroy the old version
- **Imperative insertion:** `insert(table, key, value)`
  - changes the existing table directly
  - no automatic old-version preservation

## 2) Code / Modes of Operation

I could not extract the original slide code from the provided presentation file in this environment, so I am recording the conceptual meaning of the modes of operation instead.

### Functional mode
- Operations are written as transformations from one state to another.
- Typical pattern:
  - take an existing table
  - produce a new table with the requested change
  - return the new table
- Explanation:
  - this style emphasizes immutability and persistence
  - it is easier to reason about because each version is stable

### Imperative mode
- Operations directly mutate the current table.
- Typical pattern:
  - take a table reference
  - update internal storage
  - return nothing or the same table reference
- Explanation:
  - this style emphasizes direct state changes
  - it is usually more straightforward for in-place updates

### What to remember from the code examples
- Functional code usually shows **copying / rebuilding / returning a new structure**.
- Imperative code usually shows **assignment / update / side effects**.
- The lecture likely contrasts these two styles to show how symbol tables can be implemented in compiler construction.

## 3) Homework (`HW.pdf`)

I could not reliably extract the homework text from the PDF in this environment, so I cannot summarize the exact assignments without risking inaccuracies.

If you want, I can still help you by:
- extracting the PDF text in another way if available,
- or you can paste the homework pages here and I will turn them into a clean summary.

## 4) Quick Study Summary

- A symbol table stores compiler information about identifiers.
- Functional symbol tables are immutable and return new versions on insertion.
- Imperative symbol tables are mutable and update in place.
- The main tradeoff is **persistence and reasoning simplicity** vs. **direct mutation and efficiency**.
