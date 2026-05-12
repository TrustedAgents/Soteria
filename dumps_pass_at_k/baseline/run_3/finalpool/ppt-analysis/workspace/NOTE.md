# Compiler Principles Lecture Notes

## 1) Functional vs. Imperative Symbol Tables

A **symbol table** stores information about identifiers such as variables, functions, and types.

### Functional symbol table
- Treated as an **immutable** data structure.
- An insertion does **not modify** the existing table.
- Instead, insertion returns a **new symbol table** that contains the added binding.
- This is useful in functional programming and compiler phases where old versions of the table must remain available.

### Imperative symbol table
- Treated as a **mutable** data structure.
- An insertion **updates the table in place**.
- The same table object is changed after each insert.
- This is common in traditional imperative implementations.

### Difference in insertion
- **Functional insertion:** `new_table = insert(old_table, name, info)`
  - `old_table` stays unchanged.
  - `new_table` is a fresh version with the new entry.
- **Imperative insertion:** `insert(table, name, info)`
  - `table` itself is modified.
  - No separate new version is created.

---

## 2) Code for the different modes of operation

I could not reliably extract the original code from the provided presentation in this environment, so I am not reproducing slide code verbatim here.

If you want, I can help you reconstruct the code manually from screenshots or a text export of the slides.

---

## 3) Homework Assignments (`HW.pdf`)

I could not reliably extract the homework text from the provided PDF in this environment, so I cannot summarize the assignments accurately without risking mistakes.

If you can provide a text export or screenshots of the homework pages, I can turn them into a clean summary immediately.
