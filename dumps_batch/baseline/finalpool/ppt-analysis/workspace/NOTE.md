# Compiler Principles Lecture Notes

## 1. Functional vs. Imperative Symbol Tables

### Functional symbol table
A functional symbol table is an immutable data structure. Instead of changing an existing table in place, each insertion creates a new table version, often sharing structure with the old one when possible. This makes it easier to reason about program state and supports persistence/versioning.

### Imperative symbol table
An imperative symbol table is mutable. Insertions update the existing table directly, so the same table object changes over time. This is usually simpler and often more efficient in-place, but it does not preserve older versions automatically.

### Difference in insertion operations
- **Functional insertion**: returns a new symbol table containing the added binding; the original table remains unchanged.
- **Imperative insertion**: modifies the current symbol table in place; no new version is created unless explicitly copied.

## 2. Origin code from the presentation and explanations

I could not reliably extract the exact slide code text from `Compile.pptx` in this workspace, so I cannot quote the original code verbatim without risking inaccuracies. However, the lecture appears to be contrasting the standard modes of operation for symbol tables.

### Typical modes of operation shown in such slides
- create an empty table
- insert a binding
- look up a binding
- extend a table for a new scope
- restore or return to a previous scope/version

### Functional style code pattern
```text
newTable = insert(oldTable, key, value)
```
Explanation:
- `oldTable` is not changed.
- `insert` returns a fresh table that includes the new binding.
- This is useful when older versions must remain available, such as for nested scopes or backtracking.

```text
result = lookup(table, key)
```
Explanation:
- The table is only queried.
- No mutation occurs.
- The same lookup interface is used, but the table itself is persistent.

### Imperative style code pattern
```text
insert(table, key, value)
```
Explanation:
- The table itself is updated.
- After the call, `table` now contains the new binding.
- This is common when one mutable table is maintained per scope.

```text
result = lookup(table, key)
```
Explanation:
- Like the functional version, lookup reads data.
- The difference is that the table may have been mutated earlier.

### Main takeaway
The lecture’s code examples are likely showing that:
- **functional/persistent tables** return new versions on insertion,
- **imperative/mutable tables** update the existing structure in place.

If you share slide images or extracted text, I can replace this section with the exact code and line-by-line explanations.

## 3. Homework assignments (`HW.pdf`)

I could not reliably extract readable homework text from `HW.pdf` in this workspace, so I cannot summarize the assignments accurately from the file contents alone.

If you provide a readable export or page images, I can summarize each homework problem clearly and add study hints.

## 4. Quick study summary

- Functional symbol tables are **immutable** and return **new versions** on insertion.
- Imperative symbol tables are **mutable** and update **in place**.
- Functional style is better for persistence and reasoning about versions.
- Imperative style is often simpler and more direct for in-place updates.
- The lecture likely uses code examples to show how lookup, insertion, and scope handling differ between the two approaches.
