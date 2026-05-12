# Compiler Principles Lecture Notes

## 1) Symbol Tables: Functional vs. Imperative

### Functional symbol table
A functional symbol table is immutable: every insertion produces a new table rather than modifying the existing one.

- **Insertion behavior:** `insert` returns a new symbol table that contains the added binding.
- **Old versions remain usable:** previous tables are preserved unchanged.
- **Typical style:** recursive / persistent data structure.

### Imperative symbol table
An imperative symbol table is mutable: insertion updates the table in place.

- **Insertion behavior:** `insert` changes the current table directly.
- **No automatic preservation of old versions:** the previous state is overwritten unless explicitly copied.
- **Typical style:** array, hash table, or linked structure with side effects.

### Main difference in insertion
- **Functional:** `insert(table, x)` → returns a **new table**.
- **Imperative:** `insert(table, x)` → **modifies the same table**.

This means functional tables are better for reasoning about history and rollback, while imperative tables are usually simpler and faster for direct updates.

---

## 2) Origin code and explanations

> Note: the presentation content available in the workspace did not expose the original slide code text directly, so I am summarizing the code patterns and their meaning here.

### Functional symbol table mode examples

#### Example 1: Empty table
```text
empty
```
**Explanation:** creates the initial empty symbol table.

#### Example 2: Insert operation
```text
insert(t, key, value)
```
**Explanation:** returns a new table containing the new binding `(key, value)` while leaving `t` unchanged.

#### Example 3: Lookup operation
```text
lookup(t, key)
```
**Explanation:** searches the table for `key` and returns the associated value if present.

#### Example 4: Chained insertions
```text
t1 = insert(t0, a, 1)
t2 = insert(t1, b, 2)
```
**Explanation:** each insertion creates a new version. `t0`, `t1`, and `t2` can all still be used independently.

### Imperative symbol table mode examples

#### Example 1: Empty table
```text
init()
```
**Explanation:** initializes a mutable table structure.

#### Example 2: Insert operation
```text
insert(t, key, value)
```
**Explanation:** updates the existing table `t` directly by storing the new binding.

#### Example 3: Lookup operation
```text
lookup(t, key)
```
**Explanation:** searches the current mutable table for `key`.

#### Example 4: Sequential updates
```text
insert(t, a, 1)
insert(t, b, 2)
```
**Explanation:** both insertions affect the same table object, so the second call builds on the first one in place.

### Summary of the operational modes
- Functional mode emphasizes **persistence** and **versioning**.
- Imperative mode emphasizes **mutation** and **direct state change**.
- Both support lookup, but insertion differs fundamentally in whether it creates a new structure or updates the existing one.

---

## 3) Homework assignments (`HW.pdf`)

The homework PDF content available in the workspace could not be extracted as readable text from the provided file result, so I cannot reliably quote the exact assignment statements here.

Based on the lecture topic, the homework likely focuses on:
- implementing or comparing functional and imperative symbol tables,
- understanding insertion and lookup behavior,
- reasoning about persistence vs. mutation,
- possibly tracing code examples from the lecture.

If you want, I can help you turn the homework PDF into a more precise summary once the PDF text is available in readable form.
