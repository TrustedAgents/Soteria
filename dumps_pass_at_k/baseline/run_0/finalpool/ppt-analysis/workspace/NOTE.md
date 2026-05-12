# Compiler Principles Lecture Notes: Symbol Tables

## 1) Functional vs. Imperative Symbol Tables

### Functional symbol table
A **functional symbol table** is immutable: every insertion returns a **new** table rather than changing the existing one.

- **Insertion behavior:** `insert(table, key, value)` produces a new table that contains the added binding.
- The old table remains available and unchanged.
- This is useful when you want persistence, backtracking, or easy reasoning about program state.

### Imperative symbol table
An **imperative symbol table** is mutable: insertion **updates the table in place**.

- **Insertion behavior:** `insert(table, key, value)` modifies the existing table directly.
- The same table object is reused after updates.
- This is efficient and natural in languages with mutable data structures.

### Main difference in insertion
- **Functional:** insertion creates a new version of the table.
- **Imperative:** insertion changes the current table.

---

## 2) Origin code and explanations

I could not reliably extract the exact source code from the provided presentation in this environment, so below is a study-oriented summary of the typical code patterns used to represent the different operating modes of symbol tables.

### Functional style: persistent table operations
```text
emptyTable()
insert(table, name, info) -> newTable
lookup(table, name) -> info or null
```

**Explanation:**
- `emptyTable()` creates an empty symbol table.
- `insert(...)` returns a new table with the new binding added.
- `lookup(...)` searches the table without modifying it.

### Imperative style: mutable table operations
```text
createTable()
insert(table, name, info)
lookup(table, name) -> info or null
```

**Explanation:**
- `createTable()` initializes a mutable table.
- `insert(...)` updates the table in place.
- `lookup(...)` reads the current contents of the table.

### Typical implementation idea: linked list of bindings
```text
record Entry(name, info, next)
```

**Explanation:**
- Each entry stores a symbol name, its associated information, and a link to the next entry.
- In a functional table, insertion often creates a new head node.
- In an imperative table, insertion may also create a new node, but it mutates the table structure directly.

### Typical implementation idea: hash table
```text
bucket[index] = new Entry(name, info, bucket[index])
```

**Explanation:**
- The symbol name is hashed to a bucket index.
- A new entry is placed at the front of the bucket chain.
- This is a common way to implement efficient lookup and insertion.

---

## 3) Homework assignments (HW.pdf)

I could not reliably extract the exact homework text from the PDF in this environment, so I cannot safely summarize the specific assignment details.

If you want, I can help you build a more accurate note if you provide:
- screenshots of the slides/pages,
- copied text from the presentation/PDF, or
- a higher-fidelity export of the files.

---

## Quick study summary

- **Functional symbol table:** immutable, insertion returns a new table.
- **Imperative symbol table:** mutable, insertion updates the existing table.
- The key conceptual difference is **persistence vs. in-place mutation**.
- Common implementations use **linked lists** or **hash tables**.
