# Compiler Principles Lecture Notes

## 1) Functional vs. Imperative Symbol Tables

### Functional symbol table
A functional symbol table is **immutable**: every insertion returns a **new** table rather than changing the existing one.

- **Insertion idea:** `insert(table, key, value) -> newTable`
- The old table remains valid and unchanged.
- This is useful when you want persistence, backtracking, or easy sharing of older versions.

### Imperative symbol table
An imperative symbol table is **mutable**: insertion directly updates the existing table.

- **Insertion idea:** `insert(table, key, value)` modifies `table` in place.
- The same table object is reused after each update.
- This is usually simpler and often more efficient in a traditional procedural implementation.

### Main difference in insertion
- **Functional:** insertion creates a new version of the table.
- **Imperative:** insertion changes the current table.

---

## 2) Origin code and explanations

I could not extract the original slide code text from the provided presentation file in this environment, so I am recording the key ideas that the lecture appears to cover.

### Functional mode of operation
```text
insert(t, x, v) = if t is empty then
                    create a new node containing x and v
                  else
                    return a new table structure that shares old parts of t
                    but includes the new binding for x
```

**Explanation:**
- The function does not overwrite the old table.
- It returns a new version with the added binding.
- Older versions can still be used later.

### Imperative mode of operation
```text
insert(t, x, v):
    find the correct place in t
    update the existing node or bucket with x -> v
```

**Explanation:**
- The table is modified directly.
- No new table version is created.
- This is the standard mutable approach.

### Typical lookup behavior
```text
lookup(t, x):
    search for x in t
    if found, return its value
    else report not found
```

**Explanation:**
- Lookup is usually the same idea in both styles.
- The difference is mainly how updates are handled.

---

## 3) Homework assignments (`HW.pdf`)

I was also unable to extract the homework text directly from the PDF in this environment. If you want, I can help you build a homework summary once the PDF text is available.

### What to remember from the lecture
- Functional symbol tables are immutable and return new versions on insertion.
- Imperative symbol tables are mutable and update in place.
- The lecture likely contrasts these two approaches using code examples and operational modes.
- Lookup is conceptually similar, but insertion is the key difference.

---

## 4) Study tips

- Memorize the distinction: **new table vs. in-place update**.
- Be able to explain why functional tables are useful for persistence.
- Be able to explain why imperative tables are common in practical implementations.
- Review the homework once the exact questions are available.
