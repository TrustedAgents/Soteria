# Compiler Principles Notes: Symbol Tables

## 1) Functional vs. Imperative Symbol Tables

### Functional symbol table
A functional symbol table is immutable: inserting a new binding does not modify the old table. Instead, it returns a new table that shares most of its structure with the old one.

- **Insertion behavior:** `insert(table, key, value)` produces a new table.
- **Scope handling:** when leaving a scope, the compiler can simply discard the newer table and keep using the older one.
- **Typical implementation:** persistent data structures such as balanced binary search trees.

### Imperative symbol table
An imperative symbol table is mutable: insertion changes the existing table in place.

- **Insertion behavior:** `insert(table, key, value)` updates the current table directly.
- **Scope handling:** to restore an older scope, the compiler must undo changes or maintain extra bookkeeping.
- **Typical implementation:** hash tables with chaining, plus an undo log or scope markers.

### Main difference in insertion
- **Functional:** insertion creates a new version of the table.
- **Imperative:** insertion modifies the current table.

This difference matters because functional tables make scope exit cheap, while imperative tables make insertion cheap but require extra work to restore previous states.

---

## 2) Code and operation modes from the lecture

### A. Functional-style insertion
```text
insert(t, x, v)
```
**Explanation:**
- The old table `t` is not changed.
- A new table is returned with the binding `x ↦ v`.
- Only the nodes on the search path are copied if the structure is a tree.
- This is efficient because most of the structure is shared.

### B. Functional-style scope exit
```text
let
  ...
in
  ...
end
```
**Explanation:**
- Entering a scope creates a new environment.
- Exiting the scope simply discards the inner environment.
- No explicit rollback is needed.

### C. Imperative-style insertion with chaining
```text
insert(bucket, x, v)
```
**Explanation:**
- The new binding is added directly to the table.
- If the identifier already exists in the same bucket, the new binding is usually inserted at the **head** of the chain.
- This naturally supports shadowing: the most recent binding is found first.

### D. Imperative-style scope restoration
```text
undo_stack.push(changes)
...
restore_from_undo_stack()
```
**Explanation:**
- Each insertion or deletion is recorded.
- When leaving a scope, the compiler replays the log backward to restore the previous state.
- This avoids copying the whole table, but requires extra bookkeeping.

### E. Symbol table lookup with shadowing
```text
lookup(x)
```
**Explanation:**
- The compiler searches for the most recent binding of `x`.
- If an inner scope defines `x`, that binding hides the outer one.
- This is why inserting new bindings at the head of a chain is useful in imperative implementations.

### F. String interning / unique representation
```text
string -> unique fixed-size value
```
**Explanation:**
- The compiler converts strings into a compact unique representation.
- Equality and hashing become faster because they operate on fixed-size values instead of full strings.
- In the lecture this optimized value is called an **atom**.

### G. Combining environments for multiple classes
```text
σ7 = σ2 + σ4 + σ6
```
**Explanation:**
- Separate symbol tables are built for different classes or compilation units.
- They are then combined into one larger environment so later references can see earlier declarations.
- This is useful for languages that allow forward references across classes.

---

## 3) Homework assignment explanation

The homework is about **semantic analysis and symbol tables**. It tests whether you understand how compilers manage names, scopes, and types.

### Question 1
This asks which implementation supports cheap scope restoration.
- The correct idea is that both a **functional persistent tree** and an **imperative table with an undo stack** can restore scope efficiently without copying the whole table.
- So the intended answer is **D) Both B and C are correct**.

### Question 2
This asks about shadowing in nested scopes.
- In the given Tiger code, `var a := "hello"` inside the `let` block shadows the outer parameter `a`.
- Therefore, at `print(a)` on line 8, `a` refers to the inner variable, whose type is **string**.

### Question 3
This asks how to insert a new binding in a chained hash table when an older binding with the same name already exists.
- The best choice is to insert the new binding at the **head** of the chain.
- This makes the newest binding visible first and preserves shadowing.
- So the intended answer is **C**.

### Question 4
This asks for the optimized fixed-size representation of strings used by the compiler.
- The answer is **atom**.

### Question 5
This asks how to support forward references across classes.
- The idea is to build separate symbol tables for each class and then combine them into a larger environment before compiling the dependent code.
- So the intended answer is **B**.

---

## 4) Quick summary

- **Functional symbol table:** immutable, insertion returns a new table.
- **Imperative symbol table:** mutable, insertion updates in place.
- **Functional advantage:** easy rollback by discarding newer versions.
- **Imperative advantage:** fast direct updates.
- **Shadowing:** newest binding should be found first.
- **Atom:** compact unique representation of strings.
- **Homework theme:** scope, shadowing, lookup, and environment construction.
