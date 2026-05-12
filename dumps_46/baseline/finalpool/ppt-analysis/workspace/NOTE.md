# Compiler Principles — Symbol Tables and Homework Notes

## 1) Functional vs. Imperative Symbol Tables

### Functional symbol table
A **functional** symbol table is treated like an immutable data structure.
- Insertion does **not** modify the existing table.
- Instead, it returns a **new table** that shares most of its structure with the old one.
- This is often implemented with a persistent balanced binary search tree.

**Key idea:** when you add a binding, only the nodes on the search path are newly created; the rest of the tree is reused.

### Imperative symbol table
An **imperative** symbol table is mutable.
- Insertion **changes the existing table in place**.
- A common implementation is a hash table with chaining.
- To support scope exit, the compiler must remember what changed so it can undo those changes later.

### Difference in insertion operations
- **Functional insertion:** create and return a new version of the table.
- **Imperative insertion:** update the current table directly.

In the lecture context, both approaches can support scope handling, but they do it differently:
- Functional tables naturally preserve old versions.
- Imperative tables usually need an **undo log / stack** to restore the previous state when leaving a scope.

---

## 2) Origin code and explanations

### A. Tiger example with nested scope and shadowing
```tig
1 function f(a:int, b:int, c:int) =
2 (
3   print_int(a+c);
4   let 
5     var j := a+b
6     var a := "hello"
7   in 
8     print(a); 
9     print_int(j)
10  end;
11  print_int(b)
12 )
```

**Explanation:**
- The function `f` has parameters `a`, `b`, and `c`.
- Inside the `let ... in ... end` block:
  - `j` is defined as `a+b`.
  - A new local variable `a` is declared with value `"hello"`.
- This inner `a` **shadows** the function parameter `a` only inside the `let` block.
- Therefore, at line 8, `print(a)` refers to the inner `a`, whose type is **string**.
- `print_int(j)` uses `j`, which is an integer.
- After the `end`, the inner `a` disappears and the outer parameter `a` becomes visible again.

### B. Functional-style insertion idea
```text
insert(x, t)
```

**Explanation:**
- In a functional symbol table, `insert` returns a new table.
- The old table remains unchanged.
- This is useful for scope nesting because entering a scope can produce a new environment, and leaving the scope simply means discarding it.
- The lecture’s main point is that the cost is mostly in creating a few new nodes/pointers, not copying the whole table.

### C. Imperative-style insertion with shadowing
```text
insert(x, t)
```

**Explanation:**
- In an imperative symbol table, inserting a new binding for an identifier that already exists should usually place the new binding at the **head** of the chain.
- This makes the new binding visible first, which naturally implements **shadowing**.
- When the scope ends, the compiler can restore the old binding by undoing the insertion.

### D. String-to-symbol optimization
```text
string -> symbol
```

**Explanation:**
- The compiler converts identifier strings into compact unique values called **symbols**.
- After interning, comparisons become fast integer-like comparisons instead of repeated character-by-character string comparisons.
- Hashing also becomes cheaper.

### E. Combining environments for multiple classes/packages
```text
σ7 = σ2 + σ4 + σ6
```

**Explanation:**
- Each class can have its own environment/symbol table.
- These are combined into a larger environment so that references across classes can be resolved.
- This is how forward references can be handled when compiling a group of related classes together.

---

## 3) Homework assignment summary (`HW.pdf`)

The homework is about **semantic analysis and symbol tables**.

### Question 1
Asks which implementation supports restoring the symbol table when leaving a scope with minimal overhead.
- The correct idea is that both:
  - a **functional persistent tree**, and
  - an **imperative table with an undo stack**
  can restore scope efficiently.
- So the intended answer is **D) Both B and C are correct**.

### Question 2
Given the Tiger code, it asks for the type of `a` at `print(a)` inside the `let` block.
- The inner `var a := "hello"` shadows the outer parameter `a:int`.
- So the type is **string**.

### Question 3
Asks how to insert a new binding when an older binding for the same identifier already exists in a chained hash table.
- The correct scope-friendly behavior is to **insert at the head of the chain**.
- That makes the new binding shadow the old one.
- So the intended answer is **C**.

### Question 4
Asks for the optimized fixed-size identifier type used instead of raw strings.
- This is called a **symbol**.

### Question 5
Asks how Java-like forward references are handled across classes.
- The idea is to build separate class environments and then combine them into one larger environment before compiling the classes that need cross-references.
- So the intended answer is **B**.

---

## 4) Quick answer key

- Functional vs imperative symbol tables: functional = immutable/persistent; imperative = mutable/in-place.
- Insertion difference: functional returns a new table; imperative updates the current one.
- HW1: **D**
- HW2: **string**
- HW3: **C**
- HW4: **symbol**
- HW5: **B**
