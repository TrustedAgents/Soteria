# Compiler Principles Lecture Notes: Symbol Tables

## 1) Functional vs. Imperative Symbol Tables

### Functional symbol table
A **functional** symbol table is treated as an immutable data structure.
- Insertion does **not** modify the existing table.
- Instead, `insert` returns a **new** table that shares most of its structure with the old one.
- This is often implemented with a persistent balanced tree.

**Insertion behavior:**
- To add a binding, the compiler creates new nodes only along the path from the root to the inserted key.
- The rest of the structure is reused.
- This makes it easy to “restore” an older scope: just keep the old table and discard the new one.

### Imperative symbol table
An **imperative** symbol table is mutable.
- Insertion **changes** the existing table in place.
- It is often implemented with a hash table.
- To support scope exit, the compiler must explicitly undo changes or save enough information to restore the previous state.

**Insertion behavior:**
- A new binding is usually inserted at the **head** of the bucket/chain.
- If an identifier already exists in an outer scope, the new binding shadows it.
- When leaving a scope, the compiler removes or rolls back the bindings added in that scope.

### Main difference in insertion
- **Functional:** insertion creates a new version of the table.
- **Imperative:** insertion mutates the current table.

So, functional tables are naturally persistent, while imperative tables need extra machinery to recover old scope states.

---

## 2) Origin code from the lecture and explanations

### A. Tiger function example with nested scope
```tiger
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
- Inside the function body, `print_int(a+c)` uses the parameter `a`.
- A `let` block introduces a new scope.
- `var j := a+b` defines `j` using the outer `a` and `b`.
- `var a := "hello"` creates a **new local `a`** that shadows the parameter `a` inside the `let` block.
- Therefore, `print(a)` prints the inner string-valued `a`, while `print_int(j)` uses `j` from the same block.
- After `end`, the inner `a` and `j` disappear, and `print_int(b)` again refers to the function parameter `b`.

### B. Package/class example showing forward references
```java
// package M;
class E { static int a = 5; }
class N { static int b = 10; static int a = E.a + b; }
class D { static int d = E.a + N.a; }
```

**Explanation:**
- This example shows why a compiler may need a symbol table that contains **all class-level declarations** before compiling individual class bodies.
- `N.a` refers to `E.a`, and `D.d` refers to both `E.a` and `N.a`.
- If the compiler processed classes strictly one-by-one without a combined environment, later references could fail.
- The lecture’s idea is to build a comprehensive environment for the package so all class symbols are visible when needed.

---

## 3) Key lecture ideas about symbol table modes

### Functional mode
- Uses persistent data structures.
- Good for scope nesting because old versions remain available.
- Restoring a previous scope is cheap: just reuse the old table.

### Imperative mode
- Uses mutable structures such as hash tables.
- Efficient for lookup and insertion.
- Needs an explicit mechanism for scope exit, such as:
  - an undo stack,
  - saved bucket heads,
  - or another rollback strategy.

### Shadowing
- When a new binding has the same name as an older one, the new binding should be found first in the current scope.
- In hash-table implementations, this is commonly done by inserting the new binding at the **front** of the chain.

### String interning / symbol optimization
- The compiler converts identifiers into a compact unique representation.
- This avoids repeated string comparisons.
- Hashing and equality become faster because they operate on the compact symbol representation instead of raw strings.

---

## 4) Homework assignment summary (`HW.pdf`)

The homework is about **semantic analysis and symbol tables**.

### Question 1
Asks which implementation method restores the symbol table when leaving a scope with minimal overhead.
- The key idea is that both:
  - a **functional persistent tree**, and
  - an **imperative table with an undo stack**
  can support efficient restoration.

### Question 2
Asks for the type of variable `a` at a specific `print(a)` in the Tiger example.
- The important concept is **scope shadowing**.
- The `a` inside the `let` block shadows the function parameter `a`.

### Question 3
Asks how to insert a new binding into an imperative hash-table symbol table when an older binding with the same name already exists.
- The correct idea is to insert the new binding at the **head** of the chain so it shadows the old one.

### Question 4
Asks for the optimized fixed-size representation of identifiers used by the compiler.
- This refers to a **symbol**-like interned representation.

### Question 5
Asks how forward references are handled in a Java-like package with multiple classes.
- The key idea is to build a combined environment containing all class symbols before compiling the bodies.

---

## 5) Short study summary

- **Functional symbol table:** immutable, persistent, easy scope rollback.
- **Imperative symbol table:** mutable, efficient, but needs rollback support.
- **Shadowing:** inner declarations hide outer ones.
- **Insertion difference:** functional creates a new version; imperative updates in place.
- **Optimization:** intern identifiers into compact symbols.
- **Forward references:** compile with a combined environment containing all declarations.
