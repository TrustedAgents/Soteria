# Compiler Principles Notes: Symbol Tables

## 1) Functional vs. Imperative Symbol Tables

### Functional symbol table
A **functional symbol table** is immutable: inserting a new binding does **not** modify the existing table. Instead, it returns a **new table** that shares most of its structure with the old one.

- Old version stays available unchanged.
- New bindings are represented by newly created nodes only along the path that changes.
- This makes scope handling easy: when leaving a scope, the compiler simply discards the newer table and goes back to the older one.

### Imperative symbol table
An **imperative symbol table** is mutable: insertion **updates the table in place**.

- The same table object is changed directly.
- To support scope exit, the compiler must record enough information to undo changes later.
- This is often done with an **undo stack** or by saving/restoring pointers.

### Difference in insertion
- **Functional insertion:** creates and returns a new version of the table.
- **Imperative insertion:** modifies the current table directly.

In short:
- Functional = persistent, versioned, easy rollback by returning to an older version.
- Imperative = mutable, efficient updates, but needs extra bookkeeping for rollback.

---

## 2) Origin code and explanations

### A. Scope restoration idea
The lecture emphasizes that when the compiler exits a scope, it should restore the symbol table to its previous state. Two efficient approaches are:

- **Functional balanced tree:** insertion creates only a few new nodes, so restoring the old scope is just using the previous table version.
- **Imperative table with undo log:** insertion records changes, and scope exit replays the log backward to undo them.

### B. Example Tiger code
```tig
function f(a:int, b:int, c:int) =
(
  print_int(a+c);
  let 
    var j := a+b
    var a := "hello"
  in 
    print(a); 
    print_int(j)
  end;
  print_int(b)
)
```

#### Explanation
- The function parameters are `a`, `b`, and `c`.
- Inside the `let` block, a new variable `j` is declared as `a+b`.
- Then another variable named `a` is declared as `"hello"`. This **shadows** the outer parameter `a`.
- Therefore, inside `print(a)`, the name `a` refers to the inner string variable, not the function parameter.
- `print_int(j)` uses the local integer `j`.
- After the `end`, the inner scope disappears, so `print_int(b)` again refers to the function parameter `b`.

### C. Imperative hash table insertion with chaining
When using a hash table with external chaining, the most efficient scope-friendly insertion is to insert the new binding at the **head** of the chain.

```text
Insert new binding a ↦ τ2 at the head of the collision chain
```

#### Explanation
- If an older binding for the same identifier already exists, putting the new one at the front naturally implements **shadowing**.
- Lookup finds the most recent binding first.
- When leaving scope, the compiler can remove or ignore the head binding and reveal the older one again.

### D. String interning / unique identifier type
The presentation describes an optimization where string identifiers are converted into a unique fixed-size type so comparisons and hashing are faster.

```text
This optimized data type is called a symbol
```

#### Explanation
- Instead of repeatedly comparing full strings character by character, the compiler maps each identifier to a compact internal representation.
- Equality and hashing then operate on this compact value.
- This is a standard compiler optimization for symbol tables.

### E. Forward references across classes
For languages like Java, the compiler may need to allow references to declarations that appear later in the source.

```java
// package M;
class E { static int a = 5; }
class N { static int b = 10; static int a = E.a + b; }
class D { static int d = E.a + N.a; }
```

#### Explanation
- Each class can be analyzed with its own symbol table.
- These tables are then combined into a larger environment so that later classes can still see earlier declarations and cross-class references.
- This supports references such as `E.a` and `N.a` even when the compiler is processing multiple classes in a package.

---

## 3) Homework assignment summary

The homework is about **semantic analysis and symbol tables**. It asks you to understand how symbol tables support scope handling, shadowing, and efficient lookup.

### Question 1
This asks which implementation restores the symbol table after leaving a scope with minimal overhead.

- The key idea is that both a **functional persistent tree** and an **imperative table with undo logging** can support efficient rollback.

### Question 2
This asks you to trace the Tiger code and determine the type of `a` at the `print(a)` statement.

- Because the inner `let` declares `var a := "hello"`, the `a` inside `print(a)` is the **inner string variable**.

### Question 3
This asks how to insert a new binding into a chained hash table when an older binding with the same name already exists.

- The correct strategy is to insert the new binding at the **head** of the chain so it shadows the old one.

### Question 4
This asks for the name of the optimized fixed-size representation used for identifiers.

- The answer is the compiler’s internal **symbol** representation.

### Question 5
This asks how forward references are handled in a multi-class package.

- The idea is to build class-level environments and combine them into a larger environment so all needed symbols are visible during compilation.

---

## 4) Quick study summary

- **Functional symbol table:** immutable, returns a new version on insert.
- **Imperative symbol table:** mutable, updates in place and needs undo support for scope exit.
- **Shadowing:** newer bindings hide older ones in the same name chain.
- **Efficient chained hash insertion:** insert at the head.
- **Identifier optimization:** convert strings to compact symbols.
- **Forward references:** combine environments so later declarations can be resolved.

---

## 5) Key code snippets to remember

### Tiger scope example
```tig
function f(a:int, b:int, c:int) =
(
  print_int(a+c);
  let 
    var j := a+b
    var a := "hello"
  in 
    print(a); 
    print_int(j)
  end;
  print_int(b)
)
```

### Java package example
```java
// package M;
class E { static int a = 5; }
class N { static int b = 10; static int a = E.a + b; }
class D { static int d = E.a + N.a; }
```
