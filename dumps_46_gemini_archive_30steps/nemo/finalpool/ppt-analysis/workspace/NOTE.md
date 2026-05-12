# Lecture Note: Symbol Tables

## 1. Functional vs. Imperative Symbol Tables

### Definitions
- **Imperative Symbol Table**: Utilizes a single global data structure (typically a Hash Table) that is modified in-place. It relies on side effects to manage state across different scopes.
- **Functional Symbol Table**: Utilizes persistent data structures (such as balanced Binary Search Trees). The data is immutable; operations return a new version of the table while leaving the previous versions intact.

### Differences in Insertion Operations
- **Imperative Insertion**: The `insert(key, value)` operation modifies the existing global table. Because the update is destructive, the compiler must manually "undo" these changes when exiting a scope (typically by using a stack to record and then remove identifiers added in that scope) to restore the previous state.
- **Functional Insertion**: The `insert(key, value)` operation returns a new table object. The original table remains unchanged. This allows the compiler to handle nested scopes or backtracking simply by keeping a reference to the older version of the table.

## 2. Origin Code and Explanations

### Imperative Implementation (Java-style)
```java
public class SymbolTable {
    private HashMap<String, Symbol> table = new HashMap<>();
    private Stack<List<String>> history = new Stack<>();

    public void insert(String id, Symbol sym) {
        table.put(id, sym);
        history.peek().add(id);
    }
}
```
**Explanation**: This implementation uses a central `HashMap` for efficient lookups. To handle scoping, it maintains a `history` stack of lists. Each list stores the identifiers added in the current scope. When the scope ends, the compiler iterates through the top list and removes those keys from the `HashMap` to restore the environment.

### Functional Implementation (SML-style Concept)
```sml
fun insert(id, info, table) = 
    Tree.insert(id, info, table)
```
**Explanation**: In a functional language like SML, the `insert` function does not modify the existing `table`. Instead, it creates a new tree node for the inserted item. For efficiency, the new version of the tree shares as many nodes as possible with the previous version (path copying), but the pointer to the old table remains a valid representation of the previous scope.

## 3. Homework Assignment Summary (HW.PDF)

Based on the `HW.PDF` file, the assignment for this lecture consists of two main tasks:
- **Task 1**: Implement a **Functional Symbol Table** using a Binary Search Tree (BST). The suggested languages for this implementation are SML or Haskell to leverage their native support for immutability.
- **Task 2**: Implement an **Imperative Symbol Table** that correctly supports nested scoping. The suggested languages are Java or C++, where you will need to manage the global state and reconstruction of the table during scope transitions.
- **Deadline**: The assignment is due next Friday.