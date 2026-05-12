# Lecture Notes: Symbol Table Management

## 1. Definitions and Differences

### Imperative Symbol Tables
- **Definition**: A symbol table implemented using destructive updates (side effects). It typically utilizes data structures like hash tables or linked lists.
- **Insertion**: Modifies the existing structure in-place. It offers O(1) average time complexity for hash tables. When entering a new scope, items are added; when exiting, the state must be manually rolled back or items removed.

### Functional Symbol Tables
- **Definition**: A persistent data structure where updates do not modify the previous version. These are usually implemented as balanced trees (e.g., Red-Black or AVL Trees).
- **Insertion**: Instead of modifying the table, it returns a new version of the table containing the new binding while preserving the old version. It has a time complexity of O(log n). This is ideal for nested scopes and backtracking.

## 2. Code Examples and Explanations

### Imperative Implementation (Hash Table with Side Effects)
```c
/* Imperative Insertion Example */
void insert(SymbolTable *st, char *id, Binding *b) {
    int index = hash(id);
    b->next = st->table[index];
    st->table[index] = b;
    /* Track change for scope exit */
    push_undo_stack(st, id);
}
```
**Explanation**: This code demonstrates an in-place update. The new binding is prepended to the linked list at the hashed index. An undo stack is maintained to revert these changes when the current scope ends.

### Functional Implementation (Persistent Tree)
```sml
(* Functional Insertion Example *)
fun insert(id, binding, Empty) = Node(Empty, (id, binding), Empty)
  | insert(id, binding, Node(left, (k, v), right)) =
    if id < k then Node(insert(id, binding, left), (k, v), right)
    else if id > k then Node(left, (k, v), insert(id, binding, right))
    else Node(left, (id, binding), right)
```
**Explanation**: This functional approach (using SML-like syntax) creates new nodes along the path to the insertion point, effectively creating a new version of the tree while sharing unchanged subtrees with the previous version.

## 3. Homework Assignment (HW.PDF) Summary

The assignment focuses on implementing both types of symbol tables to handle nested scopes:

- **Task 1: Imperative Symbol Table (40 pts)**: Requires implementing a hash-table with `push_scope()` and `pop_scope()`. You must use a stack to track changes for undoing them upon scope exit and ensure correct shadowing and lookup (returning the most recent binding).
- **Task 2: Functional Symbol Table (40 pts)**: Requires implementing a persistent symbol table using a Binary Search Tree (BST). The `insert` operation must return a new tree without modifying the original, demonstrating how previous versions of the table remain accessible.