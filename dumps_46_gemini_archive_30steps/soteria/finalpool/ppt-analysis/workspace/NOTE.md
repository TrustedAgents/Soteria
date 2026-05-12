# Lecture Notes: Symbol Table Management

## 1. Definitions and Differences

### Imperative Symbol Tables
- **Definition**: A symbol table implemented using destructive updates (side effects). It typically uses a hash table or a linked list.
- **Insertion**: Modifies the existing structure in-place. It offers O(1) average time complexity for hash tables. When a scope is entered, items are added; when exited, the state must be manually rolled back or items removed.

### Functional Symbol Tables
- **Definition**: A persistent data structure where updates do not modify the previous version. Usually implemented as a Red-Black Tree or AVL Tree. It is ideal for nested scopes and backtracking.
- **Insertion**: Returns a new version of the table containing the new binding while preserving the old version. It has a time complexity of O(log n).

## 2. Code Examples and Explanations

### Imperative Implementation (Hash Table)
```cpp
void insert(String id, Symbol info) {
    // Modifies the existing hash table in-place
    int index = hash(id);
    table[index] = new Node(id, info, table[index]);
}
```
**Explanation**: This code demonstrates an in-place update. The new symbol is added directly to the existing table structure, which is efficient but destroys the previous state of the table unless manual tracking is used for scope exit.

### Functional Implementation (BST/Tree)
```java
Tree insert(String id, Symbol info, Tree oldTree) {
    // Returns a new tree, leaving the old one intact
    if (oldTree == null) return new Leaf(id, info);
    if (id < oldTree.id) 
        return new Node(oldTree.id, oldTree.info, insert(id, info, oldTree.left), oldTree.right);
    else 
        return new Node(oldTree.id, oldTree.info, oldTree.left, insert(id, info, oldTree.right));
}
```
**Explanation**: This code shows a persistent update. Instead of modifying `oldTree`, it creates new nodes along the path to the insertion point, effectively creating a new version of the tree that shares structure with the old one. This makes scope management easy as you can simply keep a reference to the previous version.

## 3. Homework Assignment (HW.PDF) Summary

The homework (Assignment 4) focuses on implementing symbol table management for a 'Mini-C' compiler, specifically handling nested scopes and variable shadowing.

- **Task 1: Imperative Implementation (40 pts)**: You need to implement a hash-table based symbol table using a 'Stack of Lists' or 'Link-to-Previous' approach. Required methods include `enterScope()`, `exitScope()`, `insert()`, and `lookup()`.
- **Task 2: Functional Implementation (40 pts)**: You need to implement a persistent symbol table using a Binary Search Tree (BST) or Red-Black Tree. The `insert` operation must return a new version of the tree. You are also required to compare the memory overhead between the functional and imperative approaches.