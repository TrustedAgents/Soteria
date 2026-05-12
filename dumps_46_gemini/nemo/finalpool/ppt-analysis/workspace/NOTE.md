# Compiler Principles: Symbol Table Management - Lecture Notes

## 1. Functional vs. Imperative Symbol Tables

### Definitions
- **Imperative Symbol Tables**: These are based on destructive updates. They typically use a single global Hash Table to store identifier bindings. When the compiler enters a new scope, it pushes new bindings, and when it exits, it must manually "undo" or pop those changes to restore the previous state.
- **Functional Symbol Tables**: These use persistent data structures, such as Red-Black Trees or AVL Trees. Instead of modifying the table in place, an insertion operation returns a new version of the table while preserving the old one.

### Differences in Insertion Operations
- **Imperative Insertion**: Modifies the existing data structure directly (destructive). It is generally **O(1)** on average but requires a side-stack or auxiliary structure to track changes for scope management (undo operations).
- **Functional Insertion**: Creates a new path in the tree (persistence), returning a new table reference. It is **O(log n)** and naturally handles scoping by simply keeping a reference to the previous table state; no explicit "undo" is needed.

## 2. Code Implementation and Explanations

### Imperative Implementation (Hash Table)
```c
/* Code from Presentation - Slide 5 */
void insert(Symbol s, Binder b) {
    int index = hash(s);
    b->next = hashtable[index];
    hashtable[index] = b;
}
```
**Explanation**: This code performs a destructive update by inserting a new `Binder` at the head of a linked list at a specific `hashtable` index. It modifies a global table in-place. To handle scope exit, the compiler must track these insertions to pop them later.

### Functional Implementation (Binary Search Tree)
```c
/* Code from Presentation - Slide 6 */
Table insert(Symbol s, Binder b, Table t) {
    if (t == NULL) return Tree(s, b, NULL, NULL);
    else if (s < t->key) 
        return Tree(t->key, t->value, insert(s, b, t->left), t->right);
    else if (s > t->key)
        return Tree(t->key, t->value, t->left, insert(s, b, t->right));
    else
        return Tree(s, b, t->left, t->right);
}
```
**Explanation**: This recursive function inserts a symbol into a BST. Instead of modifying the existing tree `t`, it uses the `Tree(...)` constructor to create new nodes along the insertion path, effectively returning a new version of the table. This allows the compiler to keep a pointer to the old `Table` for simple scope restoration.

## 3. Homework Assignments Explanation (HW.pdf)

### Question 1: Scope Restoration
- **Summary**: The question asks how to efficiently restore the symbol table state when exiting a scope without deep-copying the data structure.
- **Answer**: The correct method is using a **functional-style balanced binary search tree** (Option B). Because it is persistent, it only creates new nodes along the path to the root (pointer manipulation), keeping the previous state accessible for almost zero cost.

### Question 2: Computational Complexity
- **Summary**: Compares insertion time complexity.
- **Answer**: **Imperative Hash Tables** provide **O(1)** average complexity, whereas **Functional BSTs** provide **O(log n)** complexity.