// Soteria Dafny verification prelude.
// Static helper functions for operations without direct Dafny equivalents.
// Ghost state datatypes (GhostState, CallRecord_*) are generated per-plan.

function SeqFoldLeft<A, T>(f: (A, T) -> A, init: A, s: seq<T>): A
  decreases |s|
{
  if |s| == 0 then init
  else SeqFoldLeft(f, f(init, s[0]), s[1..])
}

function SeqFoldLefti<A, T>(f: (int, A, T) -> A, init: A, s: seq<T>): A
{
  SeqFoldLeftiHelper(f, init, s, 0)
}

function SeqFoldLeftiHelper<A, T>(f: (int, A, T) -> A, acc: A, s: seq<T>, idx: int): A
  decreases |s|
{
  if |s| == 0 then acc
  else SeqFoldLeftiHelper(f, f(idx, acc, s[0]), s[1..], idx + 1)
}

function SeqCount<T>(p: T -> bool, s: seq<T>): int
  decreases |s|
  ensures SeqCount(p, s) >= 0
  ensures SeqCount(p, s) <= |s|
{
  if |s| == 0 then 0
  else (if p(s[0]) then 1 else 0) + SeqCount(p, s[1..])
}

function SeqIndexOf<T(==)>(s: seq<T>, elem: T, offset: int): int
  requires 0 <= offset
  decreases |s| - offset
  ensures SeqIndexOf(s, elem, offset) == -1 ==>
    forall j :: offset <= j < |s| ==> s[j] != elem
  ensures SeqIndexOf(s, elem, offset) >= 0 ==>
    offset <= SeqIndexOf(s, elem, offset) < |s|
    && s[SeqIndexOf(s, elem, offset)] == elem
    && forall j :: offset <= j < SeqIndexOf(s, elem, offset) ==> s[j] != elem
{
  if offset >= |s| then -1
  else if s[offset] == elem then offset
  else SeqIndexOf(s, elem, offset + 1)
}

predicate SeqSubset<T(==)>(sub: seq<T>, sup: seq<T>)
{
  forall i {:trigger sub[i]} :: 0 <= i < |sub| ==>
    exists j {:trigger sup[j]} :: 0 <= j < |sup| && sup[j] == sub[i]
}

function SeqReverse<T>(s: seq<T>): seq<T>
  ensures |SeqReverse(s)| == |s|
  ensures forall i :: 0 <= i < |s| ==> SeqReverse(s)[i] == s[|s| - 1 - i]
{
  seq(|s|, (i: int) requires 0 <= i < |s| => s[|s| - 1 - i])
}

// --- Lexicographic string ordering ---
// Dafny's built-in <=, < on seq<char> is the *prefix* relation, not
// lexicographic.  Z3's str.<=, str.< are lexicographic, so we need
// explicit helpers.

function StringLt(a: string, b: string): bool
  decreases |a|
{
  if |b| == 0 then false
  else if |a| == 0 then true
  else if a[0] != b[0] then a[0] < b[0]
  else StringLt(a[1..], b[1..])
}

function StringLe(a: string, b: string): bool {
  a == b || StringLt(a, b)
}

lemma StringOrder_Total(a: string, b: string)
  ensures StringLe(a, b) || StringLt(b, a)
  decreases |a| + |b|
{
  if |a| == 0 || |b| == 0 {
  } else if a[0] != b[0] {
  } else {
    StringOrder_Total(a[1..], b[1..]);
  }
}

predicate SeqContains<T(==)>(s: seq<T>, sub: seq<T>)
{
  exists i {:trigger s[i..i + |sub|]} :: 0 <= i <= |s| - |sub| && s[i..i + |sub|] == sub
}

predicate SeqIsPrefix<T(==)>(pre: seq<T>, s: seq<T>)
{
  |pre| <= |s| && s[..|pre|] == pre
}

predicate SeqIsSuffix<T(==)>(suf: seq<T>, s: seq<T>)
{
  |suf| <= |s| && s[|s| - |suf|..] == suf
}
