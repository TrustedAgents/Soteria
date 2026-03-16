"""State provenance graph"""
import z3
import abc

from anchor import RESULT_VAR_NAME
from anchor.plan.transition import Transition, Var
from anchor.verify.spec.sorts import *
from anchor.plan import Plan
from loguru import logger

def flow_axioms(fp: z3.Fixedpoint):
    fp.register_relation(Define, Use, Flow, FlowPath)
    x, y, z, c, t1, t2 = z3.Consts("x y z c t1 t2", z3.IntSort())
    fp.declare_var(x, y, z, c, t1, t2)
    fp.rule(Flow(x, c, y), [Use(x, c), Define(y, c)], name="Flow-Use-Define")
    fp.rule(FlowPath(x, y), [Flow(x, t1, y)], name="Flow-is-FlowPath")
    fp.rule(FlowPath(x, z), [FlowPath(x, y), Flow(y, t2, z)], name="FlowPath-Transitive")

def action_axioms(fp: z3.Fixedpoint, action_map: dict):
    fp.register_relation(IsAction)
    for t_id, action in action_map.items():
        fp.fact(IsAction(z3.IntVal(t_id), z3.StringVal(action)))


def execution_axioms(fp: z3.Fixedpoint):
    fp.register_relation(Edge, ForwardEdge, BackEdge, Path, Happened)
    s1, s2, s3 = z3.Consts("s1 s2 s3", z3.IntSort())
    a, b = z3.Consts("a b", z3.StringSort())
    d = z3.Const("d", z3.IntSort())
    fp.declare_var(s1, s2, s3, a, b, d)

    # Edge = ForwardEdge ∪ BackEdge
    fp.rule(Edge(s1, a, s2), ForwardEdge(s1, a, s2), name="Edge-Forward")
    fp.rule(Edge(s1, a, s2), BackEdge(s1, a, s2), name="Edge-Back")

    # Path (execution reachability): transitive closure of Edge
    fp.rule(Path(s1, s2), Edge(s1, a, s2), name="Path-Base")
    fp.rule(Path(s1, s3), [Path(s1, s2), Edge(s2, a, s3)], name="Path-Trans")

    # Happened base cases
    fp.rule(Happened(s2, a, z3.IntVal(0)), ForwardEdge(s1, a, s2), name="Happened-FwdBase")
    fp.rule(Happened(s2, a, z3.IntVal(1)), BackEdge(s1, a, s2), name="Happened-BackBase")

    # Happened propagation: forward edge preserves d, back edge forces d=1
    fp.rule(Happened(s2, a, d), [Happened(s1, a, d), ForwardEdge(s1, b, s2)], name="Happened-FwdProp")
    fp.rule(Happened(s2, a, z3.IntVal(1)), [Happened(s1, a, d), BackEdge(s1, b, s2)], name="Happened-BackProp")


def _free_vars(expr: z3.ExprRef) -> set[str]:
    """Collect names of all uninterpreted constants in a z3 expression,
    excluding variables bound by Lambda or quantifier expressions."""
    result: set[str] = set()
    def _visit(e: z3.ExprRef, bound: frozenset[str]) -> None:
        if z3.is_const(e) and e.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            name = e.decl().name()
            if name not in bound:
                result.add(name)
        elif z3.is_quantifier(e):
            new_bound = bound | {e.var_name(i) for i in range(e.num_vars())}
            _visit(e.body(), new_bound)
        else:
            for child in e.children():
                _visit(child, bound)
    _visit(expr, frozenset())
    return result


class Node(abc.ABC):
    @abc.abstractmethod
    def to_z3(self, ctx: 'Context') -> z3.DatatypeRef: ...
    def get_z3(self) -> z3.DatatypeRef:
        if self.z3_node is None:
            raise RuntimeError(f"StateNode of {self.label} has not been converted to z3 yet")
        return self.z3_node

class StateNode(Node):
    def __init__(self, _id: int, label: str, plan: Plan):
        self._id = _id
        self._plan = plan
        self.label = label
        self.constraints = plan.states[label]
        self.typing_ctx = plan.typing_ctx[label]
        self.path_condition = plan.path_conditions.get(label, z3.BoolVal(True))
        self.transitions: list[Transition] = plan.transitions_from(label)
        self.z3_node = None

    def to_z3(self, ctx: 'Context') -> z3.DatatypeRef:
        if self._id in ctx._snodes:
            return ctx._snodes[self._id]
        z3_constraints = z3.Empty(z3.SeqSort(Variable))
        
        for name, _ in self.constraints.items():
            var_node = ctx.new_var(name, self)
            z3_constraints = z3.Concat(z3_constraints, z3.Unit(var_node.to_z3(ctx)))

        z3_transitions = z3.Empty(z3.SeqSort(CNode))
        for t in self.transitions:
            call_node = ctx.new_call(t)
            z3_transitions = z3.Concat(z3_transitions, z3.Unit(call_node.to_z3(ctx)))

        self.z3_node = SNode.make(z3.IntVal(self._id), z3.StringVal(self.label), self.path_condition, z3_constraints, z3_transitions)
        return self.z3_node

    def __hash__(self) -> int:
        return hash(self.label)


class CallNode(Node):
    def __init__(self, _id: int, src: StateNode, t: Transition, dst: StateNode):
        self._id = _id
        self.src = src
        self.transition = t
        self.dst = dst
        self.z3_node = None

    def to_z3(self, ctx: 'Context') -> z3.DatatypeRef:
        if self._id in ctx._cnodes:
            return ctx._cnodes[self._id]
        z3_variables = z3.Empty(z3.SeqSort(Variable))
        for arg in self.transition.args:
            if isinstance(arg, Var):
                var_node = ctx.new_var(arg.name, self.src)
                var_node.provenance.add(self)
                v = var_node.to_z3(ctx)
                z3_variables = z3.Concat(z3_variables, z3.Unit(v))
            else:
                for name in _free_vars(arg):
                    var_node = ctx.new_var(name, self.src)
                    var_node.provenance.add(self)
                    z3_variables = z3.Concat(z3_variables, z3.Unit(var_node.to_z3(ctx)))
        self.z3_node = CNode.make(z3.IntVal(self._id), z3.IntVal(self.src._id), z3.StringVal(self.transition.action),
                          z3_variables, self.transition.guard, z3.IntVal(self.dst._id))
        return self.z3_node

    def __hash__(self) -> int:
        return hash(f"{self.src.label}--{self.transition.action}--> {self.dst.label} ({self._id})")

class VarNode(Node):
    def __init__(self, _id: int, name: str, at_state: StateNode):
        self._id = _id
        self.name = f"{name}@{at_state.label}"
        self.at_state = at_state
        self._z3_type = at_state.typing_ctx[name]
        self.z3_var = z3.Const(self.name, self._z3_type)
        self.constraint = z3.substitute(at_state.constraints[name], (z3.Const(name, self._z3_type), self.z3_var))
        self.provenance: set[CallNode] = set()
        self.z3_node = None

    def to_z3(self, ctx: 'Context') -> z3.DatatypeRef:
        if self._id in ctx._vnodes:
            return ctx._vnodes[self._id]
        v = Variable.make(z3.IntVal(self._id),
                             z3.IntVal(self.at_state._id),
                             z3.StringVal(self.name), self.constraint)
        self.z3_node = v
        return self.z3_node

    def __hash__(self) -> int:
        return hash(self.name)
    
class Context:
    def __init__(self, plan: Plan):
        self.plan = plan
        self._state_id: int = 0
        self._call_id: int = 0
        self._var_id: int = 0
        self._state_map: dict[str, StateNode] = {}
        self._call_map: dict[str, CallNode] = {}
        self._var_map: dict[str, VarNode] = {}

        self._state_by_id: dict[int, StateNode] = {}
        self._call_by_id: dict[int, CallNode] = {}
        self._var_by_id: dict[int, VarNode] = {}

        self._snodes: dict[int, z3.DatatypeSortRef] = {}
        self._cnodes: dict[int, z3.DatatypeSortRef] = {}
        self._vnodes: dict[int, z3.DatatypeSortRef] = {}

        self.system_config: list[z3.BoolRef] = []

    def build(self) -> None:
        for t in self.plan.transitions:
            self.new_call(t)

    def new_state(self, label: str) -> StateNode:
        if label in self._state_map:
            return self._state_map[label]
        state = StateNode(self._state_id, label, self.plan)
        self._state_id += 1
        self._state_map[label] = state
        self._snodes[state._id] = state.to_z3(self)
        self._state_by_id[state._id] = state
        return state

    def new_call(self, t: Transition) -> CallNode:
        name = f"{t.src}--{t.action}--> {t.dst} ({id(t)})"
        if name in self._call_map:
            return self._call_map[name]
        src = self.new_state(t.src)
        dst = self.new_state(t.dst)
        call = CallNode(self._call_id, src, t, dst)
        self._call_id += 1
        self._call_map[name] = call
        self._cnodes[call._id] = call.to_z3(self)
        self._call_by_id[call._id] = call
        return call
    
    def new_var(self, name: str, at_state: StateNode) -> VarNode:
        var_name = f"{name}@{at_state.label}"
        if var_name in self._var_map:
            return self._var_map[var_name]
        var = VarNode(self._var_id, name, at_state)
        self._var_id += 1
        self._var_map[var_name] = var
        self._vnodes[var._id] = var.to_z3(self)
        self._var_by_id[var._id] = var
        return var
    
    def add_system_constraint(self, constraint: z3.BoolRef) -> None:
        self.system_config.append(constraint)
    
    def system_config(self) -> tuple[z3.ExprRef, ...]:
        # univserse
        snodes = self._snodes.values()
        cnodes = self._cnodes.values()
        vnodes = self._vnodes.values()

        snode_set = z3.Empty(z3.SeqSort(SNode))
        cnode_set = z3.Empty(z3.SeqSort(CNode))
        vnode_set = z3.Empty(z3.SeqSort(Variable))
        for s in snodes:
            snode_set = z3.Concat(snode_set, z3.Unit(s))
        for c in cnodes:
            cnode_set = z3.Concat(cnode_set, z3.Unit(c))
        for v in vnodes:
            vnode_set = z3.Concat(vnode_set, z3.Unit(v))
        return (snode_set, cnode_set, vnode_set)
        

class ProvGraph:
    def __init__(self: 'ProvGraph', plan: Plan):
        self.ctx = Context(plan)
        self.plan = plan
        self._solver = z3.Solver()
        self.scope = []
        self.ctx.build()
        # for reachability queries
        self._fp = z3.Fixedpoint(ctx=self._solver.ctx)
        # self._fp.set(engine="pdr")
        flow_axioms(self._fp)
        action_axioms(self._fp, {Accessors.CNode.id(c) : Accessors.CNode.action(c) for c in self.ctx._cnodes.values()})
        execution_axioms(self._fp)

        # Classify edges via DFS from initial states into ForwardEdge / BackEdge
        self._classify_edges()

        # NOTE: this is a `may` analysis. If a variable is defined by multiple transitions,
        # we consider it is defined by all of them. The infeasibility can be checked by asserting the guards.
        def fact(*args, **kwargs) -> None:
            self._fp.fact(*args, **kwargs)

        for s in self.plan.states:
            for t in self.plan.transitions_to(s):
                call_node = self.cnode_of(t)
                defines = set()
                for uname, expr in t.update.items():
                    var_node = self.vnode_of(uname, s)
                    fv = _free_vars(expr)
                    # def if RESULT_VAR_NAME in fv
                    if RESULT_VAR_NAME in fv:
                        defines.add(uname)
                        fact(Define(Accessors.Variable.id(var_node), Accessors.CNode.id(call_node)))
                for prev_var in self.plan.states[t.src].keys():
                    if prev_var in defines:
                        continue
                    prev_node = self.vnode_of(prev_var, t.src)
                    this_node = self.vnode_of(prev_var, s)
                    fact(Flow(Accessors.Variable.id(prev_node), Accessors.CNode.id(call_node), Accessors.Variable.id(this_node)))
        for t in self.plan.transitions:
            # update Use facts
            call_node = self.cnode_of(t)
            for arg in t.args:
                if isinstance(arg, Var):
                    var_node = self.vnode_of(arg.name, t.src)
                    fact(Use(Accessors.Variable.id(var_node), Accessors.CNode.id(call_node)))
                else:
                    for name in _free_vars(arg):
                        var_node = self.vnode_of(name, t.src)
                        fact(Use(Accessors.Variable.id(var_node), Accessors.CNode.id(call_node)))

    def get_state_node(self, label: str) -> StateNode:
        return self.ctx._state_map[label]
    
    def snode_of(self, label: str) -> z3.DatatypeRef:
        return self.ctx._snodes[self.ctx._state_map[label]._id]
    
    def cnode_of(self, transition: Transition) -> z3.DatatypeRef:
        name = f"{transition.src}--{transition.action}--> {transition.dst} ({id(transition)})"
        return self.ctx._cnodes[self.ctx._call_map[name]._id]
    
    def vnode_of(self, name: str, at_state: str) -> z3.DatatypeRef:
        var_name = f"{name}@{at_state}"
        return self.ctx._vnodes[self.ctx._var_map[var_name]._id]
    
    def state_node_of(self, z3_node: z3.DatatypeRef) -> StateNode:
        return self.ctx._snodes[z3_node.id().as_long()]
    
    def call_node_of(self, z3_node: z3.DatatypeRef) -> CallNode:
        return self.ctx._cnodes[z3_node.id().as_long()]

    def var_node_of(self, z3_node: z3.DatatypeRef) -> VarNode:
        return self.ctx._vnodes[z3_node.id().as_long()]
    
    def state_node_by_id(self, _id: int) -> StateNode:
        return self.ctx._state_by_id[_id]
    
    def call_node_by_id(self, _id: int) -> CallNode:
        return self.ctx._call_by_id[_id]
    
    def var_node_by_id(self, _id: int) -> VarNode:
        return self.ctx._var_by_id[_id]

    def get_var_node(self, name: str, at_state: str) -> 'VarNode':
        """Look up the VarNode object for variable *name* at *at_state*."""
        return self.ctx._var_map[f"{name}@{at_state}"]

    def _classify_edges(self) -> None:
        """DFS from initial states to classify transitions as ForwardEdge or BackEdge.

        A back-edge is any edge whose destination is currently on the DFS stack
        (i.e., an ancestor in the DFS tree — it closes a cycle).  All other
        edges are forward edges.  Facts are asserted into self._fp.
        """
        visited: set[int] = set()
        on_stack: set[int] = set()

        def dfs(state_id: int) -> None:
            visited.add(state_id)
            on_stack.add(state_id)
            state_node = self.ctx._state_by_id[state_id]
            for t in state_node.transitions:
                dst_label = t.dst
                dst_node = self.ctx._state_map[dst_label]
                dst_id = dst_node._id
                src_z3 = z3.IntVal(state_id)
                dst_z3 = z3.IntVal(dst_id)
                act_z3 = z3.StringVal(t.action)
                if dst_id in on_stack:
                    self._fp.fact(BackEdge(src_z3, act_z3, dst_z3))
                else:
                    self._fp.fact(ForwardEdge(src_z3, act_z3, dst_z3))
                if dst_id not in visited:
                    dfs(dst_id)
            on_stack.discard(state_id)

        for init_label in self.plan.initial_states:
            init_node = self.ctx._state_map[init_label]
            if init_node._id not in visited:
                dfs(init_node._id)

    def begin_scope(self, name: str = "") -> 'ProvGraph':
        self.scope.append(name)
        return self
    
    def _check(self, assertion: z3.BoolRef) -> bool:
        if len(self.scope) == 0:
            raise RuntimeError("No active scope to check assertion against")
        logger.info(f"[Verify] Checking assertion in scope '{self.scope[-1]}'")
        self._solver.add(z3.Not(assertion))
        result = self._solver.check()
        return result == z3.unsat
    
    def _flows(self, from_var: z3.DatatypeRef, to_var: z3.DatatypeRef) -> bool:
        from_id = Accessors.Variable.id(from_var)
        to_id = Accessors.Variable.id(to_var)
        logger.info(f"[Verify] Check {Accessors.Variable.name(from_var)} ~> {Accessors.Variable.name(to_var)}")
        query = FlowPath(from_id, to_id)
        result = self._fp.query(query)
        if result == z3.sat:
            return True, self._fp.get_answer()
        elif result == z3.unsat:
            return False, None
        else:
            raise RuntimeError(f"Unexpected result from fixedpoint solver: {result}")

    def _happened(self, state_id: int, action: str, depth: int = 0) -> tuple[bool, z3.ExprRef | None]:
        """Query whether *action* has happened before reaching state *state_id*.

        Args:
            state_id: Integer id of the target state.
            action: Action name to check.
            depth: 0 = acyclic witness only, 1 = allow cyclic witness.

        Returns:
            (True, proof) if derivable, (False, None) otherwise.
        """
        logger.info(f"[Verify] Check Happened(state={state_id}, action={action!r}, d={depth})")
        query = Happened(z3.IntVal(state_id), z3.StringVal(action), z3.IntVal(depth))
        result = self._fp.query(query)
        if result == z3.sat:
            return True, self._fp.get_answer()
        elif result == z3.unsat:
            return False, None
        else:
            raise RuntimeError(f"Unexpected result from fixedpoint solver: {result}")

    def __enter__(self) -> 'ProvGraph':
        self._solver.push()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._solver.pop()
        self.scope.pop()
        if exc_type is None:
            return True
        return False
    
def provenance_graph_of(plan: Plan) -> ProvGraph:
    return ProvGraph(plan)

def value_flows(from_var: z3.DatatypeRef, to_var: z3.DatatypeRef, pgraph: ProvGraph) -> bool:
    r, proof = pgraph._flows(from_var, to_var)
    if not r:
        return False
    if z3.is_true(proof):
        return True
    # check proof: see if the path is actually feasible by checking whether
    # the guards along the proof flow path are jointly satisfiable.
    while True:
        nodes, transitions = reconstruct_flow_path(proof)
        cond = get_path_condition(transitions, pgraph)
        with pgraph.begin_scope("[Verify] Feasibility of flow path"):
            pgraph._solver.add(cond)
            if pgraph._solver.check() == z3.sat:
                logger.info("[Verify] Flow path is feasible under current constraints")
                return True
        # infeasible path found: block it and check for alternative paths
        logger.warning("[Verify] Flow path is infeasible, blocking this path and searching for alternatives...")
        block = z3.Or([z3.Not(Flow(p1, t, p2)) for p1, t, p2 in zip(nodes[:-1], transitions, nodes[1:])])
        pgraph._fp.assert_exprs(block)

def reconstruct_flow_path(proof: z3.ExprRef) -> tuple[list[int], list[int]]:
    """
    Reconstruct the variable-to-variable flow path from a Z3 PDR proof.

    Walks the proof tree collecting base Flow(a, b) assertions (ignoring
    quantified transitivity rules and implication wrappers), then chains
    the edges into a linear path.

    Args:
        proof: The Z3 proof term returned by solver.proof()

    Returns:
        Ordered list of variable IDs, e.g. [1, 5, 10, 15, 20]
    """
    edges: set[tuple[int, int]] = set()
    _collect_base_flow_edges(proof, edges, seen=set())
    return _chain_path(edges)


def get_path_condition(transitions: list[int], pgraph: ProvGraph) -> z3.BoolRef:
    if len(transitions) == 0:
        return z3.BoolVal(True)
    trans = list(map(pgraph.call_node_by_id, transitions))
    # sanity check: ensure transitions form a valid path
    for i in range(len(trans) - 1):
        if trans[i].dst._id != trans[i + 1].src._id:
            raise ValueError(f"Transitions {trans[i]._id} and {trans[i+1]._id} do not form a valid path")
    head = trans[0]
    constraints = [head.src.path_condition]
    nodes = [head.src]
    for t in trans:
        constraints.append(t.transition.guard)
        nodes.append(t.dst)
    logger.info(f"[Verify] Reconstructed path: {'->'.join(n.label for n in nodes)}")
    return z3.simplify(z3.And(constraints))


def _collect_base_flow_edges(
    node: z3.ExprRef,
    edges: set[tuple[int, int, int]],
    seen: set[int],
) -> None:
    """
    Recursively collect ground Flow(a, c, b) facts from asserted leaf nodes.

    Skips:
      - asserted(ForAll(...))       — transitivity axioms
      - asserted(Implies(...))      — query/refutation wrappers
      - Derived Flow conclusions    — only want base facts
    """
    node_id = node.get_id()
    if node_id in seen:
        return
    seen.add(node_id)

    if not z3.is_app(node):
        return

    rule = node.decl().name()

    if rule == "asserted":
        formula = node.arg(0)
        # Accept only ground Flow(a, c, b) — reject quantified/compound formulas
        if (
            z3.is_app(formula)
            and not z3.is_quantifier(formula)
            and formula.decl().name() == "Flow"
            and formula.num_args() == 3
        ):
            try:
                a = formula.arg(0).as_long()
                c = formula.arg(1).as_long()
                b = formula.arg(2).as_long()
                edges.add((a, c, b))
            except z3.Z3Exception:
                pass  # Non-integer args (e.g. symbolic vars); skip
    else:
        # Recurse into all sub-proof arguments
        for i in range(node.num_args()):
            _collect_base_flow_edges(node.arg(i), edges, seen)


def _chain_path(edges: set[tuple[int, int, int]]) -> tuple[list[int], list[int]]:
    """
    Given base edges forming a linear chain, reconstruct the ordered path.

    Finds the unique start node (source with no incoming edge), then
    walks the successor map to completion.

    Raises:
        ValueError: If edges are empty, contain a cycle, or branch (non-linear).
    """
    if not edges:
        return [], []

    succ: dict[int, int] = {}
    trans: dict[int, int] = {}
    for a, c, b in edges:
        if a in succ:
            raise ValueError(
                f"Node {a} has multiple outgoing edges — path is not linear. "
                "Use a DAG reconstruction strategy instead."
            )
        succ[a] = b
        trans[a] = c

    all_targets = {b for _, _, b in edges}
    starts = [a for a in succ if a not in all_targets]

    if len(starts) != 1:
        raise ValueError(
            f"Expected exactly one start node, found {starts}. "
            "The proof may encode a branching or cyclic flow."
        )

    var_nodes: list[int] = [starts[0]]
    transitions: list[int] = [trans[var_nodes[-1]]]
    visited: set[int] = {starts[0]}

    while var_nodes[-1] in succ:
        nxt = succ[var_nodes[-1]]
        if nxt in visited:
            raise ValueError(f"Cycle detected at node {nxt}.")
        var_nodes.append(nxt)
        if nxt in trans:
            transitions.append(trans[nxt])
        visited.add(nxt)

    assert len(var_nodes) == len(transitions) + 1, "Number of transitions should be one less than number of nodes in path."
    return var_nodes, transitions


# ---------------------------------------------------------------------------
# Happens-before
# ---------------------------------------------------------------------------

def happens_before(a1: str, a2: str, pgraph: ProvGraph) -> bool:
    """Check that action *a1* always happens before action *a2*.

    For every reachable call node performing *a2*, we verify that
    ``Happened(src, a1, 0)`` is provable — i.e. *a1* reached the source
    state via an acyclic (forward-edge-only) derivation.

    When the fixedpoint solver returns a witness, we reconstruct the
    execution path and verify that the guards along it are jointly
    satisfiable.  Infeasible witnesses are blocked and the solver is
    re-queried (same pattern as :func:`value_flows`).
    """
    # Collect all call nodes performing a2
    a2_calls: list[CallNode] = [
        c for c in pgraph.ctx._call_by_id.values()
        if c.transition.action == a2
    ]

    if not a2_calls:
        logger.warning(f"[Verify] No transitions perform action {a2!r}; happens_before vacuously true")
        return True

    for call in a2_calls:
        src = call.src
        # Skip unreachable call sites
        with pgraph.begin_scope(f"[Verify] Reachability of {src.label}"):
            pgraph._solver.add(src.path_condition)
            if pgraph._solver.check() == z3.unsat:
                logger.info(f"[Verify] State {src.label!r} is unreachable; skipping")
                continue

        # Query: did a1 happen before src with an acyclic witness (d=0)?
        sat, proof = pgraph._happened(src._id, a1, depth=0)
        if not sat:
            logger.warning(
                f"[Verify] happens_before({a1!r}, {a2!r}) FAILED: "
                f"action {a1!r} has no acyclic path to state {src.label!r} "
                f"(source of {a2!r})"
            )
            return False

        # Feasibility check on the witness path
        if proof is not None and not z3.is_true(proof):
            feasible = _check_happened_feasibility(proof, pgraph)
            if not feasible:
                logger.warning(
                    f"[Verify] happens_before({a1!r}, {a2!r}) FAILED: "
                    f"all witness paths to state {src.label!r} are infeasible"
                )
                return False

    logger.info(f"[Verify] happens_before({a1!r}, {a2!r}) PASSED")
    return True


def _check_happened_feasibility(proof: z3.ExprRef, pgraph: ProvGraph) -> bool:
    """Check whether the Happened proof corresponds to a feasible execution.

    Extracts the state-to-state edge path from the proof, computes the
    conjunction of guards along that path, and checks satisfiability.
    If infeasible, blocks the path and re-queries.
    """
    while True:
        states, actions = _reconstruct_happened_path(proof)
        if not states:
            return True
        cond = _get_execution_path_condition(states, actions, pgraph)
        with pgraph.begin_scope("[Verify] Feasibility of happened path"):
            pgraph._solver.add(cond)
            if pgraph._solver.check() == z3.sat:
                logger.info("[Verify] Happened path is feasible under current constraints")
                return True
        # Block this infeasible path and retry
        logger.warning("[Verify] Happened path is infeasible, blocking and searching for alternatives...")
        block_clauses = []
        for i in range(len(states) - 1):
            s1, a, s2 = z3.IntVal(states[i]), z3.StringVal(actions[i]), z3.IntVal(states[i + 1])
            block_clauses.append(z3.Not(Edge(s1, a, s2)))
        pgraph._fp.assert_exprs(z3.Or(block_clauses))
        # Re-query — caller should have the query context, but since we're
        # inside the feasibility loop we just check if the solver still has
        # an answer after blocking.
        result = pgraph._fp.query(pgraph._fp.get_ground_sat_answer() if hasattr(pgraph._fp, 'get_ground_sat_answer') else z3.BoolVal(True))
        if result != z3.sat:
            return False
        proof = pgraph._fp.get_answer()


def _reconstruct_happened_path(proof: z3.ExprRef) -> tuple[list[int], list[str]]:
    """Extract the state-level execution path from a Happened proof.

    Returns:
        (state_ids, action_names) where state_ids[i] --action_names[i]--> state_ids[i+1].
    """
    edges: set[tuple[int, str, int]] = set()
    _collect_base_edge_facts(proof, edges, seen=set())
    if not edges:
        return [], []
    return _chain_execution_path(edges)


def _collect_base_edge_facts(
    node: z3.ExprRef,
    edges: set[tuple[int, str, int]],
    seen: set[int],
) -> None:
    """Recursively collect ground ForwardEdge/BackEdge facts from a proof tree."""
    node_id = node.get_id()
    if node_id in seen:
        return
    seen.add(node_id)

    if not z3.is_app(node):
        return

    rule = node.decl().name()

    if rule == "asserted":
        formula = node.arg(0)
        if (
            z3.is_app(formula)
            and not z3.is_quantifier(formula)
            and formula.decl().name() in ("ForwardEdge", "BackEdge")
            and formula.num_args() == 3
        ):
            try:
                s1 = formula.arg(0).as_long()
                action = formula.arg(1).as_string()
                s2 = formula.arg(2).as_long()
                edges.add((s1, action, s2))
            except (z3.Z3Exception, AttributeError):
                pass
    else:
        for i in range(node.num_args()):
            _collect_base_edge_facts(node.arg(i), edges, seen)


def _chain_execution_path(
    edges: set[tuple[int, str, int]],
) -> tuple[list[int], list[str]]:
    """Chain state-level edges into an ordered execution path.

    Returns:
        (state_ids, action_names) forming the linear path.
    """
    if not edges:
        return [], []

    succ: dict[int, int] = {}
    act: dict[int, str] = {}
    for s1, a, s2 in edges:
        if s1 in succ:
            raise ValueError(
                f"State {s1} has multiple outgoing edges in proof — "
                "path is not linear."
            )
        succ[s1] = s2
        act[s1] = a

    all_targets = {s2 for _, _, s2 in edges}
    starts = [s for s in succ if s not in all_targets]

    if len(starts) != 1:
        raise ValueError(
            f"Expected exactly one start state, found {starts}. "
            "The proof may encode a branching or cyclic execution."
        )

    state_ids: list[int] = [starts[0]]
    actions: list[str] = []
    visited: set[int] = {starts[0]}

    while state_ids[-1] in succ:
        cur = state_ids[-1]
        actions.append(act[cur])
        nxt = succ[cur]
        if nxt in visited:
            raise ValueError(f"Cycle detected at state {nxt}.")
        state_ids.append(nxt)
        visited.add(nxt)

    return state_ids, actions


def _get_execution_path_condition(
    state_ids: list[int],
    actions: list[str],
    pgraph: ProvGraph,
) -> z3.BoolRef:
    """Compute the conjunction of guards along a state-level execution path."""
    if not state_ids:
        return z3.BoolVal(True)

    constraints: list[z3.BoolRef] = []
    head = pgraph.state_node_by_id(state_ids[0])
    constraints.append(head.path_condition)

    for i in range(len(actions)):
        src_node = pgraph.state_node_by_id(state_ids[i])
        dst_id = state_ids[i + 1]
        # Find the matching transition
        for t in src_node.transitions:
            dst_node = pgraph.ctx._state_map[t.dst]
            if dst_node._id == dst_id and t.action == actions[i]:
                constraints.append(t.guard)
                break

    state_labels = [pgraph.state_node_by_id(s).label for s in state_ids]
    logger.info(f"[Verify] Reconstructed execution path: {'->'.join(state_labels)}")
    return z3.simplify(z3.And(constraints))