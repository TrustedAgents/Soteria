"""State provenance graph"""
import z3
import abc

from anchor import RESULT_VAR_NAME
from anchor.plan.transition import Transition, Var
from anchor.verify.spec.sorts import *
from anchor.plan import Plan
from loguru import logger

def flow_axioms(fp: z3.Fixedpoint):
    fp.register_relation(Define, Use, Flow, Path)
    x, y, z, c, t1, t2 = z3.Consts("x y z c t1 t2", z3.IntSort())
    fp.declare_var(x, y, z, c, t1, t2)
    fp.rule(Flow(x, c, y), [Use(x, c), Define(y, c)], name="Flow-Use-Define")
    fp.rule(Path(x, y), [Flow(x, t1, y)], name="Flow-is-Path")
    fp.rule(Path(x, z), [Path(x, y), Flow(y, t2, z)], name="Path-Transitive")

def action_axioms(fp: z3.Fixedpoint, action_map: dict):
    fp.register_relation(IsAction)
    for t_id, action in action_map.items():
        fp.fact(IsAction(z3.IntVal(t_id), z3.StringVal(action)))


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
        query = Path(from_id, to_id)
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