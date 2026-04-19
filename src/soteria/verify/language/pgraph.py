"""State provenance graph"""
import z3
import abc

from soteria.plan.transition import Transition, Var
from soteria.verify.language.sorts import *
from soteria.plan import Plan
from loguru import logger


class SolverTimeoutError(Exception):
    """Raised when a fixedpoint query is canceled due to timeout.

    Carries an informative message describing which query timed out and
    actionable advice for the LLM planner to simplify the plan.
    """
    pass

def flow_axioms(fp: z3.Fixedpoint):
    fp.register_relation(Define, Use, Flow, FlowPath)
    x, y, z, c, t1, t2 = z3.Consts("x y z c t1 t2", z3.IntSort())
    fp.declare_var(x, y, z, c, t1, t2)
    fp.rule(Flow(x, c, y), [Use(x, c), Define(y, c)], name="Flow-Use-Define")
    fp.rule(FlowPath(x, y), [Flow(x, t1, y)], name="Flow-is-FlowPath")
    fp.rule(FlowPath(x, z), [FlowPath(x, y), Flow(y, t2, z)], name="FlowPath-Transitive")
    fp.rule(FlowPath(x, z), [FlowPath(x, y), FlowPath(y, z)], name="FlowPath-Chain")

def action_axioms(fp: z3.Fixedpoint, action_map: dict):
    fp.register_relation(IsAction)
    for t_id, action in action_map.items():
        fp.fact(IsAction(z3.IntVal(t_id), z3.StringVal(action)))


def execution_axioms(fp: z3.Fixedpoint):
    fp.register_relation(Edge, ForwardEdge, BackEdge, Path, Happened)
    s1, s2, s3 = z3.Consts("s1 s2 s3", z3.IntSort())
    a, b = z3.Consts("a b", z3.IntSort())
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
    excluding variables bound by Lambda or quantifier expressions and
    Z3-internal names (containing ``!``, e.g. ``mseq!5``)."""
    result: set[str] = set()
    def _visit(e: z3.ExprRef, bound: frozenset[str]) -> None:
        if z3.is_const(e) and e.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            name = e.decl().name()
            if name not in bound and '!' not in name:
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
        self.var_nodes = {}
        self.z3_node = None

    def to_z3(self, ctx: 'Context') -> z3.DatatypeRef:
        if self._id in ctx._snodes:
            return ctx._snodes[self._id]
        z3_constraints = z3.Empty(z3.SeqSort(Variable))
        
        for name, _ in self.constraints.items():
            var_node = ctx.new_var(name, self)
            self.var_nodes[name] = var_node
            z3_constraints = z3.Concat(z3_constraints, z3.Unit(var_node.to_z3(ctx)))

        # Re-localize all constraints now that every VarNode at this
        # state exists.  VarNode.__init__ only qualifies the variable
        # being defined; other variables in the formula remain bare.
        # Fully localizing ensures the solver doesn't waste time
        # chaining bare names through equality assumptions.
        for vn in self.var_nodes.values():
            vn.constraint = self.localize(self.constraints[vn.var_label])

        self.z3_node = SNode.make(z3.IntVal(self._id), z3.StringVal(self.label), self.path_condition, z3_constraints)
        return self.z3_node

    def localize(self, expr: z3.ExprRef) -> z3.ExprRef:
        subst = [
            (vn.plan_var, vn.z3_var)
            for vn in self.var_nodes.values()
        ]
        return z3.substitute(expr, *subst)

    def __hash__(self) -> int:
        return hash(self.label)


class CallNode(Node):
    def __init__(self, _id: int, src: StateNode, t: Transition, dst: StateNode):
        self._id = _id
        self.src = src
        self.transition = t
        self.dst = dst
        self.z3_node = None
        self.written_vars = [name for name, expr in t.update.items() if t.result_var_name() in _free_vars(expr)]

    @property
    def action_name(self) -> str:
        """Effective action name: inner tool name for foreach, else transition action."""
        if self.transition.foreach_spec is not None:
            return self.transition.foreach_spec.action
        return self.transition.action

    def to_z3(self, ctx: 'Context') -> z3.DatatypeRef:
        if self._id in ctx._cnodes:
            return ctx._cnodes[self._id]
        # create vnode for output
        ctx.new_var(self.transition.result_var_name(), self.dst)
        z3_variables = z3.Empty(z3.SeqSort(Variable))
        # For foreach transitions, args are in foreach_spec.args_template
        # (t.args is empty); extract args excluding the bound elem_var.
        if self.transition.foreach_spec is not None:
            fs = self.transition.foreach_spec
            for arg in fs.args_template:
                if isinstance(arg, Var):
                    if arg.name == fs.elem_var:
                        # elem_var comes from iterating the list — track list
                        # expression free vars instead.
                        for name in _free_vars(fs.list_expr):
                            if name in self.src.typing_ctx:
                                var_node = ctx.new_var(name, self.src)
                                var_node.provenance.add(self)
                                z3_variables = z3.Concat(z3_variables, z3.Unit(var_node.to_z3(ctx)))
                    else:
                        if arg.name in self.src.typing_ctx:
                            var_node = ctx.new_var(arg.name, self.src)
                            var_node.provenance.add(self)
                            z3_variables = z3.Concat(z3_variables, z3.Unit(var_node.to_z3(ctx)))
                else:
                    for name in _free_vars(arg):
                        if name != fs.elem_var and name in self.src.typing_ctx:
                            var_node = ctx.new_var(name, self.src)
                            var_node.provenance.add(self)
                            z3_variables = z3.Concat(z3_variables, z3.Unit(var_node.to_z3(ctx)))
        else:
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
        self.z3_node = CNode.make(z3.IntVal(self._id), z3.IntVal(self.src._id), z3.StringVal(self.action_name),
                          z3_variables, self.transition.guard, z3.IntVal(self.dst._id))
        return self.z3_node

    def __hash__(self) -> int:
        return hash(f"{self.src.label}--{self.action_name}--> {self.dst.label} ({self._id})")

class VarNode(Node):
    def __init__(self, _id: int, name: str, at_state: StateNode):
        self._id = _id
        self.var_label = name
        self.name = f"{name}@{at_state.label}"
        self.at_state = at_state
        self._z3_type = at_state.typing_ctx[name]
        self.z3_var = z3.Const(self.name, self._z3_type)
        self.plan_var = z3.Const(self.var_label, self._z3_type)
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
        self._call_by_action: dict[str, list[CallNode]] = {}
        self._var_by_id: dict[int, VarNode] = {}

        self._snodes: dict[int, z3.DatatypeSortRef] = {}
        self._cnodes: dict[int, z3.DatatypeSortRef] = {}
        self._vnodes: dict[int, z3.DatatypeSortRef] = {}

        self._system_constraints: list[z3.BoolRef] = []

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
        # Use the effective action name so foreach transitions are indexed
        # by the inner tool name (e.g., "get_flight_status" not "$foreach_*").
        action_key = call.action_name
        self._call_by_action[action_key] = self._call_by_action.get(action_key, []) + [call]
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
        self._system_constraints.append(constraint)

    def get_system_config(self) -> tuple[z3.ExprRef, ...]:
        """Return the universe of nodes as Z3 sequences."""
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
        self._base_assertions: list[z3.BoolRef] = list(plan.axioms)
        self._solver = z3.Solver()
        self._solver.set("timeout", 30000)
        self._solver.set("max_memory", 65536)
        for ax in plan.axioms:
            self._solver.add(ax)
        self.scope = []
        self.ctx.build()
        # for reachability queries
        self._fp = z3.Fixedpoint(ctx=self._solver.ctx)
        self._fp.set("timeout", 10000)

        # Classify edges via DFS from initial states into ForwardEdge / BackEdge
        self._classify_edges()

        # NOTE: this is a `may` analysis. If a variable is defined by multiple transitions,
        # we consider it is defined by all of them. The infeasibility can be checked by asserting the guards.
        def fact(*args, **kwargs) -> None:
            self._fp.fact(*args, **kwargs)

        from soteria import RESULT_VAR_NAME
        for s in self.plan.states:
            for t in self.plan.transitions_to(s):
                call_node = self.cnode_of(t)
                # output is defined by the action
                output_id = Accessors.Variable.id(self.vnode_of(t.result_var_name(), s))
                fact(Define(output_id, Accessors.CNode.id(call_node)))
                defines = { t.result_var_name() }
                # Collect RHS→LHS dependency flows; emit after defines is finalized
                pending_dep_flows: list[tuple[str, str, VarNode]] = []
                for uname, expr in t.update.items():
                    var_node = self.vnode_of(uname, s)
                    fv = _free_vars(expr)
                    # $__result__ or $__foreach_results__ both flow from the action output
                    if RESULT_VAR_NAME in fv or "$__foreach_results__" in fv:
                        defines.add(uname)
                        fact(FlowPath(output_id, Accessors.Variable.id(var_node)))
                    for dep_name in fv:
                        if dep_name == RESULT_VAR_NAME:
                            continue
                        if dep_name in self.plan.states.get(t.src, {}):
                            pending_dep_flows.append((dep_name, uname, var_node))
                # Emit dependency flows, skipping those already covered by frame
                for dep_name, uname, var_node in pending_dep_flows:
                    # Frame loop below adds Flow(v@src → v@dst) for v not in defines;
                    # skip the self-edge case to avoid duplicates
                    if dep_name == uname and uname not in defines:
                        continue
                    dep_node = self.vnode_of(dep_name, t.src)
                    fact(Flow(Accessors.Variable.id(dep_node), Accessors.CNode.id(call_node), Accessors.Variable.id(var_node)))
                for prev_var in self.plan.states[t.src].keys():
                    if prev_var in defines:
                        continue
                    prev_node = self.vnode_of(prev_var, t.src)
                    this_node = self.vnode_of(prev_var, s)
                    fact(Flow(Accessors.Variable.id(prev_node), Accessors.CNode.id(call_node), Accessors.Variable.id(this_node)))
                    # Frame condition: unchanged variables preserve their value
                    prev_var_node = self.ctx._var_map[f"{prev_var}@{t.src}"]
                    this_var_node = self.ctx._var_map[f"{prev_var}@{s}"]
                    frame_eq = prev_var_node.z3_var == this_var_node.z3_var
                    self._base_assertions.append(frame_eq)
                    self._solver.add(frame_eq)
        for t in self.plan.transitions:
            # update Use facts
            call_node = self.cnode_of(t)
            if t.foreach_spec is not None:
                # Foreach: the list variable and any free vars in args_template are used
                fs = t.foreach_spec
                for name in _free_vars(fs.list_expr):
                    if name in self.plan.states.get(t.src, {}):
                        var_node = self.vnode_of(name, t.src)
                        fact(Use(Accessors.Variable.id(var_node), Accessors.CNode.id(call_node)))
                for arg in fs.args_template:
                    if isinstance(arg, z3.ExprRef):
                        for name in _free_vars(arg):
                            if name != fs.elem_var and name in self.plan.states.get(t.src, {}):
                                try:
                                    var_node = self.vnode_of(name, t.src)
                                    fact(Use(Accessors.Variable.id(var_node), Accessors.CNode.id(call_node)))
                                except KeyError:
                                    pass  # Variable not in provenance graph (e.g., internal)
            else:
                for arg in t.args:
                    if isinstance(arg, Var):
                        var_node = self.vnode_of(arg.name, t.src)
                        fact(Use(Accessors.Variable.id(var_node), Accessors.CNode.id(call_node)))
                    else:
                        for name in _free_vars(arg):
                            var_node = self.vnode_of(name, t.src)
                            fact(Use(Accessors.Variable.id(var_node), Accessors.CNode.id(call_node)))

        action_axioms(self._fp, {Accessors.CNode.id(c) : Accessors.CNode.action(c) for c in self.ctx._cnodes.values()})
        execution_axioms(self._fp)
        flow_axioms(self._fp)

    def get_state_node(self, label: str) -> StateNode:
        if label not in self.ctx._state_map:
            raise KeyError(f"State {label!r} not found in provenance graph; not defined in plan?")
        return self.ctx._state_map[label]
    
    def snode_of(self, label: str) -> z3.DatatypeRef:
        if label not in self.ctx._state_map:
            raise KeyError(f"State {label!r} not found in provenance graph; not defined in plan?")
        return self.ctx._snodes[self.ctx._state_map[label]._id]
    
    def cnode_of(self, transition: Transition) -> z3.DatatypeRef:
        name = f"{transition.src}--{transition.action}--> {transition.dst} ({id(transition)})"
        if name not in self.ctx._call_map:
            raise KeyError(f"Transition {name!r} not defined")
        return self.ctx._cnodes[self.ctx._call_map[name]._id]
    
    def vnode_of(self, name: str, at_state: str) -> z3.DatatypeRef:
        var_name = f"{name}@{at_state}"
        if var_name not in self.ctx._var_map:
            raise KeyError(f"Variable {var_name!r} not found in provenance graph; not defined in plan?")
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
        var_name = f"{name}@{at_state}"
        if var_name not in self.ctx._var_map:
            raise KeyError(f"Variable {var_name!r} not defined at state {at_state!r}")
        return self.ctx._var_map[var_name]
    
    def get_call_node(self, transition: Transition) -> 'CallNode':
        """Look up the CallNode object for transition *transition*."""
        name = f"{transition.src}--{transition.action}--> {transition.dst} ({id(transition)})"
        if name not in self.ctx._call_map:
            raise KeyError(f"Transition {name!r} not defined")
        return self.ctx._call_map[name]
    
    def has_var(self, name: str, at_state: str) -> bool:
        var_name = f"{name}@{at_state}"
        return var_name in self.ctx._var_map
    
    def has_call(self, transition: Transition) -> bool:
        name = f"{transition.src}--{transition.action}--> {transition.dst} ({id(transition)})"
        return name in self.ctx._call_map

    def _classify_edges(self) -> None:
        """DFS from initial states to classify transitions as ForwardEdge or BackEdge.

        A back-edge is any edge whose destination is currently on the DFS stack
        (i.e., an ancestor in the DFS tree — it closes a cycle).  All other
        edges are forward edges.  Facts are asserted into self._fp.

        Uses an iterative stack to avoid Python recursion limits on deep plans.
        """
        visited: set[int] = set()
        on_stack: set[int] = set()
        # Stack entries: (state_id, transition_iterator, is_entering)
        # is_entering=True on first visit; we process transitions via the iterator.
        stack: list[tuple[int, int]] = []  # (state_id, transition_index)

        def _enter(state_id: int) -> None:
            visited.add(state_id)
            on_stack.add(state_id)
            stack.append((state_id, 0))

        for init_label in self.plan.initial_states:
            init_node = self.ctx._state_map[init_label]
            if init_node._id not in visited:
                _enter(init_node._id)

            while stack:
                state_id, t_idx = stack[-1]
                state_node = self.ctx._state_by_id[state_id]
                transitions = state_node.transitions
                if t_idx < len(transitions):
                    # Advance to the next transition
                    stack[-1] = (state_id, t_idx + 1)
                    t = transitions[t_idx]
                    dst_label = t.dst
                    dst_node = self.ctx._state_map[dst_label]
                    dst_id = dst_node._id
                    call_node = self.get_call_node(t)
                    src_z3 = z3.IntVal(state_id)
                    dst_z3 = z3.IntVal(dst_id)
                    act_z3 = z3.IntVal(call_node._id)
                    if dst_id in on_stack:
                        self._fp.fact(BackEdge(src_z3, act_z3, dst_z3))
                    else:
                        self._fp.fact(ForwardEdge(src_z3, act_z3, dst_z3))
                    if dst_id not in visited:
                        _enter(dst_id)
                else:
                    # All transitions processed — backtrack
                    on_stack.discard(state_id)
                    stack.pop()

    def reset_solver(self) -> None:
        """Reset the Z3 solver to only base assertions (axioms + frame conditions).

        Call between spec checks to prevent solver state accumulation.
        """
        self._solver.reset()
        self.scope.clear()
        for a in self._base_assertions:
            self._solver.add(a)

    def finish(self) -> None:
        """Clean up Z3 resources associated with this provenance graph."""
        self._solver.reset()
        self.scope.clear()
        del self._fp
        del self._solver
        del self.ctx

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
    
    def _fp_query(self, query: z3.ExprRef) -> z3.CheckSatResult:
        """Run a fixedpoint query, converting Z3 cancellation to unknown."""
        try:
            return self._fp.query(query)
        except z3.Z3Exception as e:
            if b"canceled" in bytes(str(e), "utf-8") or "canceled" in str(e):
                logger.warning(f"[Verify] Fixedpoint query canceled (timeout): {query}")
                return z3.unknown
            raise

    def _flows(self, from_var: z3.DatatypeRef, to_var: z3.DatatypeRef) -> tuple[bool, z3.ExprRef | None]:
        from_id = Accessors.Variable.id(from_var)
        to_id = Accessors.Variable.id(to_var)
        from_name = Accessors.Variable.name(from_var)
        to_name = Accessors.Variable.name(to_var)
        logger.info(f"[Verify] Check {from_name} ~> {to_name}")
        query = FlowPath(from_id, to_id)
        result = self._fp_query(query)
        if result == z3.sat:
            return True, self._fp.get_answer()
        elif result == z3.unsat:
            return False, None
        else:
            raise SolverTimeoutError(
                f"The solver timed out checking data flow from {from_name} to {to_name}. "
                f"The plan has too many variables or states for the solver to trace data "
                f"provenance within the time limit."
            )

    def _happened(self, state_id: int, action: int, depth: int = 0) -> tuple[bool, z3.ExprRef | None]:
        """Query whether *action* has happened before reaching state *state_id*.

        Args:
            state_id: Integer id of the target state.
            action: Action name to check.
            depth: 0 = acyclic witness only, 1 = allow cyclic witness.

        Returns:
            (True, proof) if derivable, (False, None) otherwise.
        """
        s, a = self.state_node_by_id(state_id), self.call_node_by_id(action)
        logger.info(f"[Verify] Check Happened(state={s.label}, action={a.transition.action!r}, d={depth})")
        query = Happened(z3.IntVal(state_id), z3.IntVal(action), z3.IntVal(depth))
        result = self._fp_query(query)
        if result == z3.sat:
            return True, self._fp.get_answer()
        elif result == z3.unsat:
            return False, None
        else:
            raise SolverTimeoutError(
                f"The solver timed out checking whether '{a.transition.action}' "
                f"happened before state '{s.label}'. The plan has too many states "
                f"or transitions for the solver to verify execution order within "
                f"the time limit."
            )

    def _defines(self, var_id: int, call_id: int) -> bool:
        query = Define(z3.IntVal(var_id), z3.IntVal(call_id))
        result = self._fp_query(query)
        if result == z3.sat:
            return True
        return False

    def _uses(self, var_id: int, call_id: int) -> bool:
        query = Use(z3.IntVal(var_id), z3.IntVal(call_id))
        result = self._fp_query(query)
        if result == z3.sat:
            return True
        return False

    def __enter__(self) -> 'ProvGraph':
        self._solver.push()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> bool | None:
        self._solver.pop()
        self.scope.pop()
        # Return None (falsy) to propagate exceptions, False on exception
        if exc_type is None:
            return None
        return False
    
def provenance_graph_of(plan: Plan) -> ProvGraph:
    return ProvGraph(plan)

#=====================
# Query APIs
#=====================
def value_flows(from_var: z3.DatatypeRef, to_var: z3.DatatypeRef, pgraph: ProvGraph) -> bool:
    r, proof = pgraph._flows(from_var, to_var)
    if not r:
        return False
    if z3.is_true(proof):
        return True
    from_id = Accessors.Variable.id(from_var)
    to_id = Accessors.Variable.id(to_var)
    query = FlowPath(from_id, to_id)
    return _check_feasibility(proof, pgraph, {"Flow"}, query)

def happened(state_id: int, action: int, pgraph: ProvGraph, depth: int = 0) -> bool:
    """Check if action *action* already happened at state with id *state_id*."""
    sat, proof = pgraph._happened(state_id, action, depth=depth)
    if not sat:
        logger.info(f"[Verify] No simple path found for Happened(state={state_id}, action={action!r})")
        return False
    if proof is not None and not z3.is_true(proof):
        query = Happened(z3.IntVal(state_id), z3.IntVal(action), z3.IntVal(depth))
        feasible = _check_feasibility(proof, pgraph, {"ForwardEdge", "BackEdge"}, query)
        if not feasible:
            logger.info(f"[Verify] All witness paths for Happened(state={state_id}, action={action!r}) are infeasible")
            return False
    # logger.info(f"[Verify] Happened(state={state_id}, action={action!r}) is true with a feasible witness")
    return True


#================================================================
# Internal utilities for proof refinement and path reconstruction
#================================================================

def reach_without_path(fp: z3.Fixedpoint, path: set[tuple[int, int, int]]) -> z3.Fixedpoint:
    """Create a new fixedpoint solver from *fp*'s rules, excluding ground atoms in *path*.

    Each entry in *path* is an ``(src, action, dst)`` tuple identifying a
    ground ``ForwardEdge`` or ``BackEdge`` fact to omit.  All other rules
    (quantified derivation rules **and** unrelated ground facts) are copied
    verbatim.
    """
    new_fp = z3.Fixedpoint(ctx=fp.ctx)
    new_fp.set("timeout", 5000)

    # Re-register relations, declare variables, and add derivation rules.
    execution_axioms(new_fp)
    flow_axioms(new_fp)
    # IsAction is registered by action_axioms but its facts come from get_rules();
    # register the relation so add_rule can accept those facts.
    new_fp.register_relation(IsAction)

    _EDGE_RELATIONS = {"ForwardEdge", "BackEdge", "Flow"}

    for rule in fp.get_rules():
        body = rule.body() if z3.is_quantifier(rule) else rule

        # Skip derivation rules (Implies); already re-added by the axiom calls above.
        if z3.is_app(body) and body.decl().name() == "=>":
            continue

        # Ground fact — check whether it is an edge atom to exclude.
        if (
            z3.is_app(body)
            and body.decl().name() in _EDGE_RELATIONS
            and body.num_args() == 3
        ):
            try:
                atom = (body.arg(0).as_long(), body.arg(1).as_long(), body.arg(2).as_long())
            except (z3.Z3Exception, AttributeError):
                atom = None
            if atom in path:
                continue

        new_fp.add_rule(rule)

    return new_fp


def _check_feasibility(
    proof: z3.ExprRef,
    pgraph: ProvGraph,
    relation_names: set[str],
    query: z3.ExprRef,
) -> bool:
    """Check whether a proof path is feasible; block and retry if not.

    Args:
        proof: Z3 PDR proof to check.
        pgraph: Provenance graph context.
        relation_names: Relation names to extract from the proof (e.g. {"Flow"}).
        query: The original fixedpoint query to re-issue on rebuilt solvers.
    """
    fp = pgraph._fp
    while True:
        nodes, transitions = _reconstruct_path(proof, relation_names)
        if not nodes:
            return True
        cond = get_path_condition(transitions, pgraph)
        with pgraph.begin_scope("[Verify] Feasibility check"):
            pgraph._solver.add(cond)
            if pgraph._solver.check() == z3.sat:
                logger.info("[Verify] Path is feasible under current constraints")
                return True
        logger.warning("[Verify] Path is infeasible, blocking and searching for alternatives...")
        path_atoms = {
            (p1, t, p2)
            for p1, t, p2 in zip(nodes[:-1], transitions, nodes[1:])
        }
        fp = reach_without_path(fp, path_atoms)
        result = fp.query(query)
        if result != z3.sat:
            return False
        proof = fp.get_answer()


def _reconstruct_path(proof: z3.ExprRef, relation_names: set[str]) -> tuple[list[int], list[int]]:
    """Reconstruct a linear path from ground facts of the given relations in a Z3 proof.

    Returns:
        (nodes, middles) where nodes[i] --middles[i]--> nodes[i+1].
    """
    edges: set[tuple[int, int, int]] = set()
    _collect_base_facts(proof, relation_names, edges, seen=set())
    return _chain_linear_path(edges)


def _path_condition(head: StateNode, guards: list[z3.BoolRef], labels: list[str]) -> z3.BoolRef:
    """Compute conjunction of the head state's path condition and transition guards."""
    constraints = [head.path_condition] + guards
    logger.info(f"[Verify] Reconstructed path: {'->'.join(labels)}")
    return z3.simplify(z3.And(constraints))


def get_path_condition(transitions: list[int], pgraph: ProvGraph) -> z3.BoolRef:
    if len(transitions) == 0:
        return z3.BoolVal(True)
    trans = list(map(pgraph.call_node_by_id, transitions))
    for i in range(len(trans) - 1):
        if trans[i].dst._id != trans[i + 1].src._id:
            raise ValueError(f"Transitions {trans[i]._id} and {trans[i+1]._id} do not form a valid path")
    labels = [trans[0].src.label] + [t.dst.label for t in trans]
    return _path_condition(trans[0].src, [t.transition.guard for t in trans], labels)


def _collect_base_facts(
    node: z3.ExprRef,
    relation_names: set[str],
    edges: set,
    seen: set[int],
) -> None:
    """Recursively collect ground facts of given relations from asserted proof leaves.

    Args:
        node: Z3 proof tree node.
        relation_names: Set of relation names to match (e.g. {"Flow"}, {"ForwardEdge", "BackEdge"}).
        extract: Callable taking a z3 formula and returning the tuple to add, or None to skip.
        edges: Accumulator set for extracted tuples.
        seen: Already-visited node IDs.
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
        if (
            z3.is_app(formula)
            and not z3.is_quantifier(formula)
            and formula.decl().name() in relation_names
            and formula.num_args() == 3
        ):
            try:
                tup = (formula.arg(0).as_long(), formula.arg(1).as_long(), formula.arg(2).as_long())
                edges.add(tup)
            except (z3.Z3Exception, AttributeError):
                raise
    else:
        for i in range(node.num_args()):
            _collect_base_facts(node.arg(i), relation_names, edges, seen)


def _chain_linear_path(edges: set[tuple]) -> tuple[list, list]:
    """Extract a single path from a set of (src, action, dst) edges.

    The edge set may form a DAG or contain cycles (from Z3 proof trees).
    This function finds one path via DFS, supporting:
      - Acyclic paths
      - Lasso paths (stem + loop): the returned *nodes* list ends with the
        repeated node that closes the loop.

    Returns:
        (nodes, actions) where nodes[i] --actions[i]--> nodes[i+1].
    """
    if not edges:
        return [], []

    # Build adjacency list: node -> [(action, dst), ...]
    adj: dict[int, list[tuple[int, int]]] = {}
    for a, c, b in edges:
        adj.setdefault(a, []).append((c, b))

    all_targets = {b for _, _, b in edges}
    all_sources = {a for a, _, _ in edges}
    starts = [a for a in all_sources if a not in all_targets]

    # Pure cycle: every source is also a target, pick any node
    if not starts:
        start = next(iter(all_sources))
    else:
        start = starts[0]

    # DFS to find a single maximal path (longest before dead-end or cycle)
    best_path: list[int] = []
    best_actions: list[int] = []

    def dfs(node: int, path: list[int], actions: list[int], visited: set[int]) -> None:
        nonlocal best_path, best_actions
        if len(path) > len(best_path):
            best_path = list(path)
            best_actions = list(actions)
        if node not in adj:
            return
        for act, dst in adj[node]:
            if dst in visited:
                # Cycle: record the lasso and stop
                candidate_path = path + [dst]
                candidate_actions = actions + [act]
                if len(candidate_path) > len(best_path):
                    best_path = list(candidate_path)
                    best_actions = list(candidate_actions)
                continue
            visited.add(dst)
            path.append(dst)
            actions.append(act)
            dfs(dst, path, actions, visited)
            path.pop()
            actions.pop()
            visited.discard(dst)

    dfs(start, [start], [], {start})

    assert len(best_path) == len(best_actions) + 1, \
        "Number of actions should be one less than number of nodes in path."
    return best_path, best_actions
