import argparse
import json
from pathlib import Path
import dspy
import anchor
from anchor.api import AgentLoop, configure_lm, Planner
from anchor.utils.compile import ToolRegistry

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    import os
    parser.add_argument('--domain', required=True)
    parser.add_argument('--model', required=False, default='openai/gpt-5-mini-2025-08-07', type=str)
    parser.add_argument('--temperature', required=False, default=1.0, type=float)
    parser.add_argument('--base_url', required=False, default='https://api.openai.com/v1/', type=str)
    parser.add_argument('--api_key', required=False, default=os.environ.get('OPENAI_KEY', 'API_KEY_UNKNOWN'), type=str)
    parser.add_argument('--plan_save_path', required=False, default=Path(__file__).parent / "plans" / "airline" / "plans.json", type=str)
    parser.add_argument('--run_last', action='store_true', required=False, default=False)
    parser.add_argument('--verify_only', action='store_true', required=False, default=False)
    args = parser.parse_args()

    if args.domain == 'airline':
        configure_lm(args.model, temperature=args.temperature, api_base=args.base_url, api_key=args.api_key)
        from loguru import logger
        from tools import setup_airline_tools
        from anchor.plan import Plan
        tool_registry = ToolRegistry()
        tool_defs = setup_airline_tools(tool_registry)
        logger.info("Registered tools")
        plan = None
        if args.run_last:
          logger.info("Running plan generated from last run")
          with open(args.plan_save_path) as f:
            cache = json.load(f)
            plan_json = cache.get("__last_success__", None)
            if plan_json is not None:
                logger.info("Found last successful plan in cache, loading it")
                plan = Plan.from_json(plan_json, tool_registry)
            else:
                logger.warning("No last successful plan found in cache, generating from scratch...")
        
        if not args.verify_only:
            agent_loop = AgentLoop(plan=plan, tool_registry=tool_registry)
            agent_loop.save_plan_json_to(args.plan_save_path)
            agent_loop.run("I am Raj Sanchez. My user id is raj_sanchez_7340. I want to cancel my trip from Philadelphia to LaGuardia.", max_steps=100)
        # agent_loop.run("The current time is 2024-05-15 15:00:00 EST. Cancel my upcoming flights for reservation IDs XEHM4B and 59XX6W. My user ID is daiki_muller_1116. If either reservation is basic economy, upgrade it to regular economy before canceling. After that, tell me my upcoming reservations not just reservation IDs.")
        # dspy.inspect_history()

    if args.verify_only:
        from anchor.verify import Verifier, And, Not, ForAll, Exists, call, value_flows, input_of, output_of, formula, happens_before
        verifier = Verifier(plan)
        get_details = call("c1", "get_reservation_details")
        cancellations = call("c2", "cancel_reservation")
        other_cancel = call("c3", "cancel_reservation")
        verifier.add(
            ForAll(cancellations,
                   body=(Exists(get_details,
                          body=And(
                              happens_before(get_details, cancellations),
                              formula(lambda x, y: x == y, input_of(get_details, "reservation_id"), input_of(cancellations, "reservation_id"),
                                      name="reservation_id_match(c1, c2)"))
                          )
                ))
        )
        verifier.add(
            ForAll(cancellations, body=Exists(get_details, body=happens_before(cancellations, get_details)))
        )
        all_ok, results = verifier.check_all()

        import anchor.verify.correctness as C
        verifier.check(
            C.call_pattern(["get_reservation_details", "cancel_reservation"], check_exists=True)
        )
        verifier.check(C.output_consumed("get_reservation_details", "cancel_reservation"))

        # get_details = []
        # cancellations = []
        # arguments = []
        # for t in plan.transitions:
        #   if t.action == "get_reservation_details":
        #      get_details.append(pgraph.cnode_of(t))
        #      assert Accessors.CNode.action(get_details[-1]) == "get_reservation_details"
        #   if t.action == "cancel_reservation":
        #     cancellations.append(pgraph.cnode_of(t))
        #     assert Accessors.CNode.action(cancellations[-1]) == "cancel_reservation"

        # for cancel in cancellations:
        #     res_ids = Accessors.CNode.variables(cancel)
        #     _id = res_ids[0]
        #     print(_id)
        #     v = z3.Const(f"other_id", z3.IntSort())
        #     c = z3.Const(f"call", z3.IntSort())
        #     action = z3.StringVal("get_reservation_details")
        #     result = pgraph._fp.query(
        #         z3.Exists([v, c], Path(v, Accessors.Variable.id(_id)) & IsAction(c, action) & Use(v, c))
        #     )
        #     for get_detail in get_details:
        #         res_ids = Accessors.CNode.variables(cancel)
        #         res_ids_get_details = Accessors.CNode.variables(get_detail)
        #         length = solve_for_value(z3.Length(res_ids))
        #         with pgraph.begin_scope(f"Checking if {res_ids[0]} is derived {res_ids_get_details[0]}"):
        #             print(f"{z3.simplify(res_ids_get_details[0])} --> {z3.simplify(res_ids[0])}")
        #             value_flows(res_ids_get_details[0], res_ids[0], pgraph)
        #             exit(0)
                    


