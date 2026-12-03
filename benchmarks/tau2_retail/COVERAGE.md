# Retail: policy coverage of the formal specifications

`policy.md` is the τ² retail policy (copied unchanged from the τ² data, MIT
licence). `policies.py` holds the formal specifications, `catalog.py` the tool
contracts, `plans.py` the procedures and their contracts. The source of the
specifications is the prototype's `retail_specs.py` (36 entries) and
`retail_tools.py`; this table records how they were checked against the policy
on 2026-11-18.

- **Removed** entries repeated another entry or are implied by the rest.
- **Replaced** entries named a policy rule but did not state it.
- **Added** rules are stated by the policy over tool calls, and no entry covered
  them.
- **Not formal** rules need the conversation and stay instructions to the agent.

23 entries remain. Every entry is `tau2.retail.<name>`.

## Authentication and ownership

| Policy | Covered by | Note |
| --- | --- | --- |
| Authenticate by email, or by name and zip code, at the start, even if the user gives a user id | `authenticate_first` | Replaces the six `auth_before_*` entries, which covered six order changes. **Added**: the default-address change and every lookup of user, order or product data. |
| — | `user_access_is_authenticated_user` | **Added.** A profile is read, and an address changed, only for the id that authentication returned. The prototype had no link between the two. |
| One user per conversation; deny requests about another user | `single_user_per_conversation` | **Added.** |
| Act only on the user's own orders | `order_write_owned_by_authenticated_user` | **Replaces** `order_belongs_to_user`, which required a profile lookup before every order lookup. Two of the prototype's own sub-plans did not satisfy it (its verifier skipped the entry for them), and 15 gold order lookups do not either. The order's own `user_id` is the evidence here, checked at every change. Also replaces the four `user_check_before_*` entries, which only required some profile lookup. |
| Do not disclose another user's information | Not formal | What the agent says is not a tool call. |

## Orders

| Policy | Covered by | Note |
| --- | --- | --- |
| Cancel or modify only a pending order; check the status first | `cancel_requires_pending`, `modify_address_requires_pending`, `modify_items_requires_pending`, `modify_payment_requires_pending` | Removed the six `order_check_before_*` entries: implied. The lookup must be fresh: any attempt to change the order makes it stale. |
| Return or exchange only a delivered order | `return_requires_delivered`, `exchange_requires_delivered` | |
| Exchange or modify items at most once per order | `exchange_or_modify_items_once_per_order` | **Added.** The tool also enforces it through the status. |
| Cancellation reason is one of two | Contract of `cancel_pending_order` | Removed `cancel_valid_reason`: the same condition as the tool's precondition. |
| The user confirms the details | Not formal | |

## Payment

| Policy | Covered by | Note |
| --- | --- | --- |
| New payment method differs from the original | `modify_payment_differs_from_original` | **Added.** |
| It is the user's; a gift card covers the total | `modify_payment_in_profile_and_covered` | **Replaces** `modify_payment_from_user`, which any lookup of the order satisfied. |
| Item changes: the user provides a payment method | `modify_items_payment_from_order_or_profile`, `exchange_payment_from_order_or_profile` | **Replace** `modify_items_payment_from_user` and `exchange_payment_from_user` (same flaw). |
| A gift card covers the price difference | The tool | Needs a sum over pairs of prices, which the specification language does not have. |
| Refund to the original payment method or an existing gift card | `return_refund_to_original_or_gift_card` | **Replaces** `return_payment_from_user` (same flaw). |

## Items

| Policy | Covered by | Note |
| --- | --- | --- |
| The items are items of the order | `modify_items_from_order`, `exchange_items_from_order`, `return_items_from_order` | **Replace** the three `item_ids_from_order_*` entries, which were copies of the order-lookup entries. |
| A new item is an available item of the same product, of a different option | `modify_items_same_product_available`, `exchange_same_product_available` | **Replace** the two `*_requires_product_check` entries, which required some product lookup. The tool pairs old and new items by position; the entries require each new item to be an available variant of the product of one of the replaced items, and not one of them. |

## Transfer

| Policy | Covered by | Note |
| --- | --- | --- |
| Transfer if and only if the request is out of scope | Not formal | |
| — | `transfer_requires_order_context`, `transfer_after_order_requires_user_check` | No sentence of the policy states these. Kept as the prototype's due-diligence rules. |

## Not brought over

- `order_id_format` (order ids start with `#`): no policy sentence, and the
  specification language has no string-prefix test. A wrong id fails the lookup.
- The two liveness entries, which the prototype itself excluded.

## Tool contracts

As in `retail_tools.py`, plus three postconditions the native tools guarantee:
the identity lookups return a non-empty user id, and `get_product_details`
returns the product asked for.

## Procedures

`plans.py` has one procedure for each sub-plan of the prototype, and
`modify_user_address`, which the prototype lacked. Each authenticates inside, as
the prototype's do, performs one write and returns its result. A choice the
prototype left to a model (items, payment method) is a parameter here, and the
procedure checks it. The prototype's sub-plans state only preconditions; they
are kept, except the `#` prefix of an order id.

| Procedure | Certified for every input | Verified for a concrete use |
| --- | --- | --- |
| `cancel_order`, `modify_order_address`, `modify_order_payment`, `modify_user_address` | Yes (1.6–3.3 s) | Yes |
| `modify_order_items`, `exchange_order`, `return_order` | Yes (3.9–4.5 s) | Yes |

A certified procedure is proved once, and a proposal that names it is admitted
without a verifier run. The three item procedures take lists of unknown length
when certified. They did not certify until the verifier named the terms such a
proof needs (VERIFICATION_PLAN.md, D22); the procedures and the rules are
unchanged. `modify_order_items` and `exchange_order` change items of one product
per call.

A certificate asserts only the rules its procedure can affect
(VERIFICATION_PLAN.md, D23). For `cancel_order` that is 4 of the 23: the other 19
constrain tools the procedure never calls.

## Evidence

- Every native tool has a contract, and every native result of the gold replays
  fits the catalog's types (`tests/test_tau2_retail_policies.py`).
- Gold solutions of the 114 τ² tasks, replayed on the native tools: 66 lists
  include authentication. Of their 463 calls, 6 break a rule: one that the
  native tool also refuses, five whose order has no fresh lookup in the list.
- Each entry has a trace that violates it, and nine weakened procedures are each
  rejected on the rule whose test was removed
  (`tests/test_tau2_retail_procedures.py`).

## Known limit

None recorded. A plan whose write is followed by a return shared with other paths
was not proved against the two same-product entries; since D22 it is
(`tests/test_tau2_retail_procedures.py`).
