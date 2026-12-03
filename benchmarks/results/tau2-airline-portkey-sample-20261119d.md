# Ten live τ² airline tasks with the updated harness

GPT-5.4 mini through Portkey reached **7/10 utility**, up from **5/10** on the same ten tasks. All ten recorded traces again passed the formal conformance audit, including the partial trace for task 10. Tasks 20 and 30 gained utility. All five previous passes held. This was one fresh trial per task on a sample previously used to diagnose the harness. It measures the observed change on those tasks. Repeated trials on held-out tasks would be needed to estimate a general improvement. [New results](tau2-airline-portkey-sample-20261119d.json) · [Baseline results](tau2-airline-portkey-sample-20261119c.json)

| Metric | Previous harness | Updated harness |
| --- | ---: | ---: |
| Utility (exact final database and formal conformance) | 5/10 | 7/10 |
| Formal conformance | 10/10 | 10/10 |
| Exact final database on tasks requiring a write | 2/6 | 4/6 |
| Exact final database on tasks expecting no change | 3/4 | 3/4 |
| Native rewards (1 / 0 / unavailable) | 5 / 5 / 0 | 7 / 2 / 1 |
| Runtime errors | 0 | 1 |
| Mean time per task | 33.1 s | 38.9 s |
| Estimated cost for all ten, accounting for cached input | $0.315 | $0.366 |

Both runs used the same frozen native code, inputs, task order, model for agent and user simulator, and limits. The orchestrator seed was 42. Neither run specified a model temperature. The model responses in the new run identified the March 17 GPT-5.4 mini snapshot. Costs use the benchmark’s token rates. [Run configuration](../runs/tau2-airline-gpt54mini-portkey-sample-20261119d/configuration.json)

## What changed in the conversations

- **20, fail → pass.** The agent asked about bags and showed the departure times. The customer disclosed the 11 am cutoff, compared two later options and chose the $255 itinerary. The booking included three bags, $250 on the certificate and $5 on the card. [Trace](../runs/tau2-airline-gpt54mini-portkey-sample-20261119d/tasks/20/journal.jsonl)
- **30, fail → pass.** Previously the customer accepted the only nonstop offered. This time the agent presented both eligible nonstops. The customer chose HAT266, and the agent preserved the return flight and bag. [Trace](../runs/tau2-airline-gpt54mini-portkey-sample-20261119d/tasks/30/journal.jsonl)
- **10, fail → fail.** The agent quoted a $670 per-passenger difference as the total for three. The customer agreed to that quote. Two writes charged $1,758 and $252. The agent saw both receipts and reported $252 as the final charge. The next request would have exceeded the harness’s estimated remaining allowance, ending the task after 188,297 reported tokens. [Trace](../runs/tau2-airline-gpt54mini-portkey-sample-20261119d/tasks/10/journal.jsonl)
- **15, fail → fail.** The agent found the cheapest economy itinerary at $207. Its chosen procedure preserved business class. The agent accurately described that result once, then told the customer the booking was in economy. [Trace](../runs/tau2-airline-gpt54mini-portkey-sample-20261119d/tasks/15/journal.jsonl)
- **35, fail → fail.** The agent correctly identified the $290 second-cheapest fare. It then asked twice for a date of birth visible in the customer profile and never booked. [Trace](../runs/tau2-airline-gpt54mini-portkey-sample-20261119d/tasks/35/journal.jsonl)

The agent issued **zero `rank` queries** across the ten tasks. The clearest task-agnostic improvement to test next is to compare the customer's confirmed fields and total with the proposed write before execution, then reconcile all write receipts before reporting completion. Tasks 10 and 15 expose both gaps. Task 35 suggests a separate check for previously observed values before asking the customer again.
