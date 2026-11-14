"""Cache operation counts and synchronization, independent of solver timing."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Event, Lock
from unittest.mock import patch

import pytest
from test_verified_admission import PLAN, TASK, StubRunner, service

from soteria.language.values import freeze
from soteria.verification.dafny.plans import generate_plan
from soteria.verification.reports import ProofStatus


def test_successful_cache_hit_skips_generation_and_source_map_changes_miss():
    verifier = service()
    with patch("soteria.verification.service.generate_plan", wraps=generate_plan) as generate:
        first = verifier.verify(PLAN, TASK.id, {}, {})
        assert verifier.verify(PLAN, TASK.id, {}, {}) is first
        changed = replace(
            PLAN,
            source_map=freeze(
                {"start": {"file": "p.py", "line": 4, "column": 1, "end_line": 4, "end_column": 9}}
            ),
        )
        assert verifier.verify(changed, TASK.id, {}, {}) is not first
        assert generate.call_count == 2
    assert verifier.runner.calls == 2


def test_generation_is_reused_after_unknown_but_verification_is_retried():
    verifier = service()
    verifier.runner.status = ProofStatus.UNKNOWN
    with patch("soteria.verification.service.generate_plan", wraps=generate_plan) as generate:
        assert not verifier.verify(PLAN, TASK.id, {}, {}).report.proved
        verifier.runner.status = ProofStatus.PROVED
        assert verifier.verify(PLAN, TASK.id, {}, {}).report.proved
        assert generate.call_count == 1
    assert verifier.runner.calls == 2


def test_generation_settings_and_runner_settings_are_in_the_key():
    verifier = service()
    verifier.runner.cache_key = lambda: {"timeout": verifier.runner.timeout}
    verifier.runner.timeout = 1
    first = verifier.verify(PLAN, TASK.id, {}, {})
    verifier.expansion_limit += 1
    second = verifier.verify(PLAN, TASK.id, {}, {})
    verifier.runner.timeout = 2
    third = verifier.verify(PLAN, TASK.id, {}, {})
    verifier.compilation.state_limit += 1
    fourth = verifier.verify(PLAN, TASK.id, {}, {})
    assert len({id(x) for x in (first, second, third, fourth)}) == 4
    assert verifier.runner.calls == 4


def test_identical_concurrent_requests_share_generation_runner_and_receipt():
    verifier = service()
    started, release = Event(), Event()
    runner = verifier.runner.verify

    def verify(program):
        started.set()
        assert release.wait(5)
        return runner(program)

    verifier.runner.verify = verify
    with patch("soteria.verification.service.generate_plan", wraps=generate_plan) as generate:
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(verifier.verify, PLAN, TASK.id, {}, {}) for _ in range(4)]
            assert started.wait(5)
            release.set()
            artifacts = [job.result(5) for job in jobs]
        assert generate.call_count == 1
    assert all(artifact is artifacts[0] for artifact in artifacts)
    assert verifier.runner.calls == 1
    verifier.validate(artifacts[0], TASK.id, {}, {})


def test_distinct_requests_can_run_concurrently():
    verifier = service(max_workers=2)
    barrier = Barrier(2)
    runner = verifier.runner.verify

    def verify(program):
        barrier.wait(5)  # A global verifier lock causes an explicit failure.
        return runner(program)

    verifier.runner.verify = verify
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(verifier.verify, replace(PLAN, id=f"app.p{i}"), TASK.id, {}, {})
            for i in range(2)
        ]
        assert all(job.result(10).report.proved for job in jobs)


def test_worker_bound_and_exception_cleanup_allow_retry():
    verifier = service(max_workers=1)
    started, release = Event(), Event()
    lock = Lock()
    count = 0
    runner = verifier.runner.verify

    def verify(program):
        nonlocal count
        with lock:
            count += 1
            current = count
        if current == 1:
            started.set()
            assert release.wait(5)
            raise RuntimeError("worker failed")
        return runner(program)

    verifier.runner.verify = verify
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(verifier.verify, PLAN, TASK.id, {}, {})
        assert started.wait(5)
        second = pool.submit(verifier.verify, replace(PLAN, id="app.other"), TASK.id, {}, {})
        assert count == 1
        release.set()
        with pytest.raises(RuntimeError, match="worker failed"):
            first.result(10)
        assert second.result(10).report.proved
    assert verifier.verify(PLAN, TASK.id, {}, {}).report.proved
    assert not verifier._inflight


def test_cancelled_owner_releases_waiter_and_is_retryable():
    verifier = service()
    started, release, waiting = Event(), Event(), Event()

    def verify(program):
        started.set()
        assert release.wait(5)
        raise KeyboardInterrupt("cancelled")

    verifier.runner.verify = verify
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(verifier.verify, PLAN, TASK.id, {}, {})
        assert started.wait(5)
        future = next(iter(verifier._inflight.values()))
        result = future.result

        def observed_result(*args, **kwargs):
            waiting.set()
            return result(*args, **kwargs)

        future.result = observed_result
        second = pool.submit(verifier.verify, PLAN, TASK.id, {}, {})
        assert waiting.wait(5)
        release.set()
        for job in (first, second):
            with pytest.raises(KeyboardInterrupt, match="cancelled"):
                job.result(10)
    verifier.runner = StubRunner()
    assert verifier.verify(PLAN, TASK.id, {}, {}).report.proved
    assert not verifier._inflight


def test_both_caches_evict_and_disabled_cache_still_retries():
    verifier = service(cache_size=1)
    with patch("soteria.verification.service.generate_plan", wraps=generate_plan) as generate:
        first = verifier.verify(PLAN, TASK.id, {}, {})
        verifier.verify(replace(PLAN, id="app.other"), TASK.id, {}, {})
        assert verifier.verify(PLAN, TASK.id, {}, {}) is not first
        assert generate.call_count == 3
    verifier.validate(first, TASK.id, {}, {})  # Eviction does not revoke receipts.
    uncached = service(cache_size=0)
    with patch("soteria.verification.service.generate_plan", wraps=generate_plan) as generate:
        uncached.verify(PLAN, TASK.id, {}, {})
        uncached.verify(PLAN, TASK.id, {}, {})
        assert generate.call_count == 2
