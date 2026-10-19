"""Replay all alternatives together when checked facts resolve past eligibility."""

from dataclasses import dataclass, replace

from soteria.guidance.machine import TrackingError
from soteria.language.types import conforms
from soteria.language.values import freeze
from soteria.runtime.decisions import DecisionBinding
from soteria.runtime.historical import HistoricalBinding, HistoricalTarget, configuration_id
from soteria.runtime.provenance import evidence_data


@dataclass(frozen=True, slots=True)
class CheckedBinding:
    claim: HistoricalBinding
    value: object
    reads: tuple[str, ...]


def replay_progress(original, checked):
    from soteria.guidance.tracker import FrontierTracker, TrackingCoverage

    replay = FrontierTracker(original.machine, original._arguments, history=original._prior_history)
    grouped = {}
    if len({binding.claim.id for binding in checked}) != len(checked):
        raise TrackingError("historical_duplicate", "Historical binding IDs must be unique")
    for binding in checked:
        grouped.setdefault(binding.claim.before_progress, []).append(binding)
    used = set()
    for ordinal, event in enumerate(original._progress, 1):
        configs = list(replay.state.configurations)
        config_indices = {configuration_id(config): i for i, config in enumerate(configs)}
        for binding in grouped.get(ordinal, ()):
            claim = binding.claim
            index = config_indices.get(claim.configuration)
            if index is None:
                raise TrackingError(
                    "historical_target", "Historical configuration is absent after replay"
                )
            config = configs[index]
            if claim.variable in config.bindings or claim.variable not in original.machine.schema:
                raise TrackingError(
                    "historical_target", "Historical binding must fill a missing declared variable"
                )
            if not conforms(binding.value, original.machine.schema[claim.variable]):
                raise TrackingError(
                    "historical_type", "Historical evidence has the wrong variable type"
                )
            source = f"historical:{claim.id}"
            while source in original._seen or source in replay._historical_sources:
                source = "@" + source
            replay._historical_sources.add(source)
            replay._observation_resources[source] = binding.reads
            configs[index] = replace(
                config,
                bindings=freeze({**config.bindings, claim.variable: binding.value}),
                observations=freeze({**config.observations, claim.variable: (source,)}),
                provenance=freeze(
                    {**config.provenance, claim.variable: evidence_data(claim.derivation)}
                ),
            )
            used.add(claim.id)
            config_indices[configuration_id(configs[index])] = index
        if grouped.get(ordinal):
            replay.state = replace(replay.state, configurations=original.machine.close(configs))
        if isinstance(event, DecisionBinding):
            replay.record_decision(event)
        else:
            replay.commit(replay.prepare(event.request), event)
        if replay.state.coverage != TrackingCoverage.EXACT:
            raise TrackingError("historical_replay", replay.state.issue)
    if used != {binding.claim.id for binding in checked}:
        raise TrackingError("historical_target", "Historical progress ordinal is not in this plan")
    replay._historical = tuple(checked)
    replay.state = replace(replay.state, revision=original.state.revision + 1)
    return replay


def historical_target(tracker, claim):
    if claim.before_progress > len(tracker._progress):
        raise TrackingError("historical_target", "Historical progress ordinal is not in this plan")
    cutoff = len(tracker._prior_history) + sum(
        not isinstance(event, DecisionBinding)
        for event in tracker._progress[: claim.before_progress - 1]
    )
    return HistoricalTarget(claim.configuration, claim.variable, claim.before_progress, cutoff)
