from slo_kv_router.config import WorkerConfig
from slo_kv_router.policies.base import RouteContext
from slo_kv_router.policies.prefix_affinity import PrefixAffinityPolicy
from slo_kv_router.prefix import AffinityTable, PrefixFingerprinter, rendezvous_order
from slo_kv_router.worker_registry import WorkerRegistry


def fake_encode(messages):
    text = "|".join(str(message.get("content", "")) for message in messages)
    return [ord(char) for char in text]


def test_fingerprint_uses_stable_token_ids_and_ignores_user_suffix():
    fingerprinter = PrefixFingerprinter(4, 32, fake_encode)
    first, count = fingerprinter.fingerprint([
        {"role": "system", "content": "stable context"},
        {"role": "user", "content": "suffix one"},
    ])
    second, _ = fingerprinter.fingerprint([
        {"role": "system", "content": "stable context"},
        {"role": "user", "content": "different suffix"},
    ])
    assert fingerprinter.mode == "chat_template_token_ids"
    assert count >= 4
    assert first == second


def test_short_prefix_is_not_affinity_candidate():
    fingerprinter = PrefixFingerprinter(100, 32, fake_encode)
    digest, count = fingerprinter.fingerprint([{"role": "system", "content": "short"}])
    assert digest is None
    assert count == 5


def test_rendezvous_hashing_is_deterministic_and_order_independent():
    assert rendezvous_order("abc", ["a", "b", "c"]) == rendezvous_order("abc", ["c", "a", "b"])


def test_affinity_ttl_decay_and_expiry():
    table = AffinityTable(ttl_s=10)
    table.record("p", "a", now=0)
    fresh = table.score("p", "a", now=1)
    stale = table.score("p", "a", now=9)
    assert fresh > stale > 0
    assert table.score("p", "a", now=10) == 0


def test_prefix_policy_keeps_group_on_preferred_worker():
    workers = WorkerRegistry((WorkerConfig("a", "http://a"), WorkerConfig("b", "http://b"))).all()
    table = AffinityTable(30)
    policy = PrefixAffinityPolicy(table)
    context = RouteContext("r", "prefix-group", 2048, 32)
    first = policy.choose(workers, context).worker.worker_id
    table.record(context.prefix_hash, first, now=1)
    second = policy.choose(workers, context).worker.worker_id
    assert first == second
