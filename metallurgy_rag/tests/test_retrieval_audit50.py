"""Checks of the diagnostic's source-fragment metric, without services or models."""
import importlib.util
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / 'scripts/retrieval_audit50.py'
spec = importlib.util.spec_from_file_location('retrieval_audit50', MODULE)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_alternative_statement_carriers_are_not_all_required():
    result = audit.source_metrics(['unlabelled', 'same-sentence-second-statement'],
                                  ['same-sentence-first-statement', 'same-sentence-second-statement'])
    assert not result['hit_at_1']
    assert result['hit_at_8']
    assert result['first_source_rank'] == 2
    assert result['reciprocal_rank_at_256'] == .5


def test_wide_pool_success_is_separate_from_top_eight():
    result = audit.source_metrics([f'unknown-{i}' for i in range(128)] + ['known-source'], ['known-source'])
    assert not result['hit_at_8']
    assert not result['hit_at_128']
    assert result['hit_at_256']
    assert result['first_source_rank'] == 129


def test_missing_or_failed_parser_has_zero_hits_without_inventing_negatives():
    result = audit.source_metrics([], ['known-source'])
    assert result['first_source_rank'] is None
    assert result['reciprocal_rank_at_256'] == 0
    assert not any(result[f'hit_at_{k}'] for k in (1, 8, 128, 256))


def test_reciprocal_rank_does_not_credit_source_outside_the_declared_pool():
    result = audit.source_metrics([f'unknown-{i}' for i in range(256)] + ['known-source'], ['known-source'])
    assert result['first_source_rank'] == 257
    assert result['reciprocal_rank_at_256'] == 0
    assert not result['hit_at_256']
