"""Unit tests for the baseline's feature extraction.

Every assertion here is a hand-checked case. The frame arithmetic (an upstream AUG is in
frame with the CDS when (50 - i) % 3 == 0), the uORF rule (a uAUG counts as a uORF only if
its own frame hits a stop codon inside the UTR) and the Kozak scoring are the three places
where a silent mistake would change every number downstream without failing anything.

    python -m pytest tests -q
"""

import os
import sys
from importlib import import_module

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
features = import_module("05_features")

UTR_LEN = features.UTR_LEN


def f(seq):
    assert len(seq) == UTR_LEN, "test sequences must be %d nt" % UTR_LEN
    return dict(zip(features.FEATURE_NAMES, features.features_one(seq)))


def test_feature_vector_length_matches_names():
    assert len(features.FEATURE_NAMES) == 38
    assert len(features.features_one("A" * UTR_LEN)) == len(features.FEATURE_NAMES)


def test_no_duplicate_feature_names():
    assert len(set(features.FEATURE_NAMES)) == len(features.FEATURE_NAMES)


def test_sequence_without_atg():
    r = f("C" * 49 + "G")
    assert r["n_atg"] == 0
    assert r["n_uorf"] == 0
    assert r["n_uaug_no_stop"] == 0
    # With no ATG both distances take the sentinel value: the full UTR length.
    assert r["first_atg_from_cap"] == UTR_LEN
    assert r["last_atg_to_cds"] == UTR_LEN
    assert r["kozak_uaug_max"] == 0
    assert r["longest_homopolymer"] == 49


def test_composition_sums_to_one():
    r = f("ACGT" * 12 + "AC")
    assert abs(sum(r["frac_%s" % b] for b in "ACGT") - 1.0) < 1e-6
    assert abs(sum(r["frac_%s" % d] for d in features.DINUCS) - 1.0) < 1e-6


def test_gc_fraction():
    r = f("GC" * 25)
    assert abs(r["gc_fraction"] - 1.0) < 1e-6
    assert abs(r["gc_last10"] - 1.0) < 1e-6
    r = f("AT" * 25)
    assert abs(r["gc_fraction"]) < 1e-6


def test_closed_uorf_is_counted_once():
    # ATG CCC TAA ... : the uAUG's own frame hits a stop inside the UTR, 9 nt long.
    r = f("ATG" + "CCC" + "TAA" + "A" * 41)
    assert r["n_atg"] == 1
    assert r["n_uorf"] == 1
    assert r["n_uaug_no_stop"] == 0
    assert r["longest_uorf_nt"] == 9
    assert r["first_atg_from_cap"] == 0


def test_uaug_without_a_stop_is_not_a_uorf():
    # ATG at index 2 is in frame with the CDS and never meets a stop before it.
    seq = "CC" + "ATG" + "CCC" * 15
    r = f(seq)
    assert r["n_atg_in_frame"] == 1
    assert r["n_atg_out_of_frame"] == 0
    assert r["n_uorf"] == 0
    assert r["n_uaug_no_stop"] == 1
    assert r["longest_uorf_nt"] == 0


def test_frame_assignment_follows_distance_to_the_cds():
    # The CDS starts at position 50, so an ATG at i is in frame iff (50 - i) % 3 == 0.
    for i in (2, 5, 47):
        seq = "C" * i + "ATG" + "C" * (UTR_LEN - i - 3)
        r = f(seq)
        in_frame = (UTR_LEN - i) % 3 == 0
        assert r["n_atg_in_frame"] == (1 if in_frame else 0), i
        assert r["n_atg_out_of_frame"] == (0 if in_frame else 1), i


def test_stop_codon_must_lie_inside_the_utr():
    # A stop that would start at 48 does not fit, so this uAUG has no stop before the CDS.
    seq = "C" * 45 + "ATG" + "TA"
    r = f(seq)
    assert r["n_atg"] == 1
    assert r["n_uorf"] == 0
    assert r["n_uaug_no_stop"] == 1


def test_kozak_scoring_of_the_main_start():
    # gccRcc at -6..-1 is the consensus; a purine at -3 counts either way.
    assert f("A" * 44 + "GCCACC")["kozak_main"] == 6
    assert f("A" * 44 + "GCCGCC")["kozak_main"] == 6
    assert f("A" * 44 + "TTTTTT")["kozak_main"] == 0
    # A pyrimidine at -3 costs exactly one point.
    assert f("A" * 44 + "GCCCCC")["kozak_main"] == 5


def test_kozak_of_an_upstream_atg_near_the_cap():
    # An ATG at index 2 has only two context positions available, so the score is capped.
    r = f("CC" + "ATG" + "C" * 45)
    assert r["kozak_uaug_max"] <= 2
    assert r["kozak_uaug_cap_proximal"] == r["kozak_uaug_max"]


def test_structure_folds_a_hairpin_and_not_a_homopolymer():
    hairpin = f("GGGGGGGGGG" + "AAAAAA" + "CCCCCCCCCC" + "A" * 24)
    flat = f("A" * UTR_LEN)
    assert hairpin["mfe_full"] < -5
    assert flat["mfe_full"] == 0.0
    # Folding energy is never positive.
    assert hairpin["mfe_cap25"] <= 0


def test_homopolymer_flags():
    assert f("T" * 6 + "ACGT" * 11)["has_poly_u6"] == 1.0
    assert f("TTTTT" + "ACGTA" * 9)["has_poly_u6"] == 0.0
    assert f("G" * 6 + "ACGT" * 11)["has_poly_g6"] == 1.0


def test_batch_matches_single():
    seqs = ["ATG" + "CCC" * 15 + "AA", "A" * UTR_LEN, "GC" * 25]
    batch = features.compute(seqs, workers=1)
    for i, s in enumerate(seqs):
        single = features.features_one(s)
        for j, (a, b) in enumerate(zip(batch[i], single)):
            assert abs(float(a) - float(b)) < 1e-4, (s, features.FEATURE_NAMES[j])
