"""Extended Milestone 4 design tests. No Qwen weights and no All of Us rows."""

from care_trace.evidence.graphs import baseline_names, draw_graph, oracle_names
from care_trace.evidence.hard_evidence import ALIASES, alias_for
from care_trace.evidence.retrieve import TfidfRetriever
from care_trace.evidence.roles import _RULES
from care_trace.evidence.structures import draw_structure
from care_trace.evidence.corpus import synthetic_passage


FORBIDDEN = [phrase for phrase, *_rest in _RULES] + [
    "confounder",
    "mediator",
    "collider",
    "instrument",
    "outcome_predictor",
]


def test_smoke_graph_sets_are_unchanged():
    draw = draw_graph("heldout", n=50, seed=0)
    oracle = set(oracle_names(draw))
    full = set(baseline_names(draw))
    assert any(name.endswith("_predictor") for name in full - oracle)
    assert any(name.endswith("_site") for name in full - oracle)
    assert all(not name.endswith("_proxy") for name in full)
    assert any(name.endswith("_proxy") for name in draw.columns)


def test_hard_passages_hide_roles_and_split_aliases():
    dev = draw_structure("mixed", "dev", n=30, seed=1)
    held = draw_structure("mixed", "heldout", n=30, seed=1)
    dev_ids = {passage.passage_id for passage in dev.passages}
    held_ids = {passage.passage_id for passage in held.passages}
    assert dev_ids.isdisjoint(held_ids)
    assert alias_for("confounder", "dev") != alias_for("confounder", "heldout")
    blob = " ".join(passage.text.lower() for passage in held.passages)
    for phrase in FORBIDDEN:
        assert phrase not in blob
    assert "Variable ho_" not in " ".join(passage.text for passage in held.passages)


def test_oracle_sets_differ_by_pretreatment_predictors():
    draw = draw_structure("predictors_help", "heldout", n=40, seed=2)
    minimal = set(draw.groups["oracle_minimal"])
    efficient = set(draw.groups["oracle_efficient"])
    assert any(name.endswith("_predictor") for name in efficient - minimal)
    assert any(name.endswith("_confounder") for name in minimal)
    leaked = draw_structure("leakage", "heldout", n=40, seed=2)
    assert any(name.endswith("_proxy") for name in leaked.groups["full"])
    assert not any(name.endswith("_proxy") for name in leaked.groups["oracle_efficient"])


def test_mediator_total_effect_is_not_the_direct_coefficient():
    draw = draw_structure("mediator_bias", "heldout", n=2000, seed=3)
    assert draw.direct_effect is not None
    assert draw.ate > draw.direct_effect + 0.5


def test_identifier_bonus_is_optional():
    alias = ALIASES["confounder"][1]
    passages = [
        synthetic_passage("a", "v", f"The {alias} is a bare label.", "unit"),
        synthetic_passage(
            "b",
            "v",
            "Staff record a measure before a rehabilitation decision and patients come back to hospital.",
            "unit",
        ),
    ]
    retriever = TfidfRetriever(passages)
    query = (
        "Question: rehabilitation decision and come back to hospital. "
        f"Candidate variable: {alias}."
    )
    boosted = retriever.query(query, 1, bonus=True)[0].passage_id
    plain = retriever.query(query, 1, bonus=False)[0].passage_id
    assert boosted == "a"
    assert plain == "b"
