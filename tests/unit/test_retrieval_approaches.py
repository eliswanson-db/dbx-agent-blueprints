"""Tests for retrieval approach metadata integrity.

Validates that all 9 retrieval approaches (R-01 through R-09) are correctly
registered with consistent naming, valid notebook paths, and non-empty eval focus.
"""
import os
from backend.models.approach import APPROACHES, Approach
from backend.services.approach_registry import list_approaches, get_approach, get_endpoint_name

RETRIEVAL_IDS = [
    "R01_prompt_stuffing",
    "R02_simple_rag",
    "R03_genie_tool",
    "R04_genie_plus_rag",
    "R05_parallel_vs_sequential",
    "R06_uc_functions_rag",
    "R07_custom_sql_writer",
    "R08_planning_vs_retrieval",
    "R09_enriched_genie",
]

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestRetrievalApproachRegistry:
    def test_all_nine_retrieval_approaches_registered(self):
        for rid in RETRIEVAL_IDS:
            assert rid in APPROACHES, f"Missing retrieval approach: {rid}"

    def test_retrieval_count(self):
        retrieval = list_approaches(category="retrieval")
        assert len(retrieval) == 9

    def test_all_retrieval_approaches_have_correct_category(self):
        for rid in RETRIEVAL_IDS:
            assert APPROACHES[rid].category == "retrieval"

    def test_approach_names_follow_convention(self):
        """R-XX: <Name> format."""
        for rid in RETRIEVAL_IDS:
            name = APPROACHES[rid].name
            assert name.startswith("R-0"), f"Name '{name}' doesn't start with 'R-0'"
            assert ": " in name, f"Name '{name}' missing ': ' separator"

    def test_endpoint_names_follow_convention(self):
        """agentbench-rXX-<slug> format."""
        for rid in RETRIEVAL_IDS:
            ep = APPROACHES[rid].endpoint_name
            assert ep.startswith("agentbench-r"), f"Endpoint '{ep}' doesn't follow convention"

    def test_notebook_paths_exist(self):
        for rid in RETRIEVAL_IDS:
            path = os.path.join(REPO_ROOT, APPROACHES[rid].notebook_path)
            assert os.path.isfile(path), f"Notebook missing: {APPROACHES[rid].notebook_path}"

    def test_eval_focus_not_empty(self):
        for rid in RETRIEVAL_IDS:
            assert len(APPROACHES[rid].eval_focus) > 0, f"{rid} has empty eval_focus"

    def test_descriptions_not_empty(self):
        for rid in RETRIEVAL_IDS:
            assert len(APPROACHES[rid].description) > 10, f"{rid} has too-short description"

    def test_teaching_points_not_empty(self):
        for rid in RETRIEVAL_IDS:
            assert len(APPROACHES[rid].teaching_point) > 10, f"{rid} has too-short teaching_point"

    def test_no_duplicate_endpoint_names(self):
        endpoints = [APPROACHES[rid].endpoint_name for rid in RETRIEVAL_IDS]
        assert len(endpoints) == len(set(endpoints)), "Duplicate endpoint names found"

    def test_get_approach_returns_correct_type(self):
        for rid in RETRIEVAL_IDS:
            a = get_approach(rid)
            assert isinstance(a, Approach)

    def test_get_endpoint_name_matches_approach(self):
        for rid in RETRIEVAL_IDS:
            assert get_endpoint_name(rid) == APPROACHES[rid].endpoint_name


class TestRetrievalApproachEvalFocus:
    """Verify each approach's eval_focus matches its teaching purpose."""

    def test_r01_tracks_core_scorers(self):
        focus = APPROACHES["R01_prompt_stuffing"].eval_focus
        assert "Correctness" in focus
        assert "RelevanceToQuery" in focus

    def test_r02_tracks_retrieval_quality(self):
        focus = APPROACHES["R02_simple_rag"].eval_focus
        assert "RetrievalGroundedness" in focus
        assert "RetrievalRelevance" in focus

    def test_r03_tracks_sql_scorer(self):
        assert "sql_correctness" in APPROACHES["R03_genie_tool"].eval_focus

    def test_r06_tracks_tool_efficiency(self):
        assert "ToolCallEfficiency" in APPROACHES["R06_uc_functions_rag"].eval_focus

    def test_r07_tracks_sql_correctness(self):
        assert "sql_correctness" in APPROACHES["R07_custom_sql_writer"].eval_focus

    def test_all_retrieval_approaches_include_correctness(self):
        for rid in RETRIEVAL_IDS:
            focus = APPROACHES[rid].eval_focus
            has_correctness = any("orrectness" in f for f in focus)
            assert has_correctness, f"{rid} is missing a Correctness-type scorer"
