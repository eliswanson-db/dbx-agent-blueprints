from backend.models.approach import deploy_specs, APPROACHES


def test_deploy_specs_matches_packaged_agents():
    spec = deploy_specs()
    assert "R02" in spec
    assert "A02" in spec
    assert spec["R02"]["endpoint_name"] == "agentbench-r02-simple-rag"
    assert spec["A02"]["module"] == "agents.langgraph_agent.agent"


def test_undeployed_r04_not_in_deploy_specs():
    spec = deploy_specs()
    assert "R04" not in spec
    assert APPROACHES["R04_genie_plus_rag"].deploy_module is None
