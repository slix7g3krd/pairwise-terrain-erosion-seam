import pytest
import graphics.terrain as mod

CASES = [
    ("chunk_iteration_sync", (1,)),
    ("cross_chunk_sample", (1,)),
    ("sediment_capacity_align", (1,)),
    ("flow_state_persist", (1,)),
    ("erosion_reduction_order", (1,)),
    ("seam_height_constraint", (1,)),
    ("load_terrain", (1,)),
    ("erode_chunk", (1,)),
    ("deposit_sediment", (1,)),
    ("present_terrain", (1,)),
    ("validate_terrain", (1,)),
    ("metrics_terrain", (1,)),
    ("audit_terrain", (1,)),
    ("fallback_terrain", (1,)),
    ("determinism_terrain", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
