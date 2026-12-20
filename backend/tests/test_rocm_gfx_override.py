"""Which HSA_OVERRIDE_GFX_VERSION the server sets from rocminfo (#1398, #1123)."""

import pytest

from backend.utils.platform_detect import hsa_gfx_override, rocminfo_gpu_archs

# Trimmed from the #1398 report: RX 5600 XT (gfx1010) plus a Ryzen 9600X iGPU (gfx1036),
# each with its generic ISA target as listed by ROCm 6.3+.
RDNA1_WITH_IGPU = """
*******
Agent 2
*******
  Name:                    gfx1010
  Marketing Name:          AMD Radeon RX 5600 XT
  ISA Info:
    ISA 1
      Name:                    amdgcn-amd-amdhsa--gfx1010:xnack-
    ISA 2
      Name:                    amdgcn-amd-amdhsa--gfx10-1-generic:xnack-
*******
Agent 3
*******
  Name:                    gfx1036
  Marketing Name:          AMD Radeon Graphics
  ISA Info:
    ISA 1
      Name:                    amdgcn-amd-amdhsa--gfx1036
    ISA 2
      Name:                    amdgcn-amd-amdhsa--gfx10-3-generic
"""


def test_generic_isa_targets_are_not_gpus():
    assert rocminfo_gpu_archs(RDNA1_WITH_IGPU) == ["gfx1010", "gfx1036"]


def test_generic_target_alone_does_not_force_an_override_on_rdna4():
    output = "Name: gfx1201\nName: amdgcn-amd-amdhsa--gfx1201\nName: amdgcn-amd-amdhsa--gfx12-generic\n"
    archs = rocminfo_gpu_archs(output)
    assert archs == ["gfx1201"]
    assert hsa_gfx_override(archs) is None


@pytest.mark.parametrize(
    ("archs", "expected"),
    [
        (["gfx1031"], "10.3.0"),  # RX 6700 XT
        (["gfx1032", "gfx1036"], "10.3.0"),  # RDNA 2 dGPU + RDNA 2 iGPU
        (["gfx1031", "gfx90c"], "10.3.0"),  # RDNA 2 dGPU + Vega iGPU, unchanged
        (["gfx1010"], None),  # #1398: RDNA 1 page-faults under 10.3.0
        (["gfx1010", "gfx1036"], None),  # #1398: the iGPU must not force it either
        (["gfx1100", "gfx1036"], None),  # #1123: RDNA 3 keeps its native kernels
        (["gfx1201"], None),
        (["gfx906"], None),  # Vega 20 has native kernels; 10.3.0 is a different ISA
    ],
)
def test_override_only_when_it_helps_every_gpu(archs, expected):
    assert hsa_gfx_override(archs) == expected
