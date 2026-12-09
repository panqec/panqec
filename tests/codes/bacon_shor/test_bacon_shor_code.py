import numpy as np
import pytest

from panqec.bpauli import brank, bs_prod
from panqec.bsparse import vstack
from panqec.codes import BaconShorCode


@pytest.fixture(params=[(1, 1), (2, 2), (3, 3), (2, 3)])
def code(request):
    return BaconShorCode(*request.param)


def test_gauge_center(code):
    lx, ly = code.size
    n, k, r = (lx + 1)*(ly + 1), 1, lx*ly
    gauge = code.gauge_matrix
    stabilizer = code.stabilizer_matrix
    gauge_commutators = bs_prod(gauge, gauge)

    assert (code.n, code.k, code.d) == (n, k, min(lx, ly) + 1)
    assert brank(gauge) == n - k + r
    assert brank(stabilizer) == n - k - r
    assert brank(gauge_commutators) == 2*r
    assert not np.any(bs_prod(stabilizer, gauge))

    for row, location in enumerate(code.stabilizer_coordinates):
        assert np.array_equal(
            stabilizer.getrow(row).toarray()[0],
            code.to_bsf(code.get_stabilizer(location)),
        )


def test_bare_logical_operators(code):
    logical_x, logical_z = code.logicals_x, code.logicals_z
    gauge = code.gauge_matrix

    assert not np.any(bs_prod(logical_x, gauge))
    assert not np.any(bs_prod(logical_z, gauge))
    assert np.array_equal(bs_prod(logical_x, logical_z), np.eye(code.k))
    assert brank(vstack([gauge, logical_x, logical_z])) == (
        brank(gauge) + 2*code.k
    )


def test_gauge_products_cancel_overlapping_paulis():
    class AlternativeBaconShor(BaconShorCode):
        def get_gauge_coordinates(self):
            return super().get_gauge_coordinates() + [(1, 4)]

        def get_gauge_operator(self, location):
            if location == (1, 4):
                first = super().get_gauge_operator((1, 0))
                second = super().get_gauge_operator((1, 2))
                return {**first, **second}
            return super().get_gauge_operator(location)

        def get_stabilizer_gauge_operators(self, location):
            if location == (1, 1, 0):
                return [(1, 4), (1, 0), (1, 2), (1, 2)]
            return super().get_stabilizer_gauge_operators(location)

    code = AlternativeBaconShor(1)
    expected = code.get_gauge_operator((1, 2))
    assert code.get_stabilizer((1, 1, 0)) == expected
    row = code.stabilizer_matrix.getrow(0)
    assert row.nnz == 2
    assert np.array_equal(row.toarray()[0], code.to_bsf(expected))
    assert code.stabilizer_gauge_matrix[0, code.gauge_index[(1, 2)]] == 0


def test_deformation_applies_to_gauge_and_stabilizer_operators():
    class DeformableBaconShor(BaconShorCode):
        def get_deformation(self, location, deformation_name, **kwargs):
            return {'X': 'Z', 'Y': 'Y', 'Z': 'X'}

    code = DeformableBaconShor(1)
    gauge = code.gauge_matrix.toarray()
    stabilizer = code.stabilizer_matrix.toarray()

    for _ in range(2):
        code.deform('Hadamard')
        assert np.array_equal(
            code.gauge_matrix.toarray(),
            np.roll(gauge, code.n, axis=1),
        )
        assert np.array_equal(
            code.stabilizer_matrix.toarray(),
            np.roll(stabilizer, code.n, axis=1),
        )
