from typing import Dict, Tuple, List
from abc import abstractmethod
from ._subsystem_code import SubsystemCode

Operator = Dict[Tuple, str]  # Coordinate to pauli ('X', 'Y' or 'Z')


class StabilizerCode(SubsystemCode):
    """Abstract class for generic stabilizer codes (CSS or not)

    Any subclass should override the following four methods:
    - get_qubit_coordinates() to define all the coordinates in the lattice
    that contain qubits
    - get_stabilizer_coordinates() to define all the coordinates in the lattice
    that contain stabilizers
    - qubit_axis(location) to return the axis of a qubit at a given location
    (when qubit have an orientation in space, for instance when they are edges)

    Using only those methods, a StabilizerCode will then automatically create
    the corresponding parity-check matrix (in self.stabilizers) and can be used
    to make a visualization in the GUI or calculate thresholds.
    """

    _deformation_operator = "get_stabilizer"

    def get_gauge_coordinates(self) -> List[Tuple]:
        """"Coordinates of all the gauge operators.
        For stabilizer codes, those are the same as the stabilizers"""

        return self.get_stabilizer_coordinates()

    def get_gauge_operator(self, gauge_coordinate: Tuple) -> Operator:
        return self.get_stabilizer(gauge_coordinate)

    def gauge_type(self, gauge_coordinate: Tuple) -> str:
        return self.stabilizer_type(gauge_coordinate)

    def gauge_representation(self, gauge_coordinate: Tuple) -> Dict:
        return self.stabilizer_representation(gauge_coordinate)

    def get_stabilizer_gauge_operators(self, location: Tuple) -> List[Tuple]:
        return [location]

    @abstractmethod
    def get_stabilizer(self, location: Tuple) -> Operator:
        """ Returns a stabilizer, formatted as dictionary that assigns a Pauli
        operator ('X', 'Y' or 'Z') to each qubit location in the support of
        the stabilizer.

        For example, for a vertex stabilizer in the 2D toric code, we could
        have
        `get_stabilizer((1,1)) -> {(1,0): 'X', (0, 1): 'X', (2, 1): 'X',
        (1, 2): 'X'}`

        Parameters
        ----------
        location: Tuple
            Location of the stabilizer in the coordinate system

        Returns
        -------
        stabilizer: Dict[Tuple, str]
            Dictionary that assigns a Pauli operator ('X', 'Y' or 'Z') to each
            qubit location in the support of the stabilizer
        """
