import numpy as np
from .utils import PartUnity, PPCA
from .emcoords import EMCoords

class ProjectiveCoords(EMCoords):
    """
    Object that performs multiscale real projective coordinates via
    persistent cohomology of sparse filtrations (Jose Perea 2018).

    Parameters
    ----------
    X: ndarray(N, d)
        A point cloud with N points in d dimensions
    n_landmarks: int
        Number of landmarks to use
    distance_matrix: boolean
        If true, treat X as a distance matrix instead of a point cloud
    maxdim : int
        Maximum dimension of homology. Only dimension 1 is needed for real projective coordinates,
        but it may be of interest to see other dimensions (e.g. for a torus)
    partunity_fn: ndarray(n_landmarks, N) -> ndarray(n_landmarks, N)
        A partition of unity function

    """

    def __init__(self, X, n_landmarks, distance_matrix=False, maxdim=1, verbose=False):
        prime = 2
        EMCoords.__init__(
            self,
            X=X,
            n_landmarks=n_landmarks,
            distance_matrix=distance_matrix,
            prime=prime,
            maxdim=maxdim,
            verbose=verbose,
        )
        self.ppca = None
        self._coordinate_fit = None

    def get_coordinates(
        self,
        perc=0.9,
        cocycle_idx=0,
        proj_dim=2,
        partunity_fn=PartUnity.linear,
        standard_range=True,
        projective_dim_red_mode="exponential",
        save_projections=False
    ):
        """
        Get real projective coordinates.

        Parameters
        ----------
        perc : float
            Percent coverage. Must be between 0 and 1.
        cocycle_idx : list
            Integer representing the index of the persistent cohomology class
            used to construct the Eilenberg-MacLane coordinate. Persistent cohomology
            classes are ordered by persistence, from largest to smallest.
        proj_dim : integer
            Dimension down to which to project the data.
        partunity_fn: (dist_land_data, r_cover) -> phi
            A function from the distances of each landmark to a bump function
        standard_range : bool
            Whether to use the parameter perc to choose a filtration parameter that guarantees
            that the selected cohomology class represents a class in the Cech complex.
        projective_dim_red_mode : string
            Either "one-by-one", "exponential", or "direct". How to perform equivariant
            dimensionality reduction. "exponential" usually works best, being fast
            without compromising quality.
        save_projections : bool
            Save the projections required to transform new points.

        Returns
        -------
        ndarray(N, proj_dim+1)
            The projective coordinates

        Raises
        ------
        ValueError
            If the open landmark balls at the selected radius do not cover the data.

        """

        n_landmarks = self._n_landmarks

        homological_dimension = 1
        cohomdeath_rips, cohombirth_rips, cocycle = self.get_representative_cocycle(
            cocycle_idx, homological_dimension
        )

        r_cover, _ = EMCoords.get_cover_radius(
            self, perc, cohomdeath_rips, cohombirth_rips, standard_range
        )

        if self._coverage >= r_cover:
            raise ValueError(
                f"The open landmark balls do not cover all samples at radius {r_cover:g}. "
                f"The radius must exceed {self._coverage:g}. "
                "Increase perc or use more landmarks."
            )
        varphi, ball_indx = EMCoords.get_covering_partition(self, r_cover, partunity_fn)

        root_of_unity = -1

        cocycle_matrix = np.ones((n_landmarks, n_landmarks), dtype=float)
        cocycle_matrix[cocycle[:, 0], cocycle[:, 1]] = root_of_unity ** cocycle[:, 2]
        cocycle_matrix[cocycle[:, 1], cocycle[:, 0]] = (1 / root_of_unity) ** cocycle[:,2]

        class_map = self._class_map(varphi, ball_indx, cocycle_matrix)
        ppca = PPCA(n_components=proj_dim, projective_dim_red_mode=projective_dim_red_mode)
        X = ppca.fit_transform(class_map, self.verbose, save=save_projections)
        self.ppca = ppca
        self._variance = ppca.variance
        self._coordinate_fit = (r_cover, partunity_fn, cocycle_matrix) if save_projections else None
        return X

    def transform(self, X, *, distance_matrix=False):
        """Evaluate the last projective map. It must have saved its projections.

        X contains M query points with the same dimension as the training data.
        With distance_matrix=True, X has shape (n_landmarks, M) in landmark_indices
        order. Fits from distance matrices require this format.

        Return an array of shape (M, proj_dim + 1).
        Raise ValueError if a query lies outside the open landmark balls.
        """
        if self._coordinate_fit is None:
            raise ValueError("Call get_coordinates with save_projections=True before transform")
        r_cover, partunity_fn, cocycle_matrix = self._coordinate_fit
        varphi, ball_indx = self._query_partition(X, distance_matrix, r_cover, partunity_fn)
        return self.ppca.transform(self._class_map(varphi, ball_indx, cocycle_matrix))

    @staticmethod
    def _class_map(varphi, ball_indx, cocycle_matrix):
        return np.sqrt(varphi.T) * cocycle_matrix[ball_indx]
