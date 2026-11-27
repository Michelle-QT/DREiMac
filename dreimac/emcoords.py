"""
A superclass for shared code across all different types of coordinates
"""
from numbers import Integral

import numpy as np
from scipy.spatial.distance import cdist
import time
from .utils import CohomologyUtils, PartUnity
from ripser import ripser
import warnings


class EMCoords(object):
    def __init__(self, X, n_landmarks, distance_matrix, prime, maxdim, verbose):
        """
        Perform persistent homology on the landmarks, store distance
        from the landmarks to themselves and to the rest of the points,
        and sort persistence diagrams and cocycles in decreasing order of persistence

        Parameters
        ----------
        X: ndarray(N, d)
            A point cloud with N points in d dimensions, or a matrix of distances from N points to d points.
            See distance_matrix, below, for a description of the second scenario.
        n_landmarks: int
            Number of landmarks to use
        distance_matrix: boolean
            If true, treat X as a distance matrix instead of a point cloud.
            If X is square, then the i-th row should represent the same point as the i-th column, meaning
            that the matrix should be symmetric.
            If X is not square, then it should have more columns than rows (i.e., N > d).
            Moreover, if i < N, the i-th row should represent the same point as the i-th column.
            When X is not square, the rows of X are interpreted as a subsample and the columns as all available points; thus
            X represents the distance from the points in the subsample to all available points.
        prime : int
            Field coefficient with which to compute rips on landmarks
        maxdim : int
            Maximum dimension of homology. 

        """
        assert maxdim >= 1
        if not isinstance(n_landmarks, Integral) or not 1 <= n_landmarks <= X.shape[0]:
            raise ValueError(f"n_landmarks must be an integer between 1 and {X.shape[0]}")
        self.verbose = verbose
        self._X = X
        if verbose:
            tic = time.time()
            print("Doing TDA...")
        if distance_matrix is False:
            ripser_metric_input = X 
        elif X.shape[0] == X.shape[1]:
            ripser_metric_input = X 
        else:
            ripser_metric_input = X[:,:X.shape[0]]
        res = ripser(
            ripser_metric_input,
            distance_matrix=distance_matrix,
            coeff=prime,
            maxdim=maxdim,
            n_perm=n_landmarks,
            do_cocycles=True,
        )
        if verbose:
            print("Elapsed time persistence: %.3g seconds" % (time.time() - tic))
        self._prime = prime
        self._dgms = res["dgms"]
        # TODO: the following is kept for backwards compatibility, remove in next interface-breaking version
        self.dgms_ = self._dgms
        self._idx_land = res["idx_perm"]
        self._n_landmarks = len(self._idx_land)
        self._landmark_points = None if distance_matrix else X[self._idx_land]
        #self.dist_land_data_ = res["dperm2all"]
        if distance_matrix is False:
            self._dist_land_data = res["dperm2all"]
        elif X.shape[0] == X.shape[1]:
            self._dist_land_data = res["dperm2all"]
        else:
            self._dist_land_data = X[self._idx_land,:]
        self._coverage = np.max(np.min(self._dist_land_data, 0))
        self._dist_land_land = self._dist_land_data[:, self._idx_land]
        self._cocycles = res["cocycles"]
        # Sort persistence diagrams in descending order of persistence
        for i in range(1, maxdim+1):
            idxs = np.argsort(self._dgms[i][:, 0] - self._dgms[i][:, 1])
            self._dgms[i] = self._dgms[i][idxs, :]
            dgm_lifetime = np.array(self._dgms[i])
            dgm_lifetime[:, 1] -= dgm_lifetime[:, 0]
            self._cocycles[i] = [self._cocycles[i][idx] for idx in idxs]
        CohomologyUtils.reindex_cocycles(self._cocycles, self._idx_land, X.shape[0])


    def get_representative_cocycle(self, cohomology_class, homological_dimension):
        """
        Compute the representative cocycle, given a list of cohomology classes

        Parameters
        ----------
        cohomology_class : integer
            Integer representing the index of the persistent cohomology class.
            Persistent cohomology classes are ordered by persistence, from largest to smallest.

        Returns
        -------
        cohomdeath: float
            Cohomological death of the linear combination or single cocycle
        cohombirth: float
            Cohomological birth of the linear combination or single cocycle
        cocycle: ndarray(K, homological_dimension+2, dtype=int)
            Representative cocycle. First homological_dimension+1 columns are vertex indices,
            and last column takes values in finite field corresponding to self._prime.
            The number of rows K is the number of simplices on which the cocycle is non-zero.
        """

        if not isinstance(cohomology_class, Integral):
            raise TypeError("The cohomology class index must be an integer")
        cohomology_class = int(cohomology_class)
        dgm = self._dgms[homological_dimension]
        if len(dgm) == 0:
            raise ValueError(f"There are no persistent cohomology classes in dimension {homological_dimension}")
        if not 0 <= cohomology_class < len(dgm):
            raise ValueError(f"The cohomology class index must be between 0 and {len(dgm) - 1}")
        cocycles = self._cocycles[homological_dimension]
        return (
            dgm[cohomology_class, 0],
            dgm[cohomology_class, 1],
            cocycles[cohomology_class],
        )

    def get_cover_radius(self, perc, cohomdeath_rips, cohombirth_rips, standard_range):
        """
        Determine radius for covering balls

        Parameters
        ----------
        perc : float
            Finite interpolation parameter in [0, 1]. The open Rips threshold
            excludes simplices at exactly that threshold. In particular, when
            standard_range is False, perc=0 can exclude the simplices that
            create the selected class at its birth.
        cohomdeath: float
            Cohomological death
        cohombirth: float
            Cohomological birth
        standard_range: float
            Whether or not to use the range that guarantees that the cohomology class selected
            is a non-trivial cohomology class in the Cech complex. If False, the class is only
            guaranteed to be non-trivial in the Rips complex.

        Returns
        -------
        r_cover : float
        rips_threshold : float

        """
        if not 0 <= perc <= 1:
            raise ValueError("perc must be finite and between 0 and 1")
        start = 2*cohomdeath_rips if standard_range else cohomdeath_rips
        end = cohombirth_rips
        if start > end:
            raise Exception(
                f"The scale interval is empty (start={start}, end={end}). "
                "Try using more landmarks. Changing perc cannot repair an empty interval. "
                "Setting standard_range=False retains only the Rips-level guarantee."
            )
        self._rips_threshold = (1 - perc) * start + perc * end
        self._r_cover = self._rips_threshold / 2

        return self._r_cover, self._rips_threshold

    @property
    def landmark_indices(self):
        """The training indices of the landmarks, in landmark order."""
        return self._idx_land.copy()

    def _query_partition(self, X, distance_matrix, r_cover, partunity_fn):
        X = np.asarray(X, dtype=float)
        if distance_matrix:
            if X.ndim != 2 or X.shape[0] != self._n_landmarks:
                raise ValueError(f"Expected a distance matrix with {self._n_landmarks} landmark rows")
            distances = X
        else:
            if self._landmark_points is None:
                raise ValueError("Use distance_matrix=True after fitting from a distance matrix")
            if X.ndim != 2 or X.shape[1] != self._landmark_points.shape[1]:
                raise ValueError("Query points must have the same dimension as the training points")
            distances = cdist(self._landmark_points, X)
        if np.isnan(distances).any() or np.any(distances < 0):
            raise ValueError("Query distances must be nonnegative and cannot be NaN")
        return self._covering_partition(distances, r_cover, partunity_fn, strict=True)

    def get_covering_partition(self, r_cover, partunity_fn):
        """
        Create the open covering U = {U_1,..., U_{s+1}} and partition of unity

        Parameters
        ----------
        r_cover: float
            Covering radius
        partunity_fn: (dist_land_data, r_cover) -> phi
            A function from the distances of each landmark to a bump function

        Returns
        -------
        varphi: ndarray(n_data, dtype=float)
            varphi_j(b) = phi_j(b)/(phi_1(b) + ... + phi_{n_landmarks}(b)),
        ball_indx: ndarray(n_data, dtype=int)
            The index of the first open set each data point belongs to
        """
        return self._covering_partition(self._dist_land_data, r_cover, partunity_fn)

    @staticmethod
    def _covering_partition(dist_land_data, r_cover, partunity_fn, *, strict=False):
        U = dist_land_data < r_cover
        covered = U.any(axis=0)
        if strict and not covered.all():
            raise ValueError("Query points are not covered by the open landmark balls")
        if partunity_fn is PartUnity.exp:
            log_phi = np.full(dist_land_data.shape, -np.inf)
            log_phi[U] = PartUnity._exp_log_weight(dist_land_data[U], r_cover)
            log_phi[:, covered] -= log_phi[:, covered].max(axis=0)
            phi = np.exp(log_phi)
        else:
            phi = np.zeros(dist_land_data.shape)
            phi[U] = partunity_fn(dist_land_data[U], r_cover)
        # Compute the partition of unity
        # varphi_j(b) = phi_j(b)/(phi_1(b) + ... + phi_{n_landmarks}(b))
        denom = np.sum(phi, 0)
        if not covered.all():
            warnings.warn(f"There are {(~covered).sum()} point not covered by a landmark")
        if np.any(covered & (denom == 0)):
            message = "The partition of unity has zero total weight at covered points"
            if strict:
                raise ValueError(message)
            warnings.warn(message)
        denom[denom == 0] = np.nan
        varphi = phi / denom[None, :]
        # To each data point, associate the index of the first open set it belongs to
        ball_indx = np.argmax(U, 0)
        return varphi, ball_indx
