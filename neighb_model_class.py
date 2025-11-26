import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from tqdm import tqdm
from joblib import Parallel, delayed
import joblib
import os


# Raw neighbor-level features (from your non-temporal dataset)
NEIGHBOR_FEATURES = [
    'accommodates', 'air_conditioning',  'availability_30', 'availability_365',
    'availability_60',
    'availability_90', 'avg_price', 'bathrooms', 'bedrooms', 'beds',
    'calculated_host_listings_count',
    'calculated_host_listings_count_entire_homes',
    'calculated_host_listings_count_private_rooms',
    'calculated_host_listings_count_shared_rooms',
    'days_as_host', 'days_since_first_review', 'days_since_last_review',
    'days_since_last_review', 'days_as_host',
    'estimated_occupancy_l365d',
    'estimated_revenue_l365d',
    'free_parking', 'gym', 'heating',
    'host_acceptance_rate', 'host_has_profile_pic', 'host_identity_verified',
    'host_is_superhost',
    'host_listings_count', 'host_response_rate',
    # 'host_response_time',
    'host_response_time_other',
    'host_response_time_within a day',
    'host_response_time_within a few hours',
    'host_response_time_within an hour',
    'host_total_listings_count', 'hot_tub', 'hot_tub_private',
    'hot_tub_shared',
    'housekeeping', 'instant_bookable',
    'maximum_maximum_nights', 'maximum_minimum_nights',
    'maximum_nights', 'maximum_nights_avg_ntm',
    'med_price',
    'minimum_maximum_nights', 'minimum_minimum_nights',
    'minimum_nights', 'minimum_nights_avg_ntm',
    'number_of_reviews', 'number_of_reviews_l30d', 'number_of_reviews_ltm',
    'number_of_reviews_ly',
    'paid_parking', 'pool', 'pool_indoor', 'pool_outdoor',
    'pool_private', 'pool_shared', 'price_capped',
    'privacy_private', 'privacy_room in', 'privacy_shared',
    'review_scores_accuracy',
    'review_scores_checkin',
    'review_scores_cleanliness',
    'review_scores_communication', 'review_scores_location',
    'review_scores_rating',
    'review_scores_value',
    'reviews_per_month',
    'room_type_Hotel room',
    'room_type_Private room',
    'room_type_Shared room'
]


class NeighborhoodEmbedder:
    """
    Build PCA-based neighborhood embeddings using distance bands.

    Workflow:
    ---------
    1. Instantiate with full listing data + config.
    2. Call .fit() to:
       - build per-slice BallTrees
       - fit scaler + PCA on neighbor features
       - precompute PCA embeddings for all listings
    3. Call .embedding_for_listing(listing_id) or .build_all_embeddings().
    """

    def __init__(
        self,
        df_all: pd.DataFrame,
        neighbor_features: list,
        band_edges_miles=(0.1, 0.25, 0.5),
        pca_components=10,
        slice_col="slice",
        id_col="listing_id",
    ):
        self.df_all = df_all.copy()
        self.neighbor_features = neighbor_features
        self.band_edges_miles = list(band_edges_miles)
        self.pca_components = pca_components
        self.slice_col = slice_col
        self.id_col = id_col

        # Will be set in fit()
        self.dfs_by_slice = {}
        self.trees_by_slice = {}
        self.coords_by_slice = {}
        self.ids_by_slice = {}

        self.df_features = None
        self.scaler = None
        self.pca = None
        self.X_scaled = None
        self.X_emb = None
        self.id_to_idx = None

    # -----------------------------
    # Public API
    # -----------------------------
    def fit(self):
        """Build trees, fit PCA, and precompute embeddings."""
        self._build_slice_views_and_trees()
        self._fit_pca_and_embeddings()
        self._store_band_bins()
        return self

    def embedding_for_listing(self, listing_id):
        """Return a dict of bandA/B/C embedding features for a single listing."""
        return self._compute_embedding_for_listing(listing_id)

    def build_all_embeddings(self):
        """Compute embeddings for all listings and return a merged DataFrame."""
        embeddings = []
        for lid in tqdm(self.df_all[self.id_col]):
            emb = self._compute_embedding_for_listing(lid)
            emb[self.id_col] = lid
            embeddings.append(emb)

        df_emb = pd.DataFrame(embeddings)
        df_final = self.df_all.merge(df_emb, on=self.id_col, how="left")
        return df_final

    def build_all_embeddings_parallel(self, n_jobs=-1, batch_size=256):
        """
        Parallelized version of build_all_embeddings().
        n_jobs = -1 uses all cores.
        """
        listing_ids = self.df_all[self.id_col].values

        def _compute(lid):
            emb = self._compute_embedding_for_listing(lid)
            emb[self.id_col] = lid
            return emb

        results = Parallel(n_jobs=n_jobs, prefer="processes", batch_size=batch_size)(
            delayed(_compute)(lid) for lid in listing_ids
        )

        df_emb = pd.DataFrame(results)
        df_final = self.df_all.merge(df_emb, on=self.id_col, how="left")
        return df_final

    def save(self, path):
        """
        Pickle the entire NeighborhoodEmbedder object.
        Recommended extension: .pkl
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        print(f"[NeighborhoodEmbedder] Saved to {path}")

    @staticmethod
    def load(path):
        """
        Load a previously saved NeighborhoodEmbedder.
        """
        obj = joblib.load(path)
        print(f"[NeighborhoodEmbedder] Loaded from {path}")
        return obj

    # -----------------------------
    # Internal helpers
    # -----------------------------
    def _build_slice_views_and_trees(self):
        """Group by slice and build BallTree per slice."""
        self.dfs_by_slice = {
            s: g.reset_index(drop=True)
            for s, g in self.df_all.groupby(self.slice_col)
        }

        for s, df_s in self.dfs_by_slice.items():
            coords = np.radians(df_s[["latitude", "longitude"]].values)
            tree = BallTree(coords, metric="haversine")

            self.trees_by_slice[s] = tree
            self.coords_by_slice[s] = coords
            self.ids_by_slice[s] = df_s[self.id_col].values

    def _fit_pca_and_embeddings(self):
        """Fit scaler+PCA on neighbor features and precompute embeddings for all listings."""
        # Build base feature frame indexed by listing_id
        df_features = (
            self.df_all
            .set_index(self.id_col)[self.neighbor_features]
            .copy()
        )

        # One-hot encode some categoricals if present
        cat_cols = []
        for c in ["room_type", "privacy", "amenities"]:
            if c in df_features.columns:
                cat_cols.append(c)

        if cat_cols:
            df_features = pd.get_dummies(
                df_features, columns=cat_cols, drop_first=True)

        df_features = df_features.fillna(0)

        self.df_features = df_features

        # Fit scaler + PCA
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(df_features.values)

        self.pca = PCA(n_components=self.pca_components)
        X_emb = self.pca.fit_transform(X_scaled)

        self.X_scaled = X_scaled
        self.X_emb = X_emb

        # Map listing_id → row index
        self.id_to_idx = {lid: i for i,
                          lid in enumerate(self.df_features.index)}

    # -----------------------------
    # Distance + band logic
    # -----------------------------
    def _get_distances_for_listing(self, listing_id):
        """Return (neighbor_ids, distances_mi) for the given listing_id."""
        row = self.df_all.loc[self.df_all[self.id_col] == listing_id].iloc[0]
        lat, lon, slc = row["latitude"], row["longitude"], row[self.slice_col]

        tree = self.trees_by_slice[slc]
        df_s = self.dfs_by_slice[slc]
        ids = self.ids_by_slice[slc]

        d, idx = tree.query(
            np.radians([[lat, lon]]),
            k=len(df_s),
            return_distance=True,
        )
        dist_mi = d[0] * 3958.756  # haversine radians → miles
        return ids, dist_mi

    def _label_bands(self, dist_mi):
        idx = np.digitize(dist_mi, self.band_edges)
        return np.array([chr(64 + i) for i in idx])

    def _store_band_bins(self):
        self.band_edges = np.array(
            [0.0] + list(self.band_edges_miles) + [9999.0])

    # -----------------------------
    # Embedding logic
    # -----------------------------

    def _compute_embedding_for_listing(self, listing_id):
        """
        Use precomputed PCA embeddings and distance bands to build
        bandA/B/C mean embeddings for the given listing_id.
        """
        neighbor_ids, dist_mi = self._get_distances_for_listing(listing_id)
        bands = self._label_bands(dist_mi)

        out = {}
        n_components = self.pca.n_components_

        for band in ["A", "B", "C"]:
            mask = bands == band
            if not mask.any():
                # no neighbors in band → zero embedding
                for i in range(n_components):
                    out[f"band{band}_emb_{i}"] = 0.0
                continue

            # listing_ids in this band
            neigh_ids_band = neighbor_ids[mask]

            # convert listing_ids → integer indices in X_emb
            idxs = [self.id_to_idx[lid]
                    for lid in neigh_ids_band if lid in self.id_to_idx]

            if not idxs:
                for i in range(n_components):
                    out[f"band{band}_emb_{i}"] = 0.0
                continue

            band_emb = self.X_emb[idxs].mean(axis=0)

            for i, val in enumerate(band_emb):
                out[f"band{band}_emb_{i}"] = float(val)

        return out
