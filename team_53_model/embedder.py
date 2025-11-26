import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import BallTree
import joblib
from pathlib import Path
import json
from typing import List, Dict
from team_53_model.config import (
    PERF_FEATS,
    STRUCTURAL_FEATS,
    DISTANCE_BANDS  # e.g. [1.0, 3.0, 8.0] in km
)

EARTH_RADIUS_KM = 6371.0


class PerformanceGraphEmbedderV3:
    """
    V3 of performance graph embedder.

    Adds:
      - Geo-weighted performance KNN for Node2Vec
      - Distance band features
      - Competition features
      - Full train + inference support
    """

    def __init__(
        self,
        # used at train time
        perf_features: List[str] = PERF_FEATS,

        # used at both train + inference
        structural_features: List[str] = STRUCTURAL_FEATS,
        k_neighbors_graph: int = 20,
        k_neighbors_infer: int = 10,
        dimensions: int = 32,
        walk_length: int = 20,
        num_walks: int = 10,
        window: int = 5,
        workers: int = 4,
        geo_weight: float = 1.0,       # importance of geographic distance
        distance_bands: List[float] = DISTANCE_BANDS,
        min_city_size: int = 200
    ):
        self.perf_features = perf_features
        self.structural_features = structural_features
        self.kg = k_neighbors_graph
        self.ki = k_neighbors_infer
        self.dim = dimensions
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.window = window
        self.workers = workers
        self.geo_weight = geo_weight
        self.distance_bands = distance_bands
        self.min_city_size = min_city_size

        # internal storage
        self.city_perf_embeddings: Dict[str, pd.DataFrame] = {}
        self.city_struct_scaler: Dict[str, StandardScaler] = {}
        self.city_struct_tree: Dict[str, BallTree] = {}
        self.city_struct_matrix: Dict[str, np.ndarray] = {}
        self.city_index_map: Dict[str, pd.Index] = {}

    # -------------------------------------------------------------
    #                 Utility Functions
    # -------------------------------------------------------------

    def _haversine_km(self, latlon1, latlon2):
        """Compute haversine distance (km) between arrays latlon1 and latlon2."""
        lat1, lon1 = np.radians(latlon1[:, 0]), np.radians(latlon1[:, 1])
        lat2, lon2 = np.radians(latlon2[:, 0]), np.radians(latlon2[:, 1])

        dlat = lat2 - lat1[:, None]
        dlon = lon2 - lon1[:, None]

        a = np.sin(dlat/2)**2 + \
            np.cos(lat1[:, None]) * np.cos(lat2) * np.sin(dlon/2)**2
        return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))

    def _compute_distance_bands(self, coords):
        """Compute competition + band counts for each row given lat/lon coordinates."""
        tree = BallTree(np.radians(coords), metric='haversine')
        n = coords.shape[0]

        band_cols = {f"band_{b}km": np.zeros(n) for b in self.distance_bands}
        competition_weighted = np.zeros(n)

        for i, band in enumerate(self.distance_bands):
            # radius in radians
            radius_rad = band / EARTH_RADIUS_KM
            ind = tree.query_radius(np.radians(coords), r=radius_rad)

            for row_idx, neighbor_list in enumerate(ind):
                count = len(neighbor_list) - 1  # exclude itself
                band_cols[f"band_{band}km"][row_idx] = count

        # Weighted competition: sum(1 / distance)
        dists, idxs = tree.query(np.radians(coords), k=min(50, n))
        dists_km = dists * EARTH_RADIUS_KM
        competition_weighted = np.sum(1 / (dists_km + 1e-6), axis=1)

        df_bands = pd.DataFrame(band_cols)
        df_bands["competition_weighted"] = competition_weighted

        return df_bands

    # -------------------------------------------------------------
    #                   Training City Model
    # -------------------------------------------------------------

    def _fit_city(self, df_city: pd.DataFrame, city_name: str):
        """Fit embeddings + scalers for one city WITHOUT node2vec."""
        n = len(df_city)
        if n < self.min_city_size:
            print(
                f"[skip] {city_name}: only {n} listings (<{self.min_city_size})")
            return None

        print(f"[fit] city={city_name}, n={n}")

        # -------------------------------
        # PERFORMANCE KNN (perf + geo weighting)
        # -------------------------------
        perfX = df_city[self.perf_features].fillna(0)
        perf_scaled = StandardScaler().fit_transform(perfX)

        perf_tree = BallTree(perf_scaled)
        perf_dist, perf_idx = perf_tree.query(perf_scaled, k=self.kg + 1)

        perf_dist = perf_dist[:, 1:]
        perf_idx = perf_idx[:, 1:]

        coords = df_city[["latitude", "longitude"]].to_numpy()
        geo_km = self._haversine_km(coords, coords)

        combined = perf_dist + self.geo_weight * \
            geo_km[np.arange(n)[:, None], perf_idx]
        new_idx = np.argsort(combined, axis=1)[:, : self.kg]
        knn_idx = perf_idx[np.arange(n)[:, None], new_idx]

        # -------------------------------
        # NEW: PERFORMANCE AGGREGATE EMBEDDING (node2vec replacement)
        # -------------------------------
        # Take weighted mean of the neighbors' PERFORMANCE features
        perf_arr = perfX.to_numpy()

        emb = []
        for i in range(n):
            neigh = knn_idx[i]
            neigh_perf = perf_arr[neigh]

            # weights based on inverse combined distance
            combined_i = combined[i]
            neigh_combined = combined_i[new_idx[i]]
            w = 1 / (neigh_combined + 1e-6)
            w = w / w.sum()

            emb.append((neigh_perf * w[:, None]).sum(axis=0))

        emb = np.array(emb)

        # optionally reduce to desired dimensions
        # if self.dim != len(self.perf_features):
        if emb.shape[1] != self.dim:
            # Project with PCA to target dimension
            from sklearn.decomposition import PCA
            pca = PCA(n_components=self.dim)
            emb = pca.fit_transform(emb)

        colnames = [f"perf_emb_{i}" for i in range(self.dim)]
        df_emb = pd.DataFrame(emb, index=df_city.index, columns=colnames)

        # Save embedding table
        self.city_perf_embeddings[city_name] = df_emb
        self.city_index_map[city_name] = df_city.index

        # -------------------------------
        # STRUCTURAL KNN SETUP FOR INFERENCE
        # -------------------------------
        structX = df_city[self.structural_features].fillna(0)
        scal = StandardScaler().fit(structX)
        Xs = scal.transform(structX)

        self.city_struct_scaler[city_name] = scal
        self.city_struct_matrix[city_name] = Xs
        self.city_struct_tree[city_name] = BallTree(Xs)

        print(f"[done] city={city_name}: embeddings computed (no node2vec).")

    # -------------------------------------------------------------
    #                       Main Fit
    # -------------------------------------------------------------

    def fit(self, df: pd.DataFrame, city_col="city"):
        """Train embeddings + spatial features for each city."""
        for city, df_city in df.groupby(city_col):
            self._fit_city(df_city, city)
        return self

    # -------------------------------------------------------------
    #                       Fit + Return Embeddings
    # -------------------------------------------------------------

    def fit_transform(self, df, city_col="city"):
        """Fit and return embeddings + spatial features."""
        self.fit(df, city_col)

        dfs = []
        for city in self.city_perf_embeddings:
            df_emb = self.city_perf_embeddings[city]
            # Compute band + competition features
            coords = df.loc[df_emb.index, ["latitude", "longitude"]].to_numpy()
            bands = self._compute_distance_bands(coords)
            df_out = pd.concat([df_emb, bands], axis=1)
            dfs.append(df_out)

        return pd.concat(dfs).sort_index()

    # -------------------------------------------------------------
    #                    Inference: transform()
    # -------------------------------------------------------------

    def transform(self, df_new, city_col="city"):
        """Compute embeddings + spatial features for new listings."""
        output = []

        for city, df_city in df_new.groupby(city_col):
            if city not in self.city_struct_tree:
                print(f"[warning] No model for city {city}, skipping.")
                continue

            scal = self.city_struct_scaler[city]
            tree = self.city_struct_tree[city]
            emb_trained = self.city_perf_embeddings[city]

            X = df_city[self.structural_features].fillna(0)
            Xs = scal.transform(X)

            dist, idx = tree.query(Xs, k=min(self.ki, emb_trained.shape[0]))
            weights = 1 / (dist + 1e-6)
            weights = weights / weights.sum(axis=1, keepdims=True)

            emb_mat = emb_trained.values
            new_emb = np.einsum("ij,ijk->ik", weights, emb_mat[idx])

            df_emb = pd.DataFrame(new_emb, index=df_city.index,
                                  columns=emb_trained.columns)

            # Band + competition features
            coords = df_city[["latitude", "longitude"]].to_numpy()
            bands = self._compute_distance_bands(coords)

            df_out = pd.concat([df_emb, bands], axis=1)
            output.append(df_out)

        return pd.concat(output).sort_index() if output else pd.DataFrame()

    # -------------------------------------------------------------
    #                       Save / Load
    # -------------------------------------------------------------

    def save(self, path: str):
        """
        Save the PerformanceGraphEmbedder instance using joblib.
        All internal structures (scalers, trees, matrices, embeddings) are preserved.
        """

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            # core config
            "dim": self.dim,
            "kg": self.kg,
            "geo_weight": self.geo_weight,
            "min_city_size": self.min_city_size,
            "perf_features": self.perf_features,
            "structural_features": self.structural_features,
            "city_col": self.city_col,

            # fitted components
            "city_perf_embeddings": self.city_perf_embeddings,
            "city_index_map": self.city_index_map,
            "city_struct_scaler": self.city_struct_scaler,
            "city_struct_matrix": self.city_struct_matrix,
            "city_struct_tree": self.city_struct_tree,
        }

        joblib.dump(payload, path)

        metadata = {
            "version": "1.0",
            "notes": "PerformanceGraphEmbedder (node2vec-free)",
        }
        with open(str(path) + ".metadata.json", "w") as f:
            json.dump(metadata, f, indent=4)

        print(f"[saved] embedder to {path}")

    @classmethod
    def load(cls, path: str):
        """
        Load a PerformanceGraphEmbedder saved with Embedder.save().
        Restores all scalers, matrices, trees, embeddings, and config.
        """
        import joblib
        from pathlib import Path

        payload = joblib.load(path)

        obj = cls(
            dim=payload["dim"],
            kg=payload["kg"],
            geo_weight=payload["geo_weight"],
            min_city_size=payload["min_city_size"],
            perf_features=payload["perf_features"],
            structural_features=payload["structural_features"],
            city_col=payload["city_col"],
        )

        obj.city_perf_embeddings = payload["city_perf_embeddings"]
        obj.city_index_map = payload["city_index_map"]
        obj.city_struct_scaler = payload["city_struct_scaler"]
        obj.city_struct_matrix = payload["city_struct_matrix"]
        obj.city_struct_tree = payload["city_struct_tree"]

        print(f"[loaded] embedder from {path}")
        return obj

    def summary(self):
        return {
            "n_cities": len(self.city_perf_embeddings),
            "dimensions": self.dim,
            "perf_features": self.perf_features,
            "structural_features": self.structural_features,
            "min_city_size": self.min_city_size,
        }
