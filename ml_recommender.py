"""
ml_recommender.py — Collaborative Filtering Recommendation Engine
Uses scikit-learn's cosine_similarity on a user-item interaction matrix.

Flow:
  1. Build a user × resource matrix (rows = users, cols = resources)
     Cell value = weighted score: download=1.0, rate=user_rating, view=0.3
  2. Compute cosine similarity between every pair of users.
  3. For the target user, find the K most similar users.
  4. Aggregate their interactions (weighted by similarity) to score resources
     the target user has NOT yet interacted with.
  5. Return the top-N resource IDs.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pickle, os

MODEL_PATH = 'model/cf_matrix.pkl'

# ─── Weight for each action ───────────────────────────────────────────────────
ACTION_WEIGHTS = {
    'view':     0.3,
    'download': 1.0,
    'rate':     None,   # uses the actual rating value
}

def _build_matrix(db, Interaction, Resource):
    """Return (matrix, user_ids, resource_ids)."""
    interactions = Interaction.query.all()
    if not interactions:
        return None, [], []

    user_ids     = sorted(set(i.user_id     for i in interactions))
    resource_ids = sorted(set(i.resource_id for i in interactions))

    u_idx = {u: idx for idx, u in enumerate(user_ids)}
    r_idx = {r: idx for idx, r in enumerate(resource_ids)}

    matrix = np.zeros((len(user_ids), len(resource_ids)), dtype=np.float32)

    for inter in interactions:
        ui = u_idx[inter.user_id]
        ri = r_idx[inter.resource_id]
        if inter.action == 'rate' and inter.rating:
            weight = inter.rating / 5.0   # normalise 1-5 → 0.2-1.0
        else:
            weight = ACTION_WEIGHTS.get(inter.action, 0.1)
        matrix[ui][ri] = max(matrix[ui][ri], weight)   # keep highest signal

    return matrix, user_ids, resource_ids


def train_model(db, Interaction, Resource):
    """Pre-compute and persist the similarity matrix."""
    matrix, user_ids, resource_ids = _build_matrix(db, Interaction, Resource)
    if matrix is None:
        print('[ML] Not enough data to train.')
        return

    similarity = cosine_similarity(matrix)   # shape: (n_users, n_users)
    os.makedirs('model', exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump({
            'similarity':    similarity,
            'user_ids':      user_ids,
            'resource_ids':  resource_ids,
            'matrix':        matrix,
        }, f)
    print(f'[ML] Model trained — {len(user_ids)} users, {len(resource_ids)} resources.')


def get_recommendations(user_id, db, Interaction, Resource, n=6, k_neighbors=5):
    """
    Return a list of up to n resource IDs recommended for user_id.
    Falls back to most-downloaded resources if no model / insufficient data.
    """
    # ── Try loading the pre-trained model ─────────────────────────────────────
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            data = pickle.load(f)
        similarity   = data['similarity']
        user_ids     = data['user_ids']
        resource_ids = data['resource_ids']
        matrix       = data['matrix']
    else:
        # Build on-the-fly (slower, for first run)
        matrix, user_ids, resource_ids = _build_matrix(db, Interaction, Resource)
        if matrix is None or user_id not in user_ids:
            return _fallback(Resource, n)
        similarity = cosine_similarity(matrix)

    if user_id not in user_ids:
        return _fallback(Resource, n)

    u_idx   = {u: i for i, u in enumerate(user_ids)}
    r_idx   = {r: i for i, r in enumerate(resource_ids)}
    uid     = u_idx[user_id]

    # ── Find K nearest neighbours (excluding self) ────────────────────────────
    sim_scores  = similarity[uid].copy()
    sim_scores[uid] = 0                         # exclude self
    neighbor_idxs = np.argsort(sim_scores)[::-1][:k_neighbors]

    # ── Resources already interacted with by the target user ─────────────────
    seen = set(np.where(matrix[uid] > 0)[0])

    # ── Weighted aggregate score for unseen resources ─────────────────────────
    scores = np.zeros(len(resource_ids), dtype=np.float32)
    for nidx in neighbor_idxs:
        weight = sim_scores[nidx]
        if weight <= 0:
            continue
        scores += weight * matrix[nidx]

    # Zero out already-seen resources
    for s in seen:
        scores[s] = 0

    # ── Pick top-N ────────────────────────────────────────────────────────────
    top_idxs = np.argsort(scores)[::-1][:n]
    recommended = [resource_ids[i] for i in top_idxs if scores[i] > 0]

    # Pad with fallback if not enough
    if len(recommended) < n:
        fallback = _fallback(Resource, n, exclude=recommended)
        recommended += fallback[:n - len(recommended)]

    return recommended[:n]


def _fallback(Resource, n, exclude=None):
    """Return most-downloaded resource IDs as a safety net."""
    exclude = exclude or []
    resources = (Resource.query
                 .filter(~Resource.id.in_(exclude))
                 .order_by(Resource.downloads.desc())
                 .limit(n).all())
    return [r.id for r in resources]
