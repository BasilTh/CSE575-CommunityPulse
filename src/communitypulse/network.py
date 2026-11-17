"""Reply-graph interaction and network features for each row of the prediction table.

For a snapshot time t, every feature uses only edges with created_utc < t:
  observation window = [t - observation_days, t)
  previous window    = [t - 2 * observation_days, t - observation_days), for the change features

The graph for a snapshot holds one weighted edge per ordered pair of contributors who replied to
each other inside the observation window. Edges come from reply_edges.parquet, so both ends are
known contributors; about 9.6% of replies answer a parent whose author is deleted and cannot
appear as an edge at all, so the graph undercounts interaction by that much.

Features are returned for the labelled authors only, but every contributor active in the window
is a node, because a person's position depends on who their partners talk to.

Names here do not repeat Part 2's: `n_replies_sent` counts replies to *known* contributors, which
is a subset of `n_replies_to_others`, and the partner count itself stays in Part 2's `n_partners`.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from .features import DAY, KEY_COLUMNS, RECENT_DAYS, _in_window

NETWORK_FEATURE_GROUPS = {
    "interaction": [
        "n_replies_sent",
        "out_degree",
        "in_degree",
        "reciprocal_partners",
        "reciprocity",
        "repeat_partner_share",
        "top_partner_share",
    ],
    "position": ["pagerank", "core_number", "clustering", "two_hop_reach"],
    "partners": ["partner_degree_mean", "partner_active_share", "partner_replies_mean"],
    "network_change": ["partner_change", "new_partner_share", "partner_retention"],
}
NETWORK_FEATURE_COLUMNS = [column for columns in NETWORK_FEATURE_GROUPS.values() for column in columns]

# Absent from the graph means isolated, not unknown, so these become zero rather than missing.
COUNT_COLUMNS = ["n_replies_sent", "out_degree", "in_degree", "reciprocal_partners", "two_hop_reach", "core_number"]
ZERO_COLUMNS = ["pagerank", "clustering"]


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide, leaving the result missing where the denominator is zero rather than infinite."""
    denominator = denominator.astype("float64")
    return numerator.astype("float64") / denominator.where(denominator > 0)


def _directed_weights(window: pd.DataFrame) -> pd.DataFrame:
    """One row per ordered pair of contributors, with how many replies ran that way."""
    edges = window[window["responder"] != window["replied_to"]]
    return edges.groupby(["responder", "replied_to"], sort=False).size().rename("weight").reset_index()


def _partner_pairs(directed: pd.DataFrame) -> pd.DataFrame:
    """One row per (author, partner) pair, with the replies they exchanged in either direction."""
    mirrored = pd.concat(
        [
            directed.set_axis(["author", "partner", "weight"], axis=1),
            directed[["replied_to", "responder", "weight"]].set_axis(["author", "partner", "weight"], axis=1),
        ],
        ignore_index=True,
    )
    return mirrored.groupby(["author", "partner"], as_index=False, sort=False)["weight"].sum()


def _position_features(directed: pd.DataFrame, authors: pd.Index) -> pd.DataFrame:
    """PageRank, k-core, clustering and 2-hop reach for the authors that appear in the graph."""
    graph = nx.DiGraph()
    graph.add_nodes_from(set(directed["responder"]) | set(directed["replied_to"]))
    graph.add_weighted_edges_from(directed.itertuples(index=False, name=None))
    present = [author for author in authors if author in graph]
    simple = graph.to_undirected(reciprocal=False)
    adjacency = {node: set(neighbours) for node, neighbours in simple.adjacency()}

    reach = {}
    for author in present:
        neighbours = adjacency[author]
        second = set().union(*(adjacency[n] for n in neighbours)) if neighbours else set()
        reach[author] = len((neighbours | second) - {author})

    return pd.DataFrame(
        {
            "pagerank": pd.Series(nx.pagerank(graph, weight="weight")).reindex(present) if graph.number_of_edges() else 0.0,
            "core_number": pd.Series(nx.core_number(simple)).reindex(present),
            "clustering": pd.Series(nx.clustering(simple, nodes=present)),
            "two_hop_reach": pd.Series(reach),
        },
        index=pd.Index(present, name="author"),
    )


def _network_features_at(
    snapshot_utc: int,
    authors: pd.Index,
    edges: pd.DataFrame,
    comments: pd.DataFrame,
    posts: pd.DataFrame,
    observation_days: int,
    data_start_utc: int,
) -> pd.DataFrame:
    start = snapshot_utc - observation_days * DAY
    directed = _directed_weights(_in_window(edges, start, snapshot_utc))
    pairs = _partner_pairs(directed)

    out = pd.DataFrame(index=authors)
    out["n_replies_sent"] = directed.groupby("responder")["weight"].sum()
    out["out_degree"] = directed.groupby("responder").size()
    out["in_degree"] = directed.groupby("replied_to").size()

    # A partner replied to is also a partner who replied, so degree here is the undirected one.
    partner_count = pairs.groupby("author").size()
    reverse = directed.rename(columns={"responder": "replied_to", "replied_to": "responder"})
    mutual = directed.merge(reverse[["responder", "replied_to"]], on=["responder", "replied_to"], how="inner")
    out["reciprocal_partners"] = mutual.groupby("responder").size()
    out["reciprocity"] = _safe_divide(out["reciprocal_partners"].fillna(0), partner_count.reindex(authors).fillna(0))

    by_author = pairs.groupby("author")["weight"]
    repeated = pairs[pairs["weight"] > 1].groupby("author").size()
    out["repeat_partner_share"] = _safe_divide(
        repeated.reindex(authors).fillna(0), partner_count.reindex(authors).fillna(0)
    )
    out["top_partner_share"] = _safe_divide(by_author.max().reindex(authors), by_author.sum().reindex(authors))

    out[["pagerank", "core_number", "clustering", "two_hop_reach"]] = _position_features(directed, authors)

    # What the partners themselves were doing before the snapshot. Never anything from t onward.
    events = pd.concat(
        [
            _in_window(comments, start, snapshot_utc)[["author", "created_utc"]],
            _in_window(posts, start, snapshot_utc)[["author", "created_utc"]],
        ],
        ignore_index=True,
    )
    last_action = events.groupby("author")["created_utc"].max()
    recent = last_action >= snapshot_utc - RECENT_DAYS * DAY
    # Dtypes are set explicitly, because a snapshot where no labelled author has an edge would
    # otherwise leave these columns holding nothing but the usernames' own dtype.
    mine = pairs[pairs["author"].isin(authors)]
    replies_sent = directed.groupby("responder")["weight"].sum()
    grouped = pd.DataFrame(
        {
            "author": mine["author"],
            "partner_degree": mine["partner"].map(partner_count).astype("float64"),
            "partner_recent": mine["partner"].map(recent).fillna(False).astype("bool"),
            "partner_replies": mine["partner"].map(replies_sent).fillna(0).astype("float64"),
        }
    ).groupby("author")
    out["partner_degree_mean"] = grouped["partner_degree"].mean()
    out["partner_active_share"] = grouped["partner_recent"].mean()
    out["partner_replies_mean"] = grouped["partner_replies"].mean()

    previous_start = start - observation_days * DAY
    if previous_start < data_start_utc:
        # The previous window starts before the data does, so an empty partner set would be wrong.
        out[["partner_change", "new_partner_share", "partner_retention"]] = np.nan
    else:
        before = _partner_pairs(_directed_weights(_in_window(edges, previous_start, start)))
        before_count = before.groupby("author").size().reindex(authors).fillna(0)
        kept = (
            pairs.merge(before[["author", "partner"]], on=["author", "partner"], how="inner")
            .groupby("author")
            .size()
            .reindex(authors)
            .fillna(0)
        )
        now_count = partner_count.reindex(authors).fillna(0)
        out["partner_change"] = np.log1p(now_count) - np.log1p(before_count)
        out["new_partner_share"] = _safe_divide(now_count - kept, now_count)
        out["partner_retention"] = _safe_divide(kept, before_count)

    out[COUNT_COLUMNS] = out[COUNT_COLUMNS].fillna(0).astype("int64")
    out[ZERO_COLUMNS] = out[ZERO_COLUMNS].fillna(0.0)
    out.index.name = "author"
    return out.reset_index().assign(snapshot_utc=snapshot_utc)


def build_network_features(
    labels: pd.DataFrame,
    edges: pd.DataFrame,
    comments: pd.DataFrame,
    posts: pd.DataFrame,
    observation_days: int,
    data_start_utc: int,
) -> pd.DataFrame:
    """Return the label table's keys and label with one column per interaction or network feature."""
    parts = [
        _network_features_at(
            int(snapshot_utc), pd.Index(group["author"].unique()), edges, comments, posts,
            observation_days, data_start_utc,
        )
        for snapshot_utc, group in labels.groupby("snapshot_utc", sort=True)
    ]
    features = pd.concat(parts, ignore_index=True)
    table = labels[KEY_COLUMNS].merge(features, on=["author", "snapshot_utc"], how="left", validate="one_to_one")
    return table[KEY_COLUMNS + NETWORK_FEATURE_COLUMNS]
