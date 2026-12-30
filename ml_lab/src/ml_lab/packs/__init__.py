"""Canonical target construction and purged CV utilities for Folium ML packs."""

from .targets import make_excess_rank_targets, make_tbl_targets, purge_train_mask

__all__ = [
    "make_excess_rank_targets",
    "make_tbl_targets",
    "purge_train_mask",
]
